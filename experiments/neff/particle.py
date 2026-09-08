"""EM-sector pseudo-species for the Neff march.

EMParticle is the electron equilibrium node whose natgrad fit quantity is the shared EM energy
density rho_e + rho_gamma -- one moment rather than a per-momentum y^2 f, which turns the EM energy
balance into a plain Boltzmann step for the single log(T_EM/T0) parameter. The photon stays a
separate bath particle, so the moment accessors never carry it while the fit target does.
"""

import math

import torch

from beans.bessel import bessel_z2k2, bessel_zk1
from beans.conditioning import ConditionPrior
from beans.particle import EquilibriumParticle
from beans.quadrature import get_nodes_weights
from experiments.neff.qed import make_qed_nodes, qed_correction


def boson_rho_P(temperature, mass, dofs, k):
    """(rho, P) of an ideal boson gas at mu=0; k is a (K,) index buffer."""
    arg = k * (mass / temperature).unsqueeze(-1)
    common = dofs / (2 * math.pi**2)  # mu=0, so the exp(k*mu/T) fugacity is out of the sum
    eta = common * temperature**2 * (bessel_zk1(arg) / (2 * k**2)).sum(-1)
    pressure = common * temperature**4 * (bessel_z2k2(arg) / k**4).sum(-1)
    return 3 * pressure + 2 * mass**2 * eta, pressure


class EMParticle(EquilibriumParticle):
    def __init__(
        self,
        *args,
        photon_dofs: int = 2,
        qed_order: int = 0,
        qed_num_quad_2d: int = 32,
        qed_profile_power: int = 1,
        condition_prior=None,
        **kwargs,
    ):
        kwargs.setdefault("learn_temperature", True)
        # the EM fit is noise-free, so the diag_shift tuned for the noisy neutrino MLPs must not
        # damp it
        kwargs.setdefault("solver_diag_shift", 1e-12)
        super().__init__(*args, **kwargs)
        # the experiment's prior, so every amortized axis is read through it rather than re-derived
        self.condition_prior = condition_prior or ConditionPrior()
        assert self.condition_prior.dim == self.condition_dim, (
            f"the EM head has {self.condition_dim} condition channel(s) but the prior carries "
            f"{self.condition_prior.dim}: {list(self.condition_prior.axes)}"
        )
        if self.condition_dim:
            # zeroed output layer -> the conditional head starts at T(c) = T0
            with torch.no_grad():
                self.net.output_layer.weight.zero_()
                self.net.output_layer.bias.zero_()
        assert not self.is_boson, "EMParticle wraps the (fermionic) electron"
        assert self.learn_temperature and not self.learn_chemical_potential, (
            "EMParticle marches the single log(T_EM/T0) parameter"
        )
        self.photon_dofs = float(photon_dofs)
        self.qed_order = int(qed_order)
        self.qed_profile_power = int(qed_profile_power)
        assert not self.qed_order or self.dofs == 4, "qed.py bakes in the e+- dofs=4 prefactor"
        # the moment rule is frozen here, not re-chosen per call, since m/T crosses the
        # laguerre/hermgauss threshold as x evolves; persistent=False keeps checkpoints loadable
        nodes, weights = get_nodes_weights(self.num_quad, use_hermgauss=self._use_hermgauss)
        z01, uz, t, tw = make_qed_nodes(qed_num_quad_2d)
        self.register_buffer("_em_nodes", nodes, persistent=False)
        self.register_buffer("_em_weights", weights, persistent=False)
        self.register_buffer("_qed_z01", z01, persistent=False)
        self.register_buffer("_qed_uz", uz, persistent=False)
        self.register_buffer("_qed_t", t, persistent=False)
        self.register_buffer("_qed_tw", tw, persistent=False)
        self.supports_pins = False  # T is the fit target, so a pin on it would be circular
        self.ideal_rho_plus_P = None  # rho_e + P_e of the ideal pair, per row; set by prepare()

    def _electron_energy(self, T, mass):
        # the fermion branch of EquilibriumParticle._get_equi_moments at mu = 0, on the frozen nodes
        # and returning rho alone; the base would build all four moments per natgrad forward
        zeta = self._em_nodes
        w = self._em_weights
        mass_T = mass / T
        sqrt = (zeta * (zeta + 2 * mass_T)).sqrt()
        pauli = torch.sigmoid(zeta + mass_T)  # mu_T = 0
        common = self.dofs / (2 * math.pi**2) * torch.exp(-mass_T)
        eta = (w * sqrt * pauli).sum(-1) * common * T**2 / 2
        pressure = (w * sqrt * zeta * (zeta + 2 * mass_T) * pauli).sum(-1) * common * T**4 / 3
        return 3 * pressure + 2 * mass**2 * eta

    def qed_eos(self, T, mass):
        """(rho_QED, P_QED) for the whole EM bath, attached to the electron (the photon stays pure);
        exactly zero at qed_order=0."""
        return qed_correction(
            T,
            mass,
            self.qed_order,
            self._em_nodes,
            self._em_weights,
            self._qed_z01,
            self._qed_uz,
            self._qed_t,
            self._qed_tw,
            profile_power=self.qed_profile_power,
        )

    def qed_eos_reference(self):
        """`qed_eos` as a standalone (T, mass) callable for the entropy reference, or None when the
        corrections are off; the reference builds its scalars on the default device, so hop them."""
        if not self.qed_order:
            return None
        dev = self._em_nodes.device
        return lambda T, mass: self.qed_eos(T.to(dev), mass.to(dev))

    def _rho_em(self, T, mass, control=None):
        # `control` is threaded for the BSM subclass, whose species masses need it; the T <-> rho_EM
        # inversion is an autodiff Newton solve, so correcting the fit quantity is the whole job
        rho_photon = self.photon_dofs * math.pi**2 / 30.0 * T**4
        return self._electron_energy(T, mass) + rho_photon + self.qed_eos(T, mass)[0]

    def prepare(self, condition: torch.Tensor):
        super().prepare(condition)
        # the nu matter potential is a W self-energy on an ideal e+- loop, so it takes neither the
        # QED EoS nor a subclass's extra species: capture the pair before both are added below
        self.ideal_rho_plus_P = (self.energy_density + self.pressure_density).detach()
        # keeps the moment accessors in step with _rho_em, which the EM source and the Hubble
        # rho_total both read; eta/number stay ideal, and an (n,1) here would broadcast to (n,n)
        rho_qed, P_qed = self.qed_eos(self.get_temperature(), self.mass)
        self.energy_density = self.energy_density + rho_qed
        self.pressure_density = self.pressure_density + P_qed

    def forward(self, condition: torch.Tensor, y: torch.Tensor, mass: torch.Tensor):
        # the natgrad fit surface: g := rho_EM(T(theta)), one moment per sample, y unused
        params = self.net(condition.unsqueeze(0)).squeeze(0)
        T, _ = self._T_mu_from_params(params, mass)
        return self._rho_em(T, mass, condition)

    # dummies for the outer fit surface: rho_EM is y-independent, so every outer slot is the same
    # scalar equation, and the tilted and stratified surfaces must be identities too -- else a
    # number/energy measure would draw real electron momenta with a bogus E/<E> density
    def sample(self, nsamples: int):
        y = self.condition.new_ones(self.condition.shape[0], nsamples)
        return y, torch.zeros_like(y)

    def get_log_prob(self, y: torch.Tensor):
        return torch.zeros_like(y)

    def sample_outer(self, nsamples: int):
        return self.sample(nsamples)

    def outer_log_prob(self, y: torch.Tensor):
        return self.get_log_prob(y)

    def stratified_law(self):
        return None

    # free incoming legs need real electron momenta, so route the partner surface past the dummies
    def sample_partner(self, nsamples: int):
        y, _ = EquilibriumParticle.sample(self, nsamples)
        return y, EquilibriumParticle.get_log_prob(self, y)

    def partner_log_prob(self, y: torch.Tensor):
        return EquilibriumParticle.get_log_prob(self, y)


class BSMEMParticle(EMParticle):
    """EMParticle plus extra massive equilibrium bosons in the EM bath, arXiv:2603.22391 iia.

    `bsm_species` is a list of {dofs, mass, is_boson[, r_scaled]} at mu=0 and T_EM, `mass` in the
    electron's mass units, r_scaled species additionally carrying r(c)/r_mid. They carry no
    collision processes, and an empty list is bit-identical to EMParticle on every path."""

    def __init__(self, *args, bsm_species=(), bsm_n_dist: int = 100, **kwargs):
        super().__init__(*args, **kwargs)
        # the "mass" axis scales every BSM mass; "r" scales the r_scaled ones by r(c)/r_mid on top
        # of their baked ratio, which uses the mid r, so c = 0 is the unconditional run
        self._r_mid = self.condition_prior.axes["r"].mid if "r" in self.condition_prior else None
        me = float(self._mass)  # the comoving BSM mass is the comoving electron mass times m_i/m_e
        dofs, ratios, r_scaled = [], [], []
        for spec in bsm_species:
            assert bool(spec["is_boson"]), "only bosonic BSM species are implemented"
            assert float(spec["mass"]) > 0.0, "a massless BSM species belongs in photon_dofs"
            dofs.append(float(spec["dofs"]))
            ratios.append(float(spec["mass"]) / me)
            r_scaled.append(bool(spec["r_scaled"]) if "r_scaled" in spec else False)
        self._bsm_r_scaled = tuple(r_scaled)  # plain bools: a buffer read would sync per forward
        assert self._r_mid is None or any(self._bsm_r_scaled), (
            "an r axis is conditioned on but no species is r_scaled"
        )
        self.register_buffer("_bsm_k", torch.arange(1, bsm_n_dist + 1).double(), persistent=False)
        self.register_buffer("_bsm_dofs", torch.tensor(dofs).double(), persistent=False)
        self.register_buffer("_bsm_ratio", torch.tensor(ratios).double(), persistent=False)

    def bsm_mass_factors(self, control):
        """(mass-prior factor, r(c)/r_mid) per control point, a plain 1.0 where that axis is off.
        `control` is (condition_dim,) under vmap and (Ns, condition_dim) batched."""
        if control is None:
            return 1.0, 1.0
        prior = self.condition_prior
        scale = prior.value("mass", control) if "mass" in prior else 1.0
        r_factor = 1.0 if self._r_mid is None else prior.value("r", control) / self._r_mid
        return scale, r_factor

    def bsm_rho_P(self, T, mass, scale=1.0, r_factor=1.0):
        """(rho, P) summed over the BSM species at the electron's comoving mass `mass`, with every
        species mass scaled by `scale` and the r_scaled ones additionally by `r_factor`; zeros
        shaped like T when there are none, so the callers' shapes never change."""
        rho_tot = P_tot = torch.zeros_like(T)
        for i, r_scaled in enumerate(self._bsm_r_scaled):
            m_i = mass * self._bsm_ratio[i] * scale
            if r_scaled:
                m_i = m_i * r_factor
            rho_i, P_i = boson_rho_P(T, m_i, self._bsm_dofs[i], self._bsm_k)
            rho_tot, P_tot = rho_tot + rho_i, P_tot + P_i
        return rho_tot, P_tot

    def bsm_reference(self, scale: float = 1.0, r: float | None = None):
        """`bsm_rho_P` as a standalone (T, mass) callable at one mass-prior `scale` and (optionally)
        one physical ratio `r`, or None with no BSM species. Mirrors qed_eos_reference(), and shares
        the march's own k-truncation. Conditional runs take one reference per control point."""
        if not self._bsm_r_scaled:
            return None
        r_factor = 1.0
        if r is not None:
            assert self._r_mid is not None, "an r-resolved reference needs an r condition axis"
            r_factor = float(r) / self._r_mid
        dev = self._bsm_k.device
        return lambda T, mass: self.bsm_rho_P(
            T.to(dev), mass.to(dev), scale=scale, r_factor=r_factor
        )

    def _rho_em(self, T, mass, control=None):
        scale, r_factor = self.bsm_mass_factors(control)
        return super()._rho_em(T, mass, control) + self.bsm_rho_P(T, mass, scale, r_factor)[0]

    def prepare(self, condition: torch.Tensor):
        super().prepare(condition)
        # eta/number stay the ideal electron's: the BSM piece is a separate species, not part of the
        # e+- 2 m^2 eta trace
        rho_bsm, P_bsm = self.bsm_rho_P(
            self.get_temperature(), self.mass, *self.bsm_mass_factors(condition)
        )
        self.energy_density = self.energy_density + rho_bsm
        self.pressure_density = self.pressure_density + P_bsm
