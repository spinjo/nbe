"""EM-sector pseudo-species for the Neff march.

`EMParticle` is the electron equilibrium node, but its natgrad FIT quantity is the shared EM energy
density ``rho_EM(T) = rho_e(T) + rho_gamma(T)`` (a single moment, not a per-momentum ``y^2 f``), which
turns the EM energy balance (eq. 243) into a plain Boltzmann step for the one ``log(T_EM/T0)``
parameter. The photon stays a separate bath particle, so ``get_energy_density`` never carries it (no
double count) while the fit target does.

Everything else the EM bath contains enters through the same two touch points: the fit quantity (which
corrects the T <-> rho_EM inversion) and the energy/pressure moments (which correct the trace source
and the Hubble rate). ``qed_order > 0`` puts qed.py's finite-T QED EoS there; ``BSMEMParticle`` puts
extra massive equilibrium species there (NeffIIAExperiment's BSM scenario).
"""

import math

import torch

from beans.bessel import bessel_z2k2, bessel_zk1
from beans.conditioning import ConditionPrior
from beans.particle import EquilibriumParticle
from beans.quadrature import get_nodes_weights
from experiments.neff.qed import QED_ORDERS, QED_PROFILE_POWERS, make_qed_nodes, qed_correction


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
        # the EM fit is solved to the noise-free tolerance each Picard iterate, so the configured
        # diag_shift (tuned for the noisy neutrino MLPs) must not damp it -- see optimizer._factorize
        kwargs.setdefault("solver_diag_shift", 1e-12)
        super().__init__(*args, **kwargs)
        # the experiment's ConditionPrior, so every amortized axis is read through it rather than
        # re-derived from raw widths/bounds (BSMEMParticle below uses the "mass" and "r" axes)
        self.condition_prior = condition_prior or ConditionPrior()
        assert self.condition_prior.dim == self.condition_dim, (
            f"the EM head has {self.condition_dim} condition channel(s) but the prior carries "
            f"{self.condition_prior.dim}: {list(self.condition_prior.axes)}"
        )
        if self.condition_dim:
            # zeroed output layer -> the conditional head starts at T(c) = T0, like init_scale=0
            with torch.no_grad():
                self.net.output_layer.weight.zero_()
                self.net.output_layer.bias.zero_()
        assert not self.is_boson, "EMParticle wraps the (fermionic) electron"
        assert self.learn_temperature and not self.learn_chemical_potential, (
            "EMParticle marches the single log(T_EM/T0) parameter"
        )
        self._photon_dofs = float(photon_dofs)
        # the rule is frozen at construction, not re-chosen per call, since m/T crosses the
        # laguerre/hermgauss threshold as x evolves. persistent=False here and below: run constants,
        # so state_dict() is unchanged and existing checkpoints still load.
        nodes, weights = get_nodes_weights(self.num_quad, use_hermgauss=self._use_hermgauss)
        self.register_buffer("_em_nodes", nodes, persistent=False)
        self.register_buffer("_em_weights", weights, persistent=False)
        # T is the fit target, so a number/energy pin on it would be circular
        self.supports_pins = False
        self._ideal_ep = None  # set by prepare()
        self._qed_order = int(qed_order)
        assert self._qed_order in QED_ORDERS, f"qed_order={qed_order} not in {QED_ORDERS}"
        self._qed_profile_power = int(qed_profile_power)
        assert self._qed_profile_power in QED_PROFILE_POWERS, (
            f"qed_profile_power={qed_profile_power} not in {QED_PROFILE_POWERS}"
        )
        if self._qed_order:
            assert self.dofs == 4, "qed.py bakes in the e+- dofs=4 moment prefactor"
            for name, buf in zip(
                ("_qed_z01", "_qed_uz", "_qed_t", "_qed_tw"),
                make_qed_nodes(qed_num_quad_2d),
                strict=True,
            ):
                self.register_buffer(name, buf, persistent=False)

    def _photon_energy(self, T):
        # massless boson energy density: dofs * pi^2/30 * T^4 (dofs=2 -> pi^2/15 * T^4)
        return self._photon_dofs * math.pi**2 / 30.0 * T**4

    def _electron_energy(self, T, mass):
        # differentiable rho_e(T) = 3 P_e + 2 m^2 eta_e at mu=0: the fermion branch of
        # EquilibriumParticle._get_equi_moments without its data-dependent escalation, which is
        # unneeded at mu=0 and would break vmap+grad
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
        # (rho_QED, P_QED) for the whole EM bath, attached to the electron (the photon stays pure).
        # Short-circuited at qed_order=0, where the node buffers do not exist.
        if not self._qed_order:
            zero = torch.zeros_like(T)
            return zero, zero
        return qed_correction(
            T,
            mass,
            self._qed_order,
            self._em_nodes,
            self._em_weights,
            self._qed_z01,
            self._qed_uz,
            self._qed_t,
            self._qed_tw,
            profile_power=self._qed_profile_power,
        )

    def qed_eos_reference(self):
        """`qed_eos` as a standalone (T, mass) callable for the entropy reference, or None when the
        corrections are off. The reference builds its scalars on the default device; hop them over."""
        if not self._qed_order:
            return None
        dev = self._em_nodes.device
        return lambda T, mass: self.qed_eos(T.to(dev), mass.to(dev))

    def _rho_em(self, T, mass, control=None):
        # `control` is the (condition_dim,) / (Ns, condition_dim) control point; unused here,
        # threaded for the conditional BSM subclass, whose species masses depend on it. The natgrad
        # T <-> rho_EM inversion is an exact Newton solve on an autodiff Jacobian, so correcting the
        # fit quantity is all that is needed -- no drho_QED/dT by hand.
        rho = self._electron_energy(T, mass) + self._photon_energy(T)
        if self._qed_order:
            rho = rho + self.qed_eos(T, mass)[0]
        return rho

    def ideal_rho_plus_P(self):
        """rho_e + P_e of the ideal e+- fluid, per row. The nu matter potential is a W self-energy
        on an e+- loop, so it takes neither the QED EoS (which qed_eos returns for the whole EM
        bath) nor a subclass's extra species -- Bennett et al. 2012.02726 eqs. 5/6."""
        return self._ideal_ep

    def prepare(self, condition: torch.Tensor):
        super().prepare(condition)
        # must stay above the additions below, and above BSMEMParticle's
        self._ideal_ep = (self.energy_density + self.pressure_density).detach()
        if self._qed_order:
            # keeps the moment accessors in step with _rho_em: the EM energy-balance source
            # (NeffBathBase._em_step_term) and the Hubble rho_total both read them. eta/number stay
            # ideal -- the QED piece is not a 2 m^2 eta trace. Shapes are per-row (n,) like the
            # stored moments; an (n,1) would broadcast the densities out to (n,n).
            rho_qed, P_qed = self.qed_eos(self.get_temperature(), self.mass)
            self.energy_density = self.energy_density + rho_qed
            self.pressure_density = self.pressure_density + P_qed

    # --- natgrad fit surface: g := rho_EM(T(theta)), a single moment (per-sample scalar; y unused) ---
    def forward(self, condition: torch.Tensor, y: torch.Tensor, mass: torch.Tensor):
        params = self.net(condition.unsqueeze(0)).squeeze(0)
        T, _ = self._T_mu_from_params(params, mass)
        return self._rho_em(T, mass, condition)

    def fit_quantity(self, condition: torch.Tensor, y: torch.Tensor):
        return torch.func.vmap(self)(condition, y, *self.natgrad_constants(condition))

    # sample()/get_log_prob are dummies for the OUTER fit surface only: rho_EM is y-independent, so
    # q = 1 and every outer slot carries the same scalar equation. The tilted and stratified surfaces
    # must be the identity too, else a number/energy measure would draw real electron momenta with a
    # bogus E/<E> density.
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

    # free-incoming-leg draws in bath.sample_phase_space need REAL electron momenta, so route the
    # partner surface past those dummies. The parent sampler attaches its log_prob through the (here
    # dummied) virtual get_log_prob, so recompute it non-virtually on the drawn momenta.
    def sample_partner(self, nsamples: int):
        y, _ = EquilibriumParticle.sample(self, nsamples)
        return y, EquilibriumParticle.get_log_prob(self, y)

    def partner_log_prob(self, y: torch.Tensor):
        return EquilibriumParticle.get_log_prob(self, y)


class BSMEMParticle(EMParticle):
    """EMParticle plus extra massive equilibrium bosons in the EM bath (arXiv:2603.22391 scenario iia:
    a complex scalar phi with dofs=2 and a kinetically mixed dark photon A' with dofs=3).

    `bsm_species` is a list of {dofs, mass, is_boson[, r_scaled]} at mu=0 and T_EM, `mass` in the
    electron's mass units (MeV in the neff configs); r_scaled species additionally carry the
    conditional mass factor r(c)/r_mid (see bsm_r_factor). They carry no collision processes:
    Gamma_A'/H ~ 1e10 (eps/1e-5)^2 makes the equilibrium ansatz exact, and neither species couples
    to neutrinos. An empty `bsm_species` is bit-identical to EMParticle on every path."""

    def __init__(
        self,
        *args,
        bsm_species=(),
        bsm_n_dist: int = 100,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        # "mass" scales EVERY BSM mass by its factor, "r" scales the r_scaled ones by r(c)/r_mid on
        # top -- their baked ratio uses the MID r, so c = 0 is the unconditional run.
        self._r_mid = self.condition_prior.axes["r"].mid if "r" in self.condition_prior else None
        # the comoving BSM mass is the comoving ELECTRON mass times m_i/m_e: `mass` (the x-clock
        # carrier threaded into _rho_em/prepare) is the only mass these paths see.
        me = float(self._mass)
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
        self._n_bsm = len(dofs)
        if self._n_bsm:
            for name, val in (
                ("_bsm_k", torch.arange(1, bsm_n_dist + 1).double()),
                ("_bsm_dofs", torch.tensor(dofs).double()),
                ("_bsm_ratio", torch.tensor(ratios).double()),
            ):
                self.register_buffer(name, val, persistent=False)

    def bsm_mass_scale(self, control):
        """Per-control-point mass factor of the log-uniform mass axis; a plain 1.0 when there is no
        such axis. `control` is (condition_dim,) under vmap and (Ns, condition_dim) batched."""
        if control is None or "mass" not in self.condition_prior:
            return 1.0
        return self.condition_prior.value("mass", control)

    def bsm_r_factor(self, control):
        """Per-control-point factor r(c)/r_mid carried by the r_scaled species' mass; a plain 1.0
        when there is no r axis. Same shape discipline as bsm_mass_scale."""
        if control is None or self._r_mid is None:
            return 1.0
        return self.condition_prior.value("r", control) / self._r_mid

    def bsm_rho_P(self, T, mass, scale=1.0, r_factor=1.0):
        """(rho, P) summed over the BSM species at the electron's comoving mass `mass`, with every
        species mass scaled by `scale` (the mass-prior factor) and the r_scaled ones additionally by
        `r_factor`. Zeros (shaped like T, not a bare 0) when there are none, so the callers' shapes
        never change."""
        rho_tot = P_tot = torch.zeros_like(T)
        for i in range(self._n_bsm):  # 2 species: an explicit loop beats a broadcast axis here
            m_i = mass * self._bsm_ratio[i] * scale
            if self._bsm_r_scaled[i]:
                m_i = m_i * r_factor
            rho_i, P_i = boson_rho_P(T, m_i, self._bsm_dofs[i], self._bsm_k)
            rho_tot, P_tot = rho_tot + rho_i, P_tot + P_i
        return rho_tot, P_tot

    def bsm_reference(self, scale: float = 1.0, r: float | None = None):
        """`bsm_rho_P` as a standalone (T, mass) callable at one mass-prior `scale` and (optionally)
        one physical ratio `r`, or None with no BSM species. Mirrors qed_eos_reference(), and shares
        the march's own k-truncation. Conditional runs take one reference per control point."""
        if not self._n_bsm:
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
        scale = self.bsm_mass_scale(control)
        return (
            super()._rho_em(T, mass, control)
            + self.bsm_rho_P(T, mass, scale, self.bsm_r_factor(control))[0]
        )

    def prepare(self, condition: torch.Tensor):
        super().prepare(condition)
        if self._n_bsm:
            # eta/number stay the ideal electron's: the BSM piece is a separate species, not part of
            # the e+- 2 m^2 eta trace
            scale = self.bsm_mass_scale(condition)
            rho_bsm, P_bsm = self.bsm_rho_P(
                self.get_temperature(), self.mass, scale, self.bsm_r_factor(condition)
            )
            self.energy_density = self.energy_density + rho_bsm
            self.pressure_density = self.pressure_density + P_bsm
