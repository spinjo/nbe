"""The EM-sector pseudo-species: one moment, rho_e + rho_gamma, fit for log(T_EM/T0)."""

import math

import torch

from beans.bessel import bessel_z2k2, bessel_zk1
from beans.conditioning import ConditionPrior
from beans.particle import EquilibriumParticle
from beans.quadrature import get_nodes_weights
from experiments.neff.qed import make_qed_nodes, qed_correction, thermal_mass2


def boson_rho_P(temperature, mass, dofs, k):
    """(rho, P) of an ideal boson gas at mu=0; k is a (K,) index buffer."""
    arg = k * (mass / temperature).unsqueeze(-1)
    common = dofs / (2 * math.pi**2)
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
        qed_damp_constants: bool = True,
        thermal_mass: bool = False,
        condition_prior=None,
        solver_diag_shift: float | None = None,
        **kwargs,
    ):
        kwargs["learn_temperature"] = True  # the yaml base says false; T_EM is the whole fit
        super().__init__(*args, **kwargs)
        # march damping for this species; None keeps training.natgrad.solver.diag_shift
        self.solver_diag_shift = None if solver_diag_shift is None else float(solver_diag_shift)
        self.condition_prior = condition_prior or ConditionPrior()
        assert self.condition_prior.dim == self.condition_dim, "EM condition channels != prior axes"
        self.photon_dofs = photon_dofs
        self.qed_order = qed_order
        self.qed_damp_constants = qed_damp_constants
        self.thermal_mass = bool(thermal_mass)
        assert not (self.qed_order or self.thermal_mass) or self.dofs == 4, (
            "qed.py bakes in the e+- dofs=4 prefactor"
        )
        # frozen at construction: m/T crosses the laguerre/hermgauss threshold as x evolves
        nodes, weights = get_nodes_weights(self.num_quad, use_hermgauss=self._use_hermgauss)
        self.register_buffer("_em_nodes", nodes, persistent=False)
        self.register_buffer("_em_weights", weights, persistent=False)
        qed_2d = torch.stack(make_qed_nodes(qed_num_quad_2d))
        self.register_buffer("_qed_2d", qed_2d, persistent=False)
        self.supports_pins = False  # T is the fit target, so a pin on it would be circular
        self.ideal_rho_plus_P = None  # rho_e + P_e of the ideal pair, per row; set by prepare()
        self.qed_energy_density = None  # rho_QED per row, for the N_eff readout; set by prepare()
        # B21 type (a): the collision terms see m_kin^2 = mass_vac^2 + thermal_mass2, the EoS and
        # the fit surface mass_vac. thermal_mass2 stays None with the flag off; set by prepare()
        self.mass_vac = None
        self.thermal_mass2 = None

    def _electron_energy(self, T, mass):
        # rho alone from the mu=0 fermion branch on the frozen nodes; the base builds four moments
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
        """(rho_QED, P_QED) for the whole EM bath; exactly zero at qed_order=0."""
        return qed_correction(
            T,
            mass,
            self.qed_order,
            self._em_nodes,
            self._em_weights,
            *self._qed_2d,
            damp_constants=self.qed_damp_constants,
        )

    def qed_eos_reference(self):
        """qed_eos as a (T, mass) callable that moves its inputs to this device, or None if off."""
        if not self.qed_order:
            return None
        dev = self._em_nodes.device
        return lambda T, mass: self.qed_eos(T.to(dev), mass.to(dev))

    def _rho_em(self, T, mass, control):
        # control is threaded for the BSM subclass, whose species masses need it
        rho_photon = self.photon_dofs * math.pi**2 / 30.0 * T**4
        return self._electron_energy(T, mass) + rho_photon + self.qed_eos(T, mass)[0]

    def prepare(self, condition: torch.Tensor):
        super().prepare(condition)
        # the nu matter potential is a W self-energy on an ideal e+- loop: capture the pair first
        self.ideal_rho_plus_P = (self.energy_density + self.pressure_density).detach()
        # keeps the accessors in step with _rho_em; eta/number stay ideal; an (n,1) here goes (n,n)
        rho_qed, P_qed = self.qed_eos(self.get_temperature(), self.mass)
        self.qed_energy_density = rho_qed
        self.energy_density = self.energy_density + rho_qed
        self.pressure_density = self.pressure_density + P_qed
        self.mass_vac = self.mass
        if not self.thermal_mass:
            return
        # B21 type (a): bare one-loop, momentum-independent m_kin; from here self.mass is what the
        # sampler, get_f and the madspace out-legs see, and the matter term is the pair at m_kin.
        # energy/pressure stay the vacuum-mass EoS (B21 fn. 5)
        T = self.get_temperature()
        dm2 = thermal_mass2(T, self.mass_vac, self._em_nodes, self._em_weights).detach()
        m_kin = (self.mass_vac**2 + dm2).sqrt()
        Tc = T.unsqueeze(-1)
        eta, number, rho, P = self._get_equi_moments(Tc, torch.zeros_like(Tc), m_kin.unsqueeze(-1))
        self.eta_density, self.number_density = eta, number
        self.ideal_rho_plus_P = (rho + P).detach()
        self.thermal_mass2 = dm2
        self.mass = m_kin

    def natgrad_constants(self, condition: torch.Tensor):
        # the fit surface is the vacuum-mass EoS; m_kin also varies across control points
        n = condition.shape[0]
        self._assert_prepared_at(n)
        return (self.mass_vac.expand(n).detach(),)

    def forward(self, condition: torch.Tensor, y: torch.Tensor, mass: torch.Tensor):
        # the natgrad fit surface: g := rho_EM(T(theta)), one moment per sample, y unused
        params = self.net(condition.unsqueeze(0)).squeeze(0)
        T, _ = self._T_mu_from_params(params, mass)
        return self._rho_em(T, mass, condition)

    # rho_EM ignores y, so the outer draw is an identity; sample() stays the real electron's
    def sample_outer(self, nsamples: int):
        y = self.condition.new_ones(self.condition.shape[0], nsamples)
        return y, torch.zeros_like(y)

    def outer_log_prob(self, y: torch.Tensor):
        return torch.zeros_like(y)

    def stratified_law(self):
        return None


class BSMEMParticle(EMParticle):
    """EMParticle plus massive mu=0 bosons {dofs, mass[, r_scaled]}, arXiv:2603.22391 iia."""

    def __init__(self, *args, bsm_species=(), bsm_n_dist: int = 100, **kwargs):
        super().__init__(*args, **kwargs)
        # "mass" scales every BSM mass; "r" retunes the r_scaled ones from the baked mid r to r(c)
        self._r_mid = self.condition_prior.axes["r"].mid if "r" in self.condition_prior else None
        me = float(self._mass)  # the comoving BSM mass is the comoving electron mass times m_i/m_e
        species = []
        for spec in bsm_species:
            assert float(spec["mass"]) > 0.0, "a massless BSM species belongs in photon_dofs"
            r_scaled = bool(spec["r_scaled"]) if "r_scaled" in spec else False
            species.append((float(spec["dofs"]), float(spec["mass"]) / me, r_scaled))
        # plain floats: a buffer read would sync inside every natgrad forward
        self._bsm_species = tuple(species)
        assert self._r_mid is None or any(r_scaled for *_, r_scaled in self._bsm_species), (
            "an r axis is conditioned on but no species is r_scaled"
        )
        self.register_buffer("_bsm_k", torch.arange(1, bsm_n_dist + 1).double(), persistent=False)

    def bsm_mass_factors(self, control):
        """(mass-prior factor, r(c)/r_mid) per control row, a plain 1.0 where that axis is off."""
        prior = self.condition_prior
        scale = prior.value("mass", control) if "mass" in prior else 1.0
        r_factor = 1.0 if self._r_mid is None else prior.value("r", control) / self._r_mid
        return scale, r_factor

    def bsm_rho_P(self, T, mass, scale=1.0, r_factor=1.0):
        """(rho, P) summed over the BSM species; zeros shaped like T when there are none."""
        rho_tot = P_tot = torch.zeros_like(T)
        for dofs, ratio, r_scaled in self._bsm_species:
            m_i = mass * ratio * scale
            if r_scaled:
                m_i = m_i * r_factor
            rho_i, P_i = boson_rho_P(T, m_i, dofs, self._bsm_k)
            rho_tot, P_tot = rho_tot + rho_i, P_tot + P_i
        return rho_tot, P_tot

    def bsm_reference(self, scale: float = 1.0, r: float | None = None):
        """bsm_rho_P as a (T, mass) callable at one scale and r, or None with no BSM species."""
        if not self._bsm_species:
            return None
        r_factor = 1.0
        if r is not None:
            assert self._r_mid is not None, "an r-resolved reference needs an r condition axis"
            r_factor = float(r) / self._r_mid
        dev = self._bsm_k.device
        return lambda T, mass: self.bsm_rho_P(
            T.to(dev), mass.to(dev), scale=scale, r_factor=r_factor
        )

    def _rho_em(self, T, mass, control):
        scale, r_factor = self.bsm_mass_factors(control)
        return super()._rho_em(T, mass, control) + self.bsm_rho_P(T, mass, scale, r_factor)[0]

    def prepare(self, condition: torch.Tensor):
        super().prepare(condition)
        # eta/number stay the ideal electron's: the BSM piece is a separate species
        rho_bsm, P_bsm = self.bsm_rho_P(
            self.get_temperature(), self.mass_vac, *self.bsm_mass_factors(condition)
        )
        self.energy_density = self.energy_density + rho_bsm
        self.pressure_density = self.pressure_density + P_bsm


class PhotonParticle(EquilibriumParticle):
    """The photon in thermal contact with the electron: its temperature is read off the electron's
    own log(T_EM/T0) parameter, so the EM bath carries one temperature dof."""

    def __init__(self, electron, **kwargs):
        super().__init__(condition_dim=electron.condition_dim, **kwargs)
        self.learn_temperature = True
        self.net = electron.net
