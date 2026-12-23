"""The EM-sector pseudo-species: one moment, rho_e + rho_gamma, fit for log(T_EM/T0)."""

import math

import torch

from experiments.neff.qed import (
    ELECTRON_DOFS,
    electron_moments,
    qed_correction,
    thermal_mass_shift,
)
from nbe.condition import ConditionPrior
from nbe.generator import pad_like
from nbe.particle import EquilibriumParticle
from nbe.quadrature import get_nodes_weights, resolve_use_hermgauss


class EMParticle(EquilibriumParticle):
    """The e+- pair at T_EM: Fermi with ELECTRON_DOFS by construction, its T the whole fit."""

    def __init__(
        self,
        photon_dofs: int = 2,
        qed_order: int = 0,
        qed_num_quad_2d: int = 32,
        thermal_mass: bool = False,
        condition_prior=None,
        solver_diag_shift: float | None = None,
        **kwargs,
    ):
        super().__init__(statistics="fermi", dofs=ELECTRON_DOFS, learn_temperature=True, **kwargs)
        # march damping for this species; None keeps training.natgrad.solver.diag_shift
        self.solver_diag_shift = solver_diag_shift
        self.condition_prior = condition_prior or ConditionPrior()
        assert self.condition_prior.dim == self.condition_dim, "EM condition channels != prior axes"
        self.photon_dofs = photon_dofs
        self.qed_order = qed_order
        self.thermal_mass = thermal_mass
        # one EoS quadrature rule for the whole march, resolved at x = 1 and shared by every reader
        m_over_T = abs(self._mass / self.mass0 / self.temperature)
        use_hermgauss = bool(resolve_use_hermgauss(self.quadrature, mass_T=m_over_T))
        self.quadrature = "hermgauss" if use_hermgauss else "laggauss"
        self.equilibrium_partner.quadrature = self.quadrature
        # (2, n) (nodes, weights) rules: the e+- EoS rule, and the QED log kernel's Laguerre over
        # zeta and hermgauss fold over the inner ratio
        for name, num, fold in (
            ("_em_rule", self.num_quad, use_hermgauss),
            ("_qed_out", qed_num_quad_2d, False),
            ("_qed_in", qed_num_quad_2d, True),
        ):
            rule = torch.stack(get_nodes_weights(num, use_hermgauss=fold))
            self.register_buffer(name, rule, persistent=False)
        # rho_EM, the fit, is the moment the energy-balance source balances (bath.MomentSource)
        self.pin_moments = ("g",)
        self._slopes = None  # eos_slopes() of the prepared state, once per prepare
        self.ideal_rho_plus_P = None  # rho_e + P_e of the ideal pair, per row; set by prepare()
        self.qed_energy_density = None  # rho_QED per row, for the N_eff readout; set by prepare()
        # B21 type (a) m_kin^2 = mass_vac^2 + thermal_mass2 (None when off); set by prepare()
        self.mass_vac = None
        self.thermal_mass2 = None

    def pair_moments(self, T, mass):
        """(tau, p, d1, d2) of the ideal pair at (T, mass) on the EoS rule: qed.electron_moments."""
        return electron_moments(mass / T, self._em_rule)

    def qed_eos(self, T, mass, moments=None):
        """(rho_QED, P_QED) for the whole EM bath; exactly zero at qed_order=0. moments: the
        caller's pair_moments at (T, mass), computed here if None."""
        if moments is None:
            moments = self.pair_moments(T, mass)
        return qed_correction(T, mass, self.qed_order, moments, self._qed_out, self._qed_in)

    def qed_eos_reference(self):
        """qed_eos as a (T, mass) callable that moves its inputs to this device, or None if off."""
        if not self.qed_order:
            return None
        dev = self._em_rule.device
        return lambda T, mass: self.qed_eos(T.to(dev), mass.to(dev))

    def _eos(self, T, mass, control):
        """(rho_EM, rho_EM - 3 P_EM): the pair, the photons (traceless) and the QED correction;
        control is threaded for ThermalScalarEMParticle, whose species masses need it."""
        moments = self.pair_moments(T, mass)
        rho_qed, P_qed = self.qed_eos(T, mass, moments)
        tau, p = moments[:2]
        T4 = T**4
        trace_e = (mass * T) ** 2 * tau  # 2 m^2 eta_e
        rho_photon = self.photon_dofs * math.pi**2 / 30.0 * T4
        return 3 * p * T4 + trace_e + rho_photon + rho_qed, trace_e + rho_qed - 3 * P_qed

    def _rho_em(self, T, mass, control):
        return self._eos(T, mass, control)[0]

    def prepare(self, condition: torch.Tensor):
        super().prepare(condition)
        self._slopes = None
        # the nu matter potential is a W self-energy on an ideal e+- loop: capture the pair first
        self.ideal_rho_plus_P = (self.energy_density + self.pressure_density).detach()
        # keeps the accessors in step with _rho_em; eta/number stay ideal; an (n,1) here goes (n,n)
        T = self.get_temperature()
        moments = self.pair_moments(T, self.mass)
        rho_qed, P_qed = self.qed_eos(T, self.mass, moments)
        self.qed_energy_density = rho_qed
        self.energy_density = self.energy_density + rho_qed
        self.pressure_density = self.pressure_density + P_qed
        self.mass_vac = self.mass
        if not self.thermal_mass:
            return
        # sampler, get_f, madspace and the matter term see m_kin; rho/P stay vacuum (B21 fn. 5)
        dm2 = thermal_mass_shift(T, moments[0]).detach()
        m_kin = (self.mass_vac**2 + dm2).sqrt()
        Tc = T.unsqueeze(-1)
        eta, number, rho, P = self._get_equi_moments(Tc, torch.zeros_like(Tc), m_kin.unsqueeze(-1))
        self.eta_density, self.number_density = eta, number
        self.ideal_rho_plus_P = (rho + P).detach()
        self.thermal_mass2 = dm2
        self.mass = m_kin

    def eos_slopes(self):
        """(d ln rho_EM/d ln T, d(rho_EM - 3 P_EM)/d a) (B,) at the prepared state and vacuum mass,
        a the relative move of rho_EM: one forward-mode pass per prepare, run outside any jvp."""
        if self._slopes is None:
            T = self.get_temperature()
            per_row = torch.func.vmap(self._eos)  # per sample, as forward
            eos_of = lambda t: per_row(t, self.mass_vac, self.condition)  # noqa: E731
            (rho, _), (drho, dtrace) = torch.func.jvp(eos_of, (T,), (T,))
            self._slopes = (drho / rho, dtrace * rho / drho)
        return self._slopes

    def trace_response(self):
        """(B,) d(rho_EM - 3 P_EM) per relative move of rho_EM, its fit."""
        return self.eos_slopes()[1]

    def pin_modes(self, y: torch.Tensor, f: torch.Tensor):
        """(..., 1) d ln f at the legs y per relative move of rho_EM: (1 - f) E/T over the first
        eos_slope, at the prepared mass (its own T dependence left out)."""
        T = self.get_temperature()
        dlnf = (1 + self.sign * f) * self.get_energy(y) / pad_like(T, y)
        return (dlnf / pad_like(self.eos_slopes()[0], y)).unsqueeze(-1)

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

    # rho_EM ignores y, so the skewed draw is an identity; sample() stays the real electron's
    def sample_skewed(self, nsamples: int):
        y = self.condition.new_ones(self.condition.shape[0], nsamples)
        return y, torch.zeros_like(y)

    def skewed_log_prob(self, y: torch.Tensor):
        return torch.zeros_like(y)

    def row_mass(self, g: torch.Tensor, p: torch.Tensor):
        # the fit is rho_EM, not the pair's g_p: the base's pair moment vanishes in annihilation
        return g / p


class PhotonParticle(EquilibriumParticle):
    """The photon (Bose), reading T_EM off the electron's parameter: the bath has one temperature
    dof. dofs above 2 are extra massless Bose dofs."""

    def __init__(self, electron, **kwargs):
        super().__init__(statistics="bose", condition_dim=electron.condition_dim, **kwargs)
        self.learn_temperature = True
        self.net = electron.net
