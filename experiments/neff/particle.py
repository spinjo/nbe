"""EM-sector pseudo-species for the Neff march.

`EMParticle` is the electron equilibrium node, but its natgrad FIT quantity is the shared EM energy
density ``rho_EM(T) = rho_e(T) + rho_gamma(T)`` (a single moment, not a per-momentum ``y^2 f``). This
turns the EM energy balance (eq. 243) into a plain Boltzmann step for the one ``log(T_EM/T0)`` parameter,
solved by the standard Picard / natgrad / PI machinery. The photon stays a separate bath particle;
``get_energy_density`` returns the electron energy only (no double count), while the fit target carries
both.

With ``qed_order > 0`` the finite-T QED EoS corrections of ``beans/qed.py`` are added to the whole EM
bath through the electron: to the fit quantity (which QED-corrects the T <-> rho_EM inversion) and to
the energy/pressure moments (which QED-corrects the trace source and the Hubble rate).
"""

import math

import torch

from beans.particle import EquilibriumParticle
from beans.qed import QED_ORDERS, make_qed_nodes, qed_correction
from beans.quadrature import get_nodes_weights


class EMParticle(EquilibriumParticle):
    def __init__(
        self, *args, photon_dofs: int = 2, qed_order: int = 0, qed_num_quad_2d: int = 32, **kwargs
    ):
        kwargs.setdefault("learn_temperature", True)
        super().__init__(*args, **kwargs)
        assert not self.is_boson, "EMParticle wraps the (fermionic) electron"
        assert self.learn_temperature and not self.learn_chemical_potential, (
            "EMParticle marches the single log(T_EM/T0) parameter"
        )
        self._photon_dofs = float(photon_dofs)
        # fixed quadrature nodes for the differentiable, control-flow-free electron energy moment (mu=0,
        # so the degenerate escalation in _get_equi_moments is unneeded and would break vmap+grad).
        # hermgauss avoids the fp64 Laguerre nl<=186 ceiling; forced explicitly (not adaptive) since m/T
        # crosses the laguerre/hermgauss threshold as x evolves.
        nodes, weights = get_nodes_weights(self.num_quad, use_hermgauss=self._use_hermgauss)
        self.register_buffer("_em_nodes", nodes)
        self.register_buffer("_em_weights", weights)
        # opt the EM species out of the pin channels: T is the fit target, so a
        # number/energy pin on it would be circular. Every pin path gates on p.supports_pins.
        self.supports_pins = False
        # finite-T QED EoS corrections (beans/qed.py): off by default, so qed_order=0 reproduces the
        # ideal-gas EM sector exactly. The 2D log-kernel nodes are run constants; persistent=False
        # keeps state_dict() unchanged so existing checkpoints still load.
        self._qed_order = int(qed_order)
        assert self._qed_order in QED_ORDERS, f"qed_order={qed_order} not in {QED_ORDERS}"
        if self._qed_order:
            assert self.dofs == 4, "beans/qed.py bakes in the e+- dofs=4 moment prefactor"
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
        # differentiable rho_e(T) = 3 P_e + 2 m^2 eta_e via Gauss-Hermite (the EM-source quadrature;
        # see the class docstring), mu=0 (mirrors the fermion branch of
        # EquilibriumParticle._get_equi_moments without the data-dependent escalation).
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
        # (rho_QED, P_QED) for the whole EM bath, attached to the electron (the photon stays pure);
        # zeros at qed_order=0, where the node buffers do not exist.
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
        )

    def qed_eos_reference(self):
        """`qed_eos` as a standalone (T, mass) callable, or None when the corrections are off.

        The entropy reference (experiments/neff/analytic.py) needs the march's own nodes and order so
        that max|T_EM - T_ref| keeps measuring the integrator rather than the QED shift. It builds its
        own scalar tensors, so hop them onto this particle's device."""
        if not self._qed_order:
            return None
        dev = self._em_nodes.device
        return lambda T, mass: self.qed_eos(T.to(dev), mass.to(dev))

    def _rho_em(self, T, mass):
        rho = self._electron_energy(T, mass) + self._photon_energy(T)
        if self._qed_order:
            # the natgrad T <-> rho_EM inversion is an exact Newton solve on an autodiff Jacobian,
            # so correcting the fit quantity is all that is needed -- no drho_QED/dT by hand.
            rho = rho + self.qed_eos(T, mass)[0]
        return rho

    def prepare(self, rho: torch.Tensor):
        super().prepare(rho)
        if self._qed_order:
            # keeps the moment accessors in step with _rho_em: the EM energy-balance source
            # (NeffNoMixing._em_step_term) and the Hubble rho_total both read them. eta/number stay
            # ideal -- the QED piece is not a 2 m^2 eta trace. Shapes are per-rho (n,) like the
            # stored moments; an (n,1) would broadcast the densities out to (n,n).
            rho_qed, P_qed = self.qed_eos(self.get_temperature(), self.mass)
            self.energy_density = self.energy_density + rho_qed
            self.pressure_density = self.pressure_density + P_qed

    # --- natgrad fit surface: g := rho_EM(T(theta)), a single moment (per-sample scalar; y unused) ---
    def forward(self, rho: torch.Tensor, y: torch.Tensor, mass: torch.Tensor):
        params = self.net(rho.unsqueeze(0)).squeeze(0)
        T, _ = self._T_mu_from_params(params, mass)
        return self._rho_em(T, mass)

    def fit_quantity(self, rho: torch.Tensor, y: torch.Tensor):
        return torch.func.vmap(self)(rho, y, *self.natgrad_constants(rho))

    def sample(self, nsamples: int):
        # dummy nodes for the OUTER fit surface only: the fit is at the moment level (rho_EM is
        # y-independent), so q = 1 and every outer slot carries the same scalar equation. Collision
        # partner draws go through sample_partner/partner_log_prob, which stay physical.
        y = self.rho.new_ones(self.rho.shape[0], nsamples)
        return y, torch.zeros_like(y)

    def get_log_prob(self, y: torch.Tensor):
        return torch.zeros_like(y)

    # free-incoming-leg draws in bath.sample_phase_space need REAL electron momenta: route the
    # partner surface past the moment-level dummies to the physical FD sampler. The parent sampler
    # attaches its log_prob through the (here dummied) virtual get_log_prob, so recompute it
    # non-virtually on the drawn momenta.
    def sample_partner(self, nsamples: int):
        y, _ = EquilibriumParticle.sample(self, nsamples)
        return y, EquilibriumParticle.get_log_prob(self, y)

    def partner_log_prob(self, y: torch.Tensor):
        return EquilibriumParticle.get_log_prob(self, y)

    # sample()/get_log_prob are dummies (moment-level fit, q=1), so the energy-tilted outer surface must
    # be the identity too -- otherwise a number/energy g_measure would draw real electron momenta with a
    # bogus E/<E> density. Mirror the base contract (see AbstractParticle.outer_log_prob).
    def sample_outer(self, nsamples: int, power: int | None = None):
        return self.sample(nsamples)

    def outer_log_prob(self, y: torch.Tensor, power: int | None = None):
        return self.get_log_prob(y)

    # same identity contract for the stratified sampler: no real Gamma-mixture law to declare.
    def stratified_law(self, measure: str):
        return None
