"""EM-sector pseudo-species for the Neff march.

`EMParticle` is the electron equilibrium node, but its natgrad FIT quantity is the shared EM energy
density ``rho_EM(T) = rho_e(T) + rho_gamma(T)`` (a single moment, not a per-momentum ``y^2 f``). This
turns the EM energy balance (eq. 243) into a plain Boltzmann step for the one ``log(T_EM/T0)`` parameter,
solved by the standard Picard / natgrad / PI machinery. The photon stays a separate bath particle;
``get_energy_density`` returns the electron energy only (no double count), while the fit target carries
both.
"""

import math

import torch

from beans.quadrature import get_nodes_weights
from beans.particle import EquilibriumParticle


class EMParticle(EquilibriumParticle):
    def __init__(self, *args, photon_dofs: int = 2, **kwargs):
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
        # number/energy pin on it would be circular. Every pin path gates on net.learn_eta.
        self.net.learn_eta = False
        self.supports_pins = False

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

    def _rho_em(self, T, mass):
        return self._electron_energy(T, mass) + self._photon_energy(T)

    # --- natgrad fit surface: g := rho_EM(T(theta)), a single moment (per-sample scalar; y unused) ---
    def forward(self, rho: torch.Tensor, y: torch.Tensor, mass: torch.Tensor):
        params = self.net(rho.unsqueeze(0)).squeeze(0)
        T, _ = self._T_mu_from_params(params, mass)
        return self._rho_em(T, mass)

    def fit_quantity(self, rho: torch.Tensor, y: torch.Tensor):
        return torch.func.vmap(self)(rho, y, *self.natgrad_constants(rho))

    def sample(self, nsamples: int):
        # dummy nodes: the fit is at the moment level (rho_EM is y-independent), so q = 1 and every
        # outer slot carries the same scalar equation. The electron's role as a collision PARTNER is
        # unaffected -- the neutrino operator reads its f via get_f at the neutrino momenta, not here.
        y = self.rho.new_ones(self.rho.shape[0], nsamples)
        return y, torch.zeros_like(y)

    def get_log_prob(self, y: torch.Tensor):
        return torch.zeros_like(y)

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
