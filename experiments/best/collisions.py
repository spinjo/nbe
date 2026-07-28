"""BEST's collision-integral convention: |M|^2 = coupling^2, flat, no identical-particle symmetry
divisor -- differs from experiments/phi4 (amp_LO = coupling^2/symmetry_factor, no rate multiplicity);
do not mix the two. The multiplicity (set by the caller, beans/bath.py::CollisionTerm) carries BEST's
rate factor instead."""

import torch

from beans.bath import CollisionTerm


class BestCollisionTerm(CollisionTerm):
    """soft_floor guards the 2->3 blow-up: f=g/y^2 diverges numerically as |p|->0 even though the true
    f(0) is finite (a parametrization artifact), and a 2->3 final state can put a leg near rest. We
    raise the base get_Lambda's per-leg |p| floor (self.f_eval_floor) to soft_floor so f is read at its
    flat physical value there; 2->2/3->2 legs never go soft, so this is a no-op for them."""

    def __init__(self, *args, coupling=1.0, rho_prior=None, soft_floor=1e-2, **kwargs):
        super().__init__(*args, **kwargs)
        self.coupling = coupling
        # makes |M|^2 = coupling^2 * scale(rho) per-row; read off the LIVE prepared particle, so a
        # row's coupling and its f are the same physical point by construction
        self.rho_prior = rho_prior
        self.soft_floor = soft_floor
        self.f_eval_floor = max(self.eps, soft_floor)

    def coupling_sq(self):
        """coupling^2 per outer row: a float without a prior, else a (B, 1) column."""
        if self.rho_prior is None or not self.rho_prior.enabled:
            return self.coupling**2
        return self.coupling**2 * self.rho_prior.scale(self.particles[0].rho).reshape(-1, 1)

    def get_amplitude(self, p):
        s = p[..., 0, 0]  # (B, N) shape carrier
        return self.coupling_sq() * torch.ones_like(s), 0.0
