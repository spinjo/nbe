"""BEST's collision-integral convention: |M|^2 = coupling^2, flat, no identical-particle symmetry
divisor -- differs from experiments/phi4 (amp_LO = coupling^2/symmetry_factor, no rate multiplicity);
do not mix the two. The multiplicity (set in experiments/best/bath.py, consumed by
beans/bath.py::CollisionTerm) carries BEST's rate factor instead."""

import torch

from beans.bath import CollisionTerm
from beans.conditioning import ConditionPrior


class BestCollisionTerm(CollisionTerm):
    """Raises the base get_Lambda's per-leg |p| floor (f_eval_floor) to guard the 2->3 blow-up:
    f=g/y^2 diverges numerically as |p|->0 even though the true f(0) is finite (a parametrization
    artifact), and a 2->3 final state can put a leg near rest. The floor applies to EVERY leg,
    including the observed one; on 2->2/3->2 it is negligible rather than a no-op."""

    def __init__(self, *args, coupling=1.0, condition_prior=None, f_eval_floor=1e-2, **kwargs):
        super().__init__(*args, f_eval_floor=f_eval_floor, **kwargs)
        self.coupling = coupling
        # makes |M|^2 = coupling^2 * the coupling axis's factor per-row; read off the LIVE prepared
        # particle, so a row's coupling and its f are the same physical point by construction
        self.condition_prior = condition_prior or ConditionPrior()

    def coupling_sq(self):
        """coupling^2 per outer row: a float without a coupling axis, else a (B, 1) column."""
        if "coupling" not in self.condition_prior:
            return self.coupling**2
        factor = self.condition_prior.value("coupling", self.particles[0].condition)
        return self.coupling**2 * factor.reshape(-1, 1)

    def get_amplitude(self, p):
        s = p[..., 0, 0]  # (B, N) shape carrier
        return self.coupling_sq() * torch.ones_like(s), 0.0
