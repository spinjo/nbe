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

    def __init__(self, *args, coupling=1.0, soft_floor=1e-2, **kwargs):
        super().__init__(*args, **kwargs)
        self.coupling = coupling
        self.soft_floor = soft_floor
        self.f_eval_floor = max(self.eps, soft_floor)

    def get_amplitude(self, p):
        s = p[..., 0, 0]  # (B, N) shape carrier
        return self.coupling**2 * torch.ones_like(s), 0.0
