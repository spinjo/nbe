"""BEST's collision-integral convention: |M|^2 = coupling^2, flat, no identical-particle symmetry
divisor (besthep.py matrix_element: "symmetry factors included in coupling"). This differs from
experiments/phi4 (amp_LO = coupling^2/symmetry_factor, no rate multiplicity) -- do not mix the two;
the multiplicity here (set by the caller, beans/bath.py::CollisionTerm) carries BEST's rate factor
instead (see BEST_BENCHMARK_PLAN.md sec. 5.0)."""

import torch

from beans.bath import CollisionTerm


class BestCollisionTerm(CollisionTerm):
    """soft_floor guards the 2->3 blow-up: the mixture represents g=y^2 f, so f=g/y^2 is a physical
    ~O(1) occupation for |p| >~ 1e-4 but diverges numerically as |p|->0 (a parametrization artifact,
    the true f(0) is finite). A 2->3 final state can put one particle near rest (|p|->0), and the
    below-threshold samples are zeroed to |p|=0 -- both then hit that divergence. get_Lambda clamps
    every leg |p| to self.eps before evaluating f; we raise that floor to soft_floor for the
    f-evaluation only, which reads f at
    its flat physical value instead of the artifact. 2->2/3->2 legs never go soft so this is a no-op
    there."""

    def __init__(self, *args, coupling=1.0, soft_floor=1e-2, **kwargs):
        super().__init__(*args, **kwargs)
        self.coupling = coupling
        self.soft_floor = soft_floor

    def get_amplitude(self, p):
        s = p[..., 0, 0]  # (B, N) shape carrier
        return self.coupling**2 * torch.ones_like(s), 0.0

    def get_Lambda(self, p):
        # raise the momentum clamp floor (self.eps) to soft_floor for the f-evaluation only, then restore.
        # Delegates the Lambda logic to the base so it tracks any core get_Lambda change.
        saved_eps = self.eps
        self.eps = max(self.eps, self.soft_floor)
        try:
            return super().get_Lambda(p)
        finally:
            self.eps = saved_eps
