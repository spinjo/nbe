"""FSAL old-node collision field: the converged collision of one x-step, cached as a 1-D scalar
field of the outer momentum and queried at the next step's re-sampled y_s.

H is constant across outer samples (single rho0 control point), so y^2*(C/H) is a smooth 1-D field
of y -- cheap to represent by a sorted linear interpolant. This is scalar-field interpolation, NOT
the unsafe gamma-mixture parameter interpolation (see trajectory.restore_interpolated)."""

from collections import namedtuple

import torch

OldStep = namedtuple(
    "OldStep", ["step_term", "std"]
)  # frozen old-node term queried at the live y_s

# frozen previous-solution snapshot (params + theta-independent consts) for multistep history (BDF2)
FrozenSolution = namedtuple("FrozenSolution", ["params", "consts"])


def interp1d(xq, x, v):
    """Linear interpolation of v(x) at query points xq, clamped to the endpoints (x must be sorted)."""
    idx = torch.searchsorted(x, xq).clamp(1, x.numel() - 1)
    x0, x1 = x[idx - 1], x[idx]
    v0, v1 = v[idx - 1], v[idx]
    t = ((xq - x0) / (x1 - x0).clamp(min=torch.finfo(x.dtype).tiny)).clamp(0.0, 1.0)
    return v0 + t * (v1 - v0)


class NodeCollision:
    """Frozen old-node step term s_n(y) = y^2*(C/H) with its MC std, sorted by y for interp1d query."""

    def __init__(self, y, step_term, std):
        order = torch.argsort(y.reshape(-1))
        self.y = y.reshape(-1)[order].detach()
        self.step_term = step_term.reshape(-1)[order].detach()
        self.std = std.reshape(-1)[order].detach()

    def query(self, y):
        """OldStep(step_term, std) interpolated onto the query momenta y (each shape (len(y),))."""
        yq = y.reshape(-1)
        return OldStep(interp1d(yq, self.y, self.step_term), interp1d(yq, self.y, self.std))
