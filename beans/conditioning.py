"""Named condition axes: their priors and their physical maps."""

from __future__ import annotations

import torch


class LogAxis:
    """Log-uniform prior on the factor 10**(width*c); width is a half-width in decades."""

    def __init__(self, width: float):
        self.width = float(width)
        assert self.width > 0.0, "width is a half-width in decades; pass no axis to disable"

    def value(self, c):
        return 10.0 ** (self.width * c)


class LinearAxis:
    """Uniform prior on v = mid + half*c in [lo, hi]."""

    def __init__(self, lo: float, hi: float):
        lo, hi = float(lo), float(hi)
        assert hi > lo, "linear prior needs hi > lo"
        self.mid, self.half = 0.5 * (hi + lo), 0.5 * (hi - lo)

    def value(self, c):
        return self.mid + self.half * c


class ConditionPrior:
    """The prior over a network's condition input: ordered named axes, one tensor column each."""

    def __init__(self, **axes):
        self.axes = {k: a for k, a in axes.items() if a is not None}
        self.dim = len(self.axes)

    def __contains__(self, name) -> bool:
        return name in self.axes

    def zeros(self, *, device=None, dtype=None):
        """(1, dim) reference control point: the centre of every axis."""
        return torch.zeros(1, self.dim, device=device, dtype=dtype)

    def sample(self, n, *, device=None, dtype=None, stratified=False):
        """(n, dim) U(-1, 1): every row is its own control point, so nothing downstream may key on
        repeats. Column at a time, so adding an axis does not disturb the earlier ones' draw.
        stratified makes each column its own jittered permutation of the n strata (a Latin
        hypercube): same marginals, without the axes' main-effect variance in a row average."""
        cols = []
        for _ in range(self.dim):
            u = torch.rand(n, 1, device=device, dtype=dtype)
            if stratified:
                u = (torch.randperm(n, device=device).unsqueeze(-1) + u) / n
            cols.append(2.0 * u - 1.0)
        return torch.cat(cols, dim=-1) if cols else torch.zeros(n, 0, device=device, dtype=dtype)

    def value(self, name, condition):
        """Axis name's physical value at each row of the (..., dim) latent condition."""
        assert name in self.axes, f"no condition axis {name!r} (have {list(self.axes)})"
        return self.axes[name].value(condition[..., list(self.axes).index(name)])
