"""Named condition axes: their priors and their physical maps."""

import torch


class LogAxis:
    """Log-uniform prior on the factor 10**(width*c); width is a half-width in decades."""

    def __init__(self, width):
        self.width = float(width)

    def value(self, c):
        return 10.0 ** (self.width * c)


class LinearAxis:
    """Uniform prior on v = mid + half*c in [lo, hi]."""

    def __init__(self, lo, hi):
        lo, hi = float(lo), float(hi)
        self.mid, self.half = 0.5 * (hi + lo), 0.5 * (hi - lo)

    def value(self, c):
        return self.mid + self.half * c


class ConditionPrior:
    """The prior over a network's condition input: ordered named axes, one tensor column each."""

    def __init__(self, **axes):
        self.axes = {k: a for k, a in axes.items() if a is not None}
        self.dim = len(self.axes)

    def __contains__(self, name):
        return name in self.axes

    def zeros(self, *, device=None, dtype=None):
        """(1, dim) reference control point: the centre of every axis."""
        return torch.zeros(1, self.dim, device=device, dtype=dtype)

    def sample(self, n, *, device=None, dtype=None):
        """(n, dim) U(-1, 1), a column at a time so a new axis leaves earlier draws intact."""
        cols = [2.0 * torch.rand(n, 1, device=device, dtype=dtype) - 1.0 for _ in range(self.dim)]
        return torch.cat(cols, dim=-1) if cols else torch.zeros(n, 0, device=device, dtype=dtype)

    def value(self, name, condition):
        """Axis name's physical value at each row of the (..., dim) latent condition."""
        return self.axes[name].value(condition[..., list(self.axes).index(name)])
