"""Named condition axes: their priors, their physical maps, and the grids a run reports on."""

from __future__ import annotations

import torch


def latent_grid(n, interior, *, device=None, dtype=None):
    """(n,) evenly spaced latent grid, strictly inside (-1, 1) if `interior`; odd n hits 0."""
    n = int(n)
    if n < 2:
        return torch.zeros(1, device=device, dtype=dtype)
    edge = 2.0 / (n + 1) if interior else 0.0
    return torch.linspace(-1.0 + edge, 1.0 - edge, n, device=device, dtype=dtype)


class LogAxis:
    """Log-uniform prior on the factor 10**(width*c); `width` is a half-width in decades."""

    interior = True

    def __init__(self, width: float):
        self.width = float(width)
        assert self.width > 0.0, (
            "log-prior width is a half-width in decades; pass no axis to disable"
        )

    def value(self, c):
        return 10.0 ** (self.width * c)


class LinearAxis:
    """Uniform prior on v = mid + half*c in [lo, hi]; its eval anchors sit at the bounds."""

    interior = False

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
        self._col = {k: i for i, k in enumerate(self.axes)}

    def __contains__(self, name) -> bool:
        return name in self.axes

    @property
    def dim(self) -> int:
        return len(self.axes)

    def zeros(self, *, device=None, dtype=None):
        """(1, dim) reference control point: the centre of every axis."""
        return torch.zeros(1, self.dim, device=device, dtype=dtype)

    def sample(self, n, *, device=None, dtype=None):
        """(n, dim) iid U(-1, 1): every row is its own control point, so nothing downstream may key
        on repeats. Column at a time, so adding an axis does not disturb the earlier ones' draw."""
        cols = [2.0 * torch.rand(n, 1, device=device, dtype=dtype) - 1.0 for _ in range(self.dim)]
        return torch.cat(cols, dim=-1) if cols else torch.zeros(n, 0, device=device, dtype=dtype)

    def value(self, name, condition):
        """Axis `name`'s physical value at each row of the (..., dim) latent `condition`."""
        assert name in self.axes, f"no condition axis {name!r} (have {list(self.axes)})"
        return self.axes[name].value(condition[..., self._col[name]])

    def eval_grid(self, counts, *, device=None, dtype=None):
        """(prod(counts), dim) report grid, axis 0 slowest; `counts` int or a dict by axis name."""
        return self._grid(counts, None, False, device, dtype)

    def gate_grid(self, counts, gate_points=None, *, device=None, dtype=None):
        """Gate grid: every axis spans its bounds at `gate_points` (or the eval count)."""
        return self._grid(counts, gate_points, True, device, dtype)

    def _grid(self, counts, gate_points, gate, device, dtype):
        counts = (
            [int(counts[k]) for k in self.axes]
            if isinstance(counts, dict)
            else [int(counts)] * self.dim
        )
        cols = []
        for a, n in zip(self.axes.values(), counts, strict=True):
            interior = False if gate else a.interior
            points = int(gate_points or n) if gate else n
            cols.append(latent_grid(points, interior, device=device, dtype=dtype))
        if not cols:
            return torch.zeros(1, 0, device=device, dtype=dtype)
        mesh = torch.meshgrid(*cols, indexing="ij")
        return torch.stack([m.reshape(-1) for m in mesh], dim=-1)
