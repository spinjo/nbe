"""Named condition axes: their priors, their physical maps, and the grids a run reports on."""

from __future__ import annotations

import torch


class Axis:
    """One condition channel: a prior on a latent c in [-1, 1] plus its map to a physical value."""

    interior = False

    def grid(self, n, interior=False, *, device=None, dtype=None):
        """(n, 1) evenly spaced latent grid, strictly inside (-1, 1) if `interior`; odd n hits 0."""
        n = max(int(n), 1)
        if n == 1:
            return torch.zeros(1, 1, device=device, dtype=dtype)
        edge = 2.0 / (n + 1) if interior else 0.0
        return torch.linspace(-1.0 + edge, 1.0 - edge, n, device=device, dtype=dtype).unsqueeze(-1)

    def value(self, c):
        """Physical coordinate at each row of this axis's own latent column."""
        raise NotImplementedError


class LogAxis(Axis):
    """Log-uniform prior on the factor 10**(width*c); `width` is a half-width in decades."""

    interior = True

    def __init__(self, width: float):
        self.width = float(width)
        assert self.width > 0.0, (
            "log-prior width is a half-width in decades; pass no axis to disable"
        )

    def value(self, c):
        return 10.0 ** (self.width * c)


class LinearAxis(Axis):
    """Uniform prior on v = mid + half*c in [lo, hi]; its eval anchors sit AT the bounds."""

    def __init__(self, lo: float, hi: float):
        self.lo, self.hi = float(lo), float(hi)
        assert self.hi > self.lo, "linear prior needs hi > lo"

    @property
    def mid(self) -> float:
        return 0.5 * (self.hi + self.lo)

    def value(self, c):
        return self.mid + 0.5 * (self.hi - self.lo) * c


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

    def zeros(self, n: int = 1, *, device=None, dtype=None):
        """(n, dim) reference control point: the centre of every axis."""
        return torch.zeros(n, self.dim, device=device, dtype=dtype)

    def sample(self, n, *, device=None, dtype=None):
        """(n, dim) latent, every axis drawn independently and iid U(-1, 1) down the batch: every
        row is its own control point. The march learns the FULL continuous dependence, so nothing
        downstream may key on repeated condition values. Column-at-a-time, so adding an axis does
        not disturb the earlier ones' draw."""
        cols = [2.0 * torch.rand(n, 1, device=device, dtype=dtype) - 1.0 for _ in range(self.dim)]
        return torch.cat(cols, dim=-1) if cols else torch.zeros(n, 0, device=device, dtype=dtype)

    def value(self, name, condition):
        """Axis `name`'s physical value at each row of the (..., dim) latent `condition`."""
        assert name in self.axes, f"no condition axis {name!r} (have {list(self.axes)})"
        return self.axes[name].value(condition[..., self._col[name]])

    def eval_grid(self, counts, *, device=None, dtype=None):
        """(prod(counts), dim) report grid, axis 0 slowest; `counts` int or a dict by axis name."""
        return self._grid(counts, None, False, device, dtype)

    def gate_grid(self, counts, continuous_points=None, *, device=None, dtype=None):
        """Gate grid: every axis spans its bounds at `continuous_points` (or the eval count)."""
        return self._grid(counts, continuous_points, True, device, dtype)

    def _grid(self, counts, continuous_points, gate, device, dtype):
        counts = (
            [int(counts[k]) for k in self.axes]
            if isinstance(counts, dict)
            else [int(counts)] * self.dim
        )
        cols = []
        for a, n in zip(self.axes.values(), counts, strict=True):
            # the gate walks its points in a python loop, so it gets its own (coarser) count; it
            # spans the bounds, while the eval grid keeps each axis's own endpoint policy
            interior = False if gate else a.interior
            cols.append(
                a.grid(
                    int(continuous_points or n) if gate else n, interior, device=device, dtype=dtype
                )[:, 0]
            )
        if not cols:
            return torch.zeros(1, 0, device=device, dtype=dtype)
        mesh = torch.meshgrid(*cols, indexing="ij")
        return torch.stack([m.reshape(-1) for m in mesh], dim=-1)
