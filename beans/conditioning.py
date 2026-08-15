"""The prior over a network's condition input: named axes, their sampling, and their eval grids.

An axis is a prior on a latent ``c in [-1, 1]`` plus the map from that latent to a physical value;
[ConditionPrior] is the only container, holding zero or more of them in order, one tensor column
each. No axes is the unconditional path and costs nothing.
"""

from __future__ import annotations

import math

import torch


class Axis:
    """One condition channel; subclass for a new prior (`value` is the physical map, `sample`/`grid`
    the latent law).

    `support` > 0 makes the axis DISCRETE on that many eval points: sample() deals rows to them in
    balanced counts, so every point is a stratum of ~n/S rows. Per-point ratio estimators (the
    nu->EM flux) are then unbiased, and every per-control-point meter reads at a sampled point."""

    interior = False  # this axis's own eval-grid spacing; see grid()

    def __init__(self, support: int = 0):
        self.support = int(support or 0)
        assert self.support >= 0, "support is a point count, so >= 0"

    def sample(self, n, *, device=None, dtype=None):
        """(n, 1) latent: iid U(-1, 1), or -- discrete -- a balanced shuffled deal onto the eval
        grid, so rows coincide EXACTLY and can be pooled (the flux needs several per point)."""
        if self.support:
            g = self.grid(self.support, self.interior, device=device, dtype=dtype)
            idx = (torch.arange(n, device=device) % self.support)[torch.randperm(n, device=device)]
            return g[idx]
        return 2.0 * torch.rand(n, 1, device=device, dtype=dtype) - 1.0

    def grid(self, n, interior=False, *, device=None, dtype=None):
        """(n, 1) evenly spaced latent grid; `interior` keeps it strictly inside (-1, 1), where a
        uniform draw supports the points best. Odd n keeps c = 0 either way."""
        n = max(int(n), 1)
        if n == 1:
            return torch.zeros(1, 1, device=device, dtype=dtype)
        edge = 2.0 / (n + 1) if interior else 0.0
        return torch.linspace(-1.0 + edge, 1.0 - edge, n, device=device, dtype=dtype).unsqueeze(-1)

    def value(self, c):
        """Physical coordinate at each row of this axis's own latent column."""
        raise NotImplementedError


class LogAxis(Axis):
    """Log-uniform prior on a multiplicative factor 10**(width*c). `width` is a half-width in decades
    OF THE FACTOR ITSELF: a coupling^2 in experiments/best, a mass in experiments/neff scenario iia."""

    interior = True  # a curve reported at the prior's edge measures the edge, not the interior

    def __init__(self, width: float, support: int = 0):
        super().__init__(support)
        self.width = float(width)
        assert self.width > 0.0, (
            "log-prior width is a half-width in decades; pass no axis to disable"
        )

    def value(self, c):
        return 10.0 ** (self.width * c)


class LinearAxis(Axis):
    """Uniform prior on a LINEAR coordinate v = mid + half*c, v in [lo, hi].

    [LogAxis]'s sibling for a range too narrow for a log scale (the A' mass ratio r in
    experiments/neff scenario iia). Its eval anchors sit AT the bounds, so it keeps the endpoints."""

    def __init__(self, lo: float, hi: float, support: int = 0):
        super().__init__(support)
        self.lo, self.hi = float(lo), float(hi)
        assert self.hi > self.lo, "linear prior needs hi > lo"

    @property
    def mid(self) -> float:
        return 0.5 * (self.hi + self.lo)

    def value(self, c):
        return self.mid + 0.5 * (self.hi - self.lo) * c


class ConditionPrior:
    """The prior over a network's condition input: ordered NAMED axes, one tensor column each.

    A `None` axis is dropped, so a knob turned off at the config surface needs no downstream branch.
    No axes -> the unconditional path: an (n, 0) sample with NO RNG draw and a single-row grid."""

    def __init__(self, **axes):
        self.axes = {k: a for k, a in axes.items() if a is not None}
        self._col = {k: i for i, k in enumerate(self.axes)}

    def __contains__(self, name) -> bool:
        return name in self.axes

    @property
    def dim(self) -> int:
        return len(self.axes)

    @property
    def support(self) -> int:
        """Product of the axis supports, or 0 if ANY axis is continuous -- one continuous column
        makes every drawn row unique, so the product is not a stratification."""
        counts = [a.support for a in self.axes.values()]
        return math.prod(counts) if counts and all(counts) else 0

    def zeros(self, n: int = 1, *, device=None, dtype=None):
        """(n, dim) reference control point: the centre of every axis."""
        return torch.zeros(n, self.dim, device=device, dtype=dtype)

    def sample(self, n, *, device=None, dtype=None):
        """(n, dim) latent, every axis drawn independently."""
        cols = [a.sample(n, device=device, dtype=dtype) for a in self.axes.values()]
        return torch.cat(cols, dim=-1) if cols else torch.zeros(n, 0, device=device, dtype=dtype)

    def value(self, name, condition):
        """Axis `name`'s physical value at each row of the (..., dim) latent `condition`."""
        assert name in self.axes, f"no condition axis {name!r} (have {list(self.axes)})"
        return self.axes[name].value(condition[..., self._col[name]])

    def eval_grid(self, counts, *, device=None, dtype=None):
        """(prod(counts), dim) product grid to report on, axis 0 varying SLOWEST. `counts` is an int
        for every axis or a dict keyed by axis name (extra keys ignored, so one dict serves a prior
        whether or not it carries the axis). Each axis contributes its own eval spacing."""
        return self._grid(counts, [a.interior for a in self.axes.values()], device, dtype)

    def gate_counts(self, counts, points=None):
        """Per-axis point counts for gate_grid. A DISCRETE axis is gated on its SUPPORT whatever is
        asked for -- the march draws no other value there, so a gate anywhere else validates a
        control point nothing ever marches. A continuous axis takes `points` when given (the gate
        walks its grid in a Python loop, so a fine eval scan cannot be followed) and its eval count
        otherwise."""
        return {k: a.support or int(points or counts[k]) for k, a in self.axes.items()}

    def gate_grid(self, counts, *, device=None, dtype=None):
        """The pretrain gate's grid: the eval points on a DISCRETE axis (the march draws no other),
        the endpoint-inclusive span on a continuous one (the gate rejects on the worst point, and a
        uniform draw supports the bounds least)."""
        interior = [a.interior and bool(a.support) for a in self.axes.values()]
        return self._grid(counts, interior, device, dtype)

    def _grid(self, counts, interior, device, dtype):
        counts = (
            [int(counts[k]) for k in self.axes]
            if isinstance(counts, dict)
            else [int(counts)] * self.dim
        )
        cols = [
            a.grid(n, i, device=device, dtype=dtype)[:, 0]
            for a, n, i in zip(self.axes.values(), counts, interior, strict=True)
        ]
        if not cols:
            return torch.zeros(1, 0, device=device, dtype=dtype)
        mesh = torch.meshgrid(*cols, indexing="ij")
        return torch.stack([m.reshape(-1) for m in mesh], dim=-1)


def condition_groups(condition, min_rows=2.0, columns=None):
    """(inverse indices (Ns,), n_groups) of a batch's condition strata -- rows sharing a control
    point EXACTLY on every column of `columns` (all of them by default) -- or None when there is
    nothing to resolve. Keyed off the drawn tensor, not the prior, so the pin rows and the flux can
    stratify without holding one.

    None means one global group: no condition channel, a single unique point, or fewer than
    `min_rows` rows per point on average, which is what a CONTINUOUS prior gives. Pass `min_rows=1`
    to accept those one-row strata anyway (the nu->EM flux does, and warns instead)."""
    if condition is None or condition.ndim != 2 or condition.shape[-1] == 0:
        return None
    key = condition if columns is None else condition[:, list(columns)]
    vals, inv = torch.unique(key, dim=0, return_inverse=True)
    n_groups = int(vals.shape[0])
    if n_groups <= 1 or condition.shape[0] < min_rows * n_groups:
        return None
    return inv.reshape(-1), n_groups


def stratum_columns(condition, min_rows):
    """The columns a batch can afford to stratify on at `min_rows` rows per stratum, coarsest axis
    first, as a sorted index tuple -- empty when even the coarsest cannot be afforded.

    A discrete axis contributes a handful of distinct values; a continuous one contributes a value
    per row and so shatters any stratum it enters. Dropping it from the key instead leaves the
    stratum carrying a PRIOR AVERAGE over that axis -- second order in the axis width -- where
    keeping it leaves a ratio of integrands, which is first order. Coarsest first, because a
    stratum count is the product over the kept axes and the coarse ones buy the most resolution
    per row spent."""
    if condition is None or condition.ndim != 2 or condition.shape[-1] == 0:
        return ()
    n_rows = condition.shape[0]
    sizes = sorted(
        (int(torch.unique(condition[:, j]).numel()), j) for j in range(condition.shape[-1])
    )
    keep, n_groups = [], 1
    for size, j in sizes:
        if n_groups * size * min_rows > n_rows:
            break
        n_groups *= size
        keep.append(j)
    return tuple(sorted(keep))
