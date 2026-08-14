"""The prior over a network's condition input: named axes, their sampling, and their eval grids.

Every axis is a prior on a latent ``c in [-1, 1]`` plus a map from that latent to a physical value;
[ConditionPrior] is the only container, holding zero or more of them in order, one tensor column
each. A run with no axes is the unconditional path and costs nothing.
"""

from __future__ import annotations

import math

import torch


class Axis:
    """One condition channel: a prior on the latent c in [-1, 1] plus the map to a physical value.

    `support` > 0 makes the prior DISCRETE on that many eval-grid points: sample() deals rows to the
    points in balanced counts, so every point is a stratum with ~n/S rows. Per-point ratio
    estimators (the nu->EM flux) are then unbiased with zero basis-truncation error, and every
    per-control-point meter reads at an actually-sampled point.

    A new prior is a subclass: `value` is the physical map, `sample`/`grid` the latent law."""

    interior = False  # eval-grid spacing; see grid()

    def __init__(self, support: int = 0):
        self.support = int(support or 0)
        assert self.support >= 0, "support is a point count, so >= 0"

    @property
    def enabled(self) -> bool:
        """False -> [ConditionPrior] drops the axis, so a degenerate knob needs no special case."""
        return True

    def sample(self, n, *, device=None, dtype=None):
        """(n, 1) latent: iid U(-1, 1), or -- with support > 0 -- a balanced shuffled deal onto the
        eval grid, so rows coincide EXACTLY and can be pooled (the flux needs several per)."""
        if self.support:
            g = self.grid(self.support, device=device, dtype=dtype)
            idx = (torch.arange(n, device=device) % self.support)[torch.randperm(n, device=device)]
            return g[idx]
        return 2.0 * torch.rand(n, 1, device=device, dtype=dtype) - 1.0

    def grid(self, n, *, full=False, device=None, dtype=None):
        """(n, 1) latent grid. `interior` spaces the points strictly inside (-1, 1) -- a uniform
        draw supports the endpoints half as well as an interior point, so the fit is worst there --
        and `full` overrides back to the endpoint-inclusive span. Odd n keeps c = 0."""
        n = max(int(n), 1)
        if n == 1:
            return torch.zeros(1, 1, device=device, dtype=dtype)
        edge = 2.0 / (n + 1) if self.interior and not full else 0.0
        return torch.linspace(-1.0 + edge, 1.0 - edge, n, device=device, dtype=dtype).unsqueeze(-1)

    def value(self, c):
        """Physical coordinate at each row of this axis's own latent column."""
        raise NotImplementedError


class LogAxis(Axis):
    """Log-uniform prior on a multiplicative factor 10**(width*c).

    `width` is a half-width in decades OF THE FACTOR ITSELF, whatever it multiplies: a coupling
    strength (for a flat |M|^2 = g^2 that is g^2, not g) in experiments/best, a particle MASS in
    experiments/neff's scenario iia. width=0 disables the axis."""

    interior = True  # a reported curve at the prior's edge measures the edge, not the interior

    def __init__(self, width: float, support: int = 0):
        super().__init__(support)
        self.width = float(width)
        assert self.width >= 0.0, "log-prior width is a half-width in decades, so >= 0"

    @property
    def enabled(self) -> bool:
        return self.width > 0.0

    def value(self, c):
        return 10.0 ** (self.width * c)


class LinearAxis(Axis):
    """Uniform prior on a LINEAR coordinate v = mid + half*c, v in [lo, hi].

    The sibling of [LogAxis] for an axis whose physical range is narrow enough that a log scale buys
    nothing (e.g. the A' mass ratio r in experiments/neff scenario iia). Its eval anchors typically
    sit AT the bounds, so it keeps the endpoint-inclusive grid."""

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

    No axes -> the unconditional path: an (n, 0) sample with NO RNG draw and a single-row grid, so
    every unconditional run keeps its single-control-point behaviour. Axes that report themselves
    disabled (a width-0 [LogAxis]) are dropped at construction, so a knob turned off at the config
    surface needs no downstream branch."""

    def __init__(self, **axes):
        self.axes = {k: a for k, a in axes.items() if a is not None and a.enabled}
        self._col = {k: i for i, k in enumerate(self.axes)}

    def __contains__(self, name) -> bool:
        return name in self.axes

    @property
    def dim(self) -> int:
        return len(self.axes)

    @property
    def enabled(self) -> bool:
        return bool(self.axes)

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
        """(n, dim) latent, every axis drawn independently (a discrete axis keeps its balanced deal,
        a continuous one stays iid)."""
        cols = [a.sample(n, device=device, dtype=dtype) for a in self.axes.values()]
        return torch.cat(cols, dim=-1) if cols else torch.zeros(n, 0, device=device, dtype=dtype)

    def value(self, name, condition):
        """Axis `name`'s physical value at each row of the (..., dim) latent `condition`."""
        assert name in self.axes, f"no condition axis {name!r} (have {list(self.axes)})"
        return self.axes[name].value(condition[..., self._col[name]])

    def eval_grid(self, counts, *, device=None, dtype=None):
        """(prod(counts), dim) product grid to report on; axis 0 varies SLOWEST, so the rows come in
        axis-0 blocks. `counts` is an int for every axis, or a dict keyed by axis name (extra keys
        are ignored, so one dict serves a prior whether or not it carries the axis)."""
        return self._grid(counts, [False] * self.dim, device, dtype)

    def gate_grid(self, counts, *, device=None, dtype=None):
        """The pretrain gate's grid: the eval points on a DISCRETE axis (the march never draws any
        other), the endpoint-inclusive span on a continuous one (the gate rejects on the worst
        point, and a uniform draw supports the bounds least)."""
        return self._grid(counts, [not a.support for a in self.axes.values()], device, dtype)

    def _grid(self, counts, full, device, dtype):
        counts = (
            [int(counts[k]) for k in self.axes]
            if isinstance(counts, dict)
            else [int(counts)] * self.dim
        )
        cols = [
            a.grid(n, full=f, device=device, dtype=dtype)[:, 0]
            for a, n, f in zip(self.axes.values(), counts, full, strict=True)
        ]
        if not cols:
            return torch.zeros(1, 0, device=device, dtype=dtype)
        mesh = torch.meshgrid(*cols, indexing="ij")
        return torch.stack([m.reshape(-1) for m in mesh], dim=-1)


def condition_groups(condition, min_rows=2.0):
    """(inverse indices (Ns,), n_groups) of a batch's condition strata -- rows sharing a control
    point EXACTLY on every column -- or None when there is nothing to resolve. Keyed off the drawn
    tensor, not the prior, so the pin rows and the flux can stratify without holding one.

    None means "one global group": no condition channel, a single unique point, or fewer than
    `min_rows` rows per point on average -- which is what a CONTINUOUS prior gives, since every row
    is then its own stratum. Pass `min_rows=1` to accept those one-row strata anyway (the nu->EM
    flux does, and warns instead, because its own floor is higher and it wants to say so).

    This is the discrete-support counterpart of a global polynomial basis, and replaces one: a
    Legendre projection of a per-control-point quantity was measured biased by truncation, at every
    order that was affordable, while rows that sit exactly AT the control points carry none."""
    if condition is None or condition.ndim != 2 or condition.shape[-1] == 0:
        return None
    vals, inv = torch.unique(condition, dim=0, return_inverse=True)
    n_groups = int(vals.shape[0])
    if n_groups <= 1 or condition.shape[0] < min_rows * n_groups:
        return None
    return inv.reshape(-1), n_groups
