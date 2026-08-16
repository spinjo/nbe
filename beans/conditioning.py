"""Named condition axes: their priors, their physical maps, and the grids a run reports on."""

from __future__ import annotations

import math

import torch


class Axis:
    """One condition channel: a prior on a latent c in [-1, 1] plus its map to a physical value."""

    interior = False

    def __init__(self, support: int = 0):
        self.support = int(support)
        assert self.support >= 0, "support is a point count, so >= 0"

    def sample(self, n, *, device=None, dtype=None):
        """(n, 1) latent: iid U(-1, 1), or a balanced deal onto the eval grid when discrete."""
        if self.support:
            g = self.grid(self.support, self.interior, device=device, dtype=dtype)
            idx = (torch.arange(n, device=device) % self.support)[torch.randperm(n, device=device)]
            return g[idx]
        return 2.0 * torch.rand(n, 1, device=device, dtype=dtype) - 1.0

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

    def __init__(self, width: float, support: int = 0):
        super().__init__(support)
        self.width = float(width)
        assert self.width > 0.0, (
            "log-prior width is a half-width in decades; pass no axis to disable"
        )

    def value(self, c):
        return 10.0 ** (self.width * c)


class LinearAxis(Axis):
    """Uniform prior on v = mid + half*c in [lo, hi]; its eval anchors sit AT the bounds."""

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
    """The prior over a network's condition input: ordered named axes, one tensor column each."""

    def __init__(self, **axes):
        self.axes = {k: a for k, a in axes.items() if a is not None}
        self._col = {k: i for i, k in enumerate(self.axes)}

    def __contains__(self, name) -> bool:
        return name in self.axes

    @property
    def dim(self) -> int:
        return len(self.axes)

    @property
    def stratified(self) -> bool:
        """Every axis discrete, so drawn rows land on control points several rows can share."""
        return bool(self.axes) and all(a.support for a in self.axes.values())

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
        """(prod(counts), dim) report grid, axis 0 slowest; `counts` int or a dict by axis name."""
        return self._grid(counts, None, False, device, dtype)

    def gate_grid(self, counts, continuous_points=None, *, device=None, dtype=None):
        """Gate grid: discrete axes on their eval points, continuous ones spanning their bounds."""
        return self._grid(counts, continuous_points, True, device, dtype)

    def _grid(self, counts, continuous_points, gate, device, dtype):
        counts = (
            [int(counts[k]) for k in self.axes]
            if isinstance(counts, dict)
            else [int(counts)] * self.dim
        )
        cols = []
        for a, n in zip(self.axes.values(), counts, strict=True):
            interior = a.interior
            if gate:
                n = a.support or int(continuous_points or n)
                interior = interior and bool(a.support)
            cols.append(a.grid(n, interior, device=device, dtype=dtype)[:, 0])
        if not cols:
            return torch.zeros(1, 0, device=device, dtype=dtype)
        mesh = torch.meshgrid(*cols, indexing="ij")
        return torch.stack([m.reshape(-1) for m in mesh], dim=-1)


def condition_groups(condition, min_rows=2.0, columns=None):
    """(inverse indices, n_groups) of the condition strata, or None below `min_rows` rows each."""
    if condition is None or condition.ndim != 2 or condition.shape[-1] == 0:
        return None
    key = condition if columns is None else condition[:, list(columns)]
    vals, inv = torch.unique(key, dim=0, return_inverse=True)
    n_groups = int(vals.shape[0])
    if n_groups <= 1 or condition.shape[0] < min_rows * n_groups:
        return None
    return inv, n_groups


def group_sum(v, inv, n_groups):
    """(n_groups,) per-stratum sums of the per-row `v`, REPRODUCIBLY.

    `index_add_` accumulates through CUDA atomics, so its summation order varies between otherwise
    identical calls and the result moves by an ulp. That ulp is not noise here: the Picard exit
    compares consecutive solve residuals against a relative threshold, so a tie-breaking bit decides
    whether a step accepts at iterate 4 or 8 -- states that differ by an O(1) factor in the residual
    while the solve is far from converged. A masked reduction has a shape-determined order instead,
    and costs ~20us against a march that spends hours.

    The mask is (n_groups, len(v)), so this trades index_add_'s O(N) working set for O(G*N): fine at
    the strata a batch can actually support (G <= 27 here, under 0.5 MB) and worth revisiting if a
    support ever reaches thousands. `condition_groups` caps G on its own -- it returns None once the
    rows per group fall below min_rows, so a continuous axis collapses to the global sum, not to
    G = N."""
    assert v.ndim == 1, f"group_sum takes a per-row vector; got shape {tuple(v.shape)}"
    idx = torch.arange(n_groups, device=v.device).unsqueeze(-1)
    return torch.where(inv == idx, v.unsqueeze(0), v.new_zeros(())).sum(dim=-1)


def group_median(v, inv, n_groups):
    """(n_groups,) per-stratum medians of the per-row `v`, on `group_sum`'s masked-and-ordered basis.

    Non-members are filled with +inf so they sort past every member; the lower middle is then taken
    at each stratum's own count, matching torch.median's convention on an even count. torch.sort
    puts NaN past even that fill, which would hide it behind a finite lower middle, so a stratum
    holding one propagates it the way an ungrouped torch.median would."""
    assert v.ndim == 1, f"group_median takes a per-row vector; got shape {tuple(v.shape)}"
    member = inv == torch.arange(n_groups, device=v.device).unsqueeze(-1)
    counts = member.sum(-1)
    assert (counts > 0).all(), "group_median needs every stratum populated"
    ordered = torch.where(member, v.unsqueeze(0), v.new_full((), math.inf)).sort(dim=-1).values
    mid = ordered.gather(-1, ((counts - 1) // 2).unsqueeze(-1)).squeeze(-1)
    return torch.where((member & v.isnan().unsqueeze(0)).any(-1), v.new_full((), math.nan), mid)


def stratum_columns(condition, min_rows):
    """The coarsest columns a batch can afford to stratify on at `min_rows` rows per stratum."""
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
