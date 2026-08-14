"""Priors over a model parameter, embedded in the particle head's rho control-point input."""

from __future__ import annotations

import torch


class LogUniformRho:
    """Log-uniform prior on a multiplicative factor s = 10**(width*rho), rho ~ U(-1, 1).

    `width` is a half-width in decades OF THE FACTOR ITSELF, whatever it multiplies: a coupling
    strength (for a flat |M|^2 = g^2 that is g^2, not g) in experiments/best, a particle MASS in
    experiments/neff's scenario iia. width=0 -> num_rho=0, s == 1 and no RNG consumed, so the
    unconditional path is unchanged.

    `support` > 0 makes the prior DISCRETE on the interior grid of that many control points:
    sample() deals rows to the points in balanced counts, so every point is a stratum with ~n/S
    rows. Per-point ratio estimators (the nu->EM flux) are then unbiased with zero basis-truncation
    error, and every per-control-point meter reads at an actually-sampled point."""

    def __init__(self, width: float = 0.0, support: int = 0):
        self.width = float(width)
        self.support = int(support or 0)
        assert self.width >= 0.0, "log-prior width must be >= 0"
        assert self.support >= 0, "support is a point count, so >= 0"

    @property
    def enabled(self) -> bool:
        return self.width > 0.0

    @property
    def num_rho(self) -> int:
        return 1 if self.enabled else 0

    def sample(self, n, *, device=None, dtype=None):
        """(n, num_rho) rho: iid U(-1, 1), or a balanced shuffled deal onto the support grid.
        Disabled -> a (n, 0) tensor and NO RNG draw."""
        if not self.enabled:
            return torch.zeros(n, 0, device=device, dtype=dtype)
        if self.support:
            g = self.grid(self.support, interior=True, device=device, dtype=dtype)
            idx = (torch.arange(n, device=device) % self.support)[torch.randperm(n, device=device)]
            return g[idx]
        return 2.0 * torch.rand(n, 1, device=device, dtype=dtype) - 1.0

    def scale(self, rho):
        """Rate factor s at each row; a plain 1.0 when disabled (scalar fast path)."""
        if not self.enabled:
            return 1.0
        return 10.0 ** (self.width * rho[..., 0])

    def rho_of_scale(self, s):
        """Inverse of `scale`, for evaluating at a chosen rate factor. Disabled -> (n, 0)."""
        s = torch.as_tensor(s).reshape(-1)
        if not self.enabled:
            return torch.zeros(s.shape[0], 0, device=s.device, dtype=s.dtype)
        assert bool((s > 0).all()), "rate factor must be > 0 to invert s = 10**(width*rho)"
        return (s.log10() / self.width).unsqueeze(-1)  # width > 0 whenever enabled

    def grid(self, n, *, interior=False, device=None, dtype=None):
        """(n, num_rho) rho grid across the prior; disabled -> a single (1, 0) row.

        `interior=True` spaces the points strictly inside (-1, 1): a uniform draw supports the
        endpoints half as well as an interior point, so the fit is worst there. Odd n keeps rho=0."""
        if not self.enabled:
            return torch.zeros(1, 0, device=device, dtype=dtype)
        n = max(int(n), 1)
        if n == 1:
            return torch.zeros(1, 1, device=device, dtype=dtype)
        lo, hi = (-1.0, 1.0) if not interior else (-1.0 + 2.0 / (n + 1), 1.0 - 2.0 / (n + 1))
        return torch.linspace(lo, hi, n, device=device, dtype=dtype).unsqueeze(-1)


class UniformRho:
    """Uniform prior on a LINEAR coordinate v = mid + half*rho, rho ~ U(-1, 1), v in [lo, hi].

    The sibling of [LogUniformRho] for an axis whose physical range is narrow enough that a log
    scale buys nothing (e.g. the A' mass ratio r in experiments/neff scenario iia). Always one rho
    channel; a degenerate axis is expressed by not constructing one."""

    def __init__(self, lo: float, hi: float, support: int = 0):
        self.lo, self.hi = float(lo), float(hi)
        self.support = int(support or 0)
        assert self.hi > self.lo, "uniform prior needs hi > lo"
        assert self.support >= 0, "support is a point count, so >= 0"

    @property
    def enabled(self) -> bool:
        return True

    @property
    def num_rho(self) -> int:
        return 1

    def sample(self, n, *, device=None, dtype=None):
        """iid U(-1, 1), or -- with support > 0 -- a balanced shuffled deal onto the eval grid, so
        rows coincide EXACTLY and can be pooled (the nu->EM flux needs several rows per point)."""
        if self.support:
            g = self.grid(self.support, device=device, dtype=dtype)
            idx = (torch.arange(n, device=device) % self.support)[torch.randperm(n, device=device)]
            return g[idx]
        return 2.0 * torch.rand(n, 1, device=device, dtype=dtype) - 1.0

    def value(self, rho):
        """Physical coordinate v at each row."""
        return 0.5 * (self.hi + self.lo) + 0.5 * (self.hi - self.lo) * rho[..., 0]

    def grid(self, n, *, interior=False, device=None, dtype=None):
        """(n, 1) rho grid; interior=False includes the endpoints (unlike the mass axis, the eval
        anchors of a linear axis typically sit AT the bounds)."""
        n = max(int(n), 1)
        if n == 1:
            return torch.zeros(1, 1, device=device, dtype=dtype)
        lo, hi = (-1.0, 1.0) if not interior else (-1.0 + 2.0 / (n + 1), 1.0 - 2.0 / (n + 1))
        return torch.linspace(lo, hi, n, device=device, dtype=dtype).unsqueeze(-1)


class ProductRho:
    """Independent product of single-channel priors; axis i owns rho column i.

    sample() draws every axis independently (a discrete axis keeps its balanced deal, a continuous
    one stays iid), grid() is the meshgrid product with axis 0 varying SLOWEST, and scale() is
    axis 0's -- the multiplicative-factor semantics stay with the first axis."""

    def __init__(self, axes):
        self.axes = list(axes)
        assert all(a.num_rho == 1 for a in self.axes), "product axes must each carry one channel"

    @property
    def enabled(self) -> bool:
        return any(a.enabled for a in self.axes)

    @property
    def num_rho(self) -> int:
        return len(self.axes)

    def sample(self, n, *, device=None, dtype=None):
        return torch.cat([a.sample(n, device=device, dtype=dtype) for a in self.axes], dim=-1)

    def scale(self, rho):
        return self.axes[0].scale(rho)

    def value(self, rho, axis):
        """Axis `axis`'s physical value at each row -- delegates on the axis's OWN column (every
        axis reads column 0 of what it is given, so passing full rho would silently read axis 0)."""
        return self.axes[axis].value(rho[..., axis : axis + 1])

    def grid(self, counts, *, interior=False, device=None, dtype=None):
        """(prod(counts), num_rho) product grid. `counts` and `interior` are per-axis (a scalar
        broadcasts); axis 0 varies slowest, so the rows come in axis-0 blocks."""
        counts = [counts] * len(self.axes) if isinstance(counts, int) else list(counts)
        interior = [interior] * len(self.axes) if isinstance(interior, bool) else list(interior)
        gs = [
            a.grid(c, interior=i, device=device, dtype=dtype)[:, 0]
            for a, c, i in zip(self.axes, counts, interior, strict=True)
        ]
        mesh = torch.meshgrid(*gs, indexing="ij")
        return torch.stack([m.reshape(-1) for m in mesh], dim=-1)


def _legendre_cols(x, order: int):
    # normalized P~_k(x) = sqrt(2k+1)*P_k(x) column list, k = 0..order-1
    cols = [torch.ones_like(x)]
    if order > 1:
        cols.append(x.clone())
    for k in range(1, order - 1):  # (k+1) P_{k+1} = (2k+1) x P_k - k P_{k-1}
        cols.append(((2 * k + 1) * x * cols[k] - k * cols[k - 1]) / (k + 1))
    return [c * float(2 * k + 1) ** 0.5 for k, c in enumerate(cols)]


def legendre_features(rho, order):
    """(Ns, K) normalized Legendre features, K = order (one channel) or prod(orders) (a per-axis
    sequence -> the tensor-product basis, axis 0's index varying slowest; column 0 == 1 exactly).

    Orthonormal under rho ~ U(-1, 1) per axis, so rows built from different k carry comparable
    scale and the moment Gram stays conditioned. An int order REQUIRES a single rho channel --
    silently projecting only column 0 of a wider rho was a measured bias trap. Precondition
    |rho| <= 1, which every producer (LogUniformRho/UniformRho sample/grid) satisfies -- outside it
    the recurrence grows fast (P~_7(1.5) ~ 40) and the orthonormality is gone. Not asserted: this
    runs inside vmap, where a value check breaks the trace."""
    orders = [order] if isinstance(order, int) else [int(k) for k in order]
    assert all(k >= 1 for k in orders), "legendre orders must be >= 1"
    if orders == [1]:
        return torch.ones(rho.shape[0], 1, device=rho.device, dtype=rho.dtype)
    assert rho.shape[1] == len(orders), (
        f"legendre order {order} expects {len(orders)} rho channel(s), got {rho.shape[1]}: pass "
        "one order per channel"
    )
    out = torch.stack(_legendre_cols(rho[:, 0], orders[0]), dim=1)
    for i, k in enumerate(orders[1:], start=1):
        cols = torch.stack(_legendre_cols(rho[:, i], k), dim=1)
        out = (out.unsqueeze(-1) * cols.unsqueeze(1)).reshape(rho.shape[0], -1)
    return out
