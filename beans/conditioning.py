"""Priors over a model parameter, embedded in the particle head's rho control-point input."""

from __future__ import annotations

import torch


class LogUniformRho:
    """Log-uniform prior on a multiplicative rate factor s = 10**(width*rho), rho ~ U(-1, 1).

    `width` is a half-width in decades OF THE RATE FACTOR (for a flat |M|^2 = g^2 that is g^2, not
    g). width=0 -> num_rho=0, s == 1 and no RNG consumed, so the unconditional path is unchanged."""

    def __init__(self, width: float = 0.0):
        self.width = float(width)
        assert self.width >= 0.0, "log-prior width must be >= 0"

    @property
    def enabled(self) -> bool:
        return self.width > 0.0

    @property
    def num_rho(self) -> int:
        return 1 if self.enabled else 0

    def sample(self, n, *, device=None, dtype=None):
        """(n, num_rho) iid rho. Disabled -> a (n, 0) tensor and NO RNG draw."""
        if not self.enabled:
            return torch.zeros(n, 0, device=device, dtype=dtype)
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
        return (s.log10() / self.width).unsqueeze(-1)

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


def legendre_features(rho, order: int):
    """(Ns, order) normalized Legendre features P~_k(rho) = sqrt(2k+1)*P_k(rho), k = 0..order-1.

    Orthonormal under rho ~ U(-1, 1), so rows built from different k carry comparable scale and the
    moment Gram stays conditioned. P~_0 == 1 exactly."""
    assert order >= 1, "legendre order must be >= 1"
    assert order == 1 or rho.shape[1] >= 1, "order>1 needs a rho channel (num_rho>0)"
    x = rho[:, 0] if rho.shape[1] else rho.new_zeros(rho.shape[0])
    cols = [torch.ones_like(x)]
    if order > 1:
        cols.append(x.clone())
    for k in range(1, order - 1):  # (k+1) P_{k+1} = (2k+1) x P_k - k P_{k-1}
        cols.append(((2 * k + 1) * x * cols[k] - k * cols[k - 1]) / (k + 1))
    norms = [float(2 * k + 1) ** 0.5 for k in range(order)]
    return torch.stack([c * s for c, s in zip(cols, norms, strict=True)], dim=1)
