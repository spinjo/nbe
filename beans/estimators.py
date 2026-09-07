"""Effective sample size and the self-normalized ratio estimator (torch-only leaf module)."""

import torch

_TINY = torch.finfo(torch.float64).tiny


def ess(weights):
    """Effective sample size (sum|w|)^2 / sum w^2 of an estimand's per-sample terms."""
    w = torch.as_tensor(weights).reshape(-1).double().cpu().abs()
    w = w[torch.isfinite(w)]
    peak = float(w.max()) if w.numel() else 0.0
    if not peak > 0.0:
        return float("nan")
    w = w / peak
    s = float(w.sum())
    return s * s / float((w * w).sum())


def ratio_flux(h, num_per, den_per):
    """Ratio sum(h*num)/sum(h*den) and its linearized SE as floats; (0, 0) on a null denominator."""
    u = h * num_per
    v = h * den_per
    den = v.sum()
    F = u.sum() / den
    d, f, se = torch.stack([den, F, (u - F * v).pow(2).sum().sqrt() / den.abs()]).tolist()
    if abs(d) < _TINY:
        return 0.0, 0.0
    return f, se
