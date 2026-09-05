"""IS health meters and self-normalized ratio estimators (torch-only leaf module)."""

import math

import torch

_TINY = torch.finfo(torch.float64).tiny  # a denominator this small counts as null


def _abs_weights(weights):
    # on CPU: these reductions sync on float() anyway, and it keeps the meters usable with no
    # global default device
    w = torch.as_tensor(weights).reshape(-1).double().cpu().abs()
    return w[torch.isfinite(w)]


def ess(weights):
    """Effective sample size (sum|w|)^2 / sum w^2 of an estimand's per-sample terms."""
    w = _abs_weights(weights)
    peak = float(w.max()) if w.numel() else 0.0
    if not peak > 0.0:
        return float("nan")
    w = w / peak  # ess is scale-invariant; rescaling stops w*w underflowing on tiny frozen weights
    s = float(w.sum())
    return s * s / float((w * w).sum())


def max_share(weights):
    """Largest single-sample weight fraction max|w| / sum|w|."""
    w = _abs_weights(weights)
    s = float(w.sum())
    return float(w.max()) / s if (w.numel() and s > 0) else float("nan")


def _gpdfit(x):
    # Generalized-Pareto shape k for the positive exceedances x (ascending), Zhang & Stephens (2009)
    # empirical-Bayes profile estimator (the PSIS khat fit).
    n = int(x.numel())
    n_grid = 30 + int(math.isqrt(n))
    # x's device, not the default one, which a run may have set to cuda
    j = torch.arange(1, n_grid + 1, dtype=torch.double, device=x.device)
    # candidate rates, scaled by the lower-quartile exceedance
    b = (1.0 - torch.sqrt(n_grid / (j - 0.5))) / (3.0 * x[int(n / 4 + 0.5) - 1]) + 1.0 / x[-1]
    k_grid = torch.log1p(-b[:, None] * x[None, :]).mean(dim=1)
    profile_loglik = n * (torch.log(-(b / k_grid)) - k_grid - 1.0)
    posterior = 1.0 / torch.exp(profile_loglik - profile_loglik[:, None]).sum(dim=1)
    posterior = posterior / posterior.sum()
    b_post = float((b * posterior).sum())
    k_post = float(torch.log1p(-b_post * x).mean())
    prior_weight = 10.0
    return (n * k_post + prior_weight * 0.5) / (n + prior_weight)  # weak prior toward 0.5


def pareto_k(weights):
    """PSIS Pareto-k of an IS weight vector: k <~ 0.5 reliable, > 0.7 unreliable where ess can miss
    a fat tail. Fitted to |w|: khat is defined for positive weights, and on a sign-definite flux the
    signed upper tail is the block nearest zero. nan when the batch is too small to fit."""
    x, _ = torch.sort(_abs_weights(weights))
    n = x.numel()
    tail_n = int(min(0.2 * n, 3.0 * math.sqrt(n)))
    if tail_n < 5:
        return float("nan")
    exc = x[n - tail_n :] - x[n - tail_n - 1]
    exc = exc[exc > 0]
    if exc.numel() < 5:
        return float("nan")
    return _gpdfit(exc)


def ratio_flux(h, num_per, den_per):
    """Self-normalized ratio F = sum(h*num)/sum(h*den) and its linearized SE, as floats.

    The SE is the per-sample scatter e_i = h_i num_i - F h_i den_i: the realized scatter IS the
    error, so no propagated std is needed. Returns (0, 0) on a null denominator.
    """
    u = h * num_per
    v = h * den_per
    den = v.sum()
    F = u.sum() / den
    # one stacked fetch; the host decides the null-denominator branch afterwards
    d, f, se = torch.stack([den, F, (u - F * v).pow(2).sum().sqrt() / den.abs()]).tolist()
    if abs(d) < _TINY:
        return 0.0, 0.0
    return f, se
