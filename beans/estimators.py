"""Monte-Carlo estimator diagnostics and self-normalized ratio estimators.

Leaf module (torch only): the importance-sampling health meters the stepper and the telemetry both
read, plus the ratio-flux estimators the stepper and the neff bath share.
"""

import math

import torch

_TINY = torch.finfo(torch.float64).tiny  # denominator floor for every ratio below


def _as_weights(weights):
    # on CPU: these are small diagnostic reductions with float() syncs anyway, and it keeps the
    # helpers usable without a global default device
    w = torch.as_tensor(weights).reshape(-1).double().cpu()
    return w[torch.isfinite(w)]


def ess(weights):
    """Effective sample size (sum|w|)^2 / sum w^2 of an estimand's per-sample terms (the stepper
    passes the collision-flux weights s/q)."""
    w = _as_weights(weights).abs()
    if not w.numel():
        return float("nan")
    peak = float(w.max())
    if not peak > 0.0:
        return float("nan")
    w = w / peak  # ess is scale-invariant; rescaling stops w*w underflowing on tiny frozen weights
    s = float(w.sum())
    return s * s / float((w * w).sum())


def max_share(weights):
    """Largest single-sample weight fraction max|w| / sum|w| of an importance-sampling weight vector
    ("one draw carries X% of the estimate"). Companion to ess/pareto_k from the same weights."""
    w = _as_weights(weights).abs()
    s = float(w.sum())
    return float(w.max()) / s if (w.numel() and s > 0) else float("nan")


def _gpdfit(x):
    # Generalized-Pareto shape k for the positive exceedances x (ascending), Zhang & Stephens (2009)
    # empirical-Bayes profile estimator (the PSIS `khat` fit; ~arviz._gpdfit). k>0.7 => the IS
    # estimator's variance is unreliable.
    n = int(x.numel())
    m = 30 + int(math.isqrt(n))
    # on x's device, not the default one: _as_weights hands us a CPU tensor while a run has
    # set_default_device(cuda), so an implicit device here mixes the two
    j = torch.arange(1, m + 1, dtype=torch.double, device=x.device)
    b = 1.0 - torch.sqrt(m / (j - 0.5))
    b = b / (3.0 * x[int(n / 4 + 0.5) - 1])  # scale by the lower-quartile exceedance
    b = b + 1.0 / x[-1]
    k = torch.log1p(-b[:, None] * x[None, :]).mean(dim=1)  # k(b) per grid point
    length = n * (torch.log(-(b / k)) - k - 1.0)  # profile log-likelihood (up to a constant)
    weights = 1.0 / torch.exp(length - length[:, None]).sum(dim=1)
    weights = weights / weights.sum()
    b_post = float((b * weights).sum())
    k_post = float(torch.log1p(-b_post * x).mean())
    prior_k = 10.0
    return (n * k_post + prior_k * 0.5) / (n + prior_k)  # weak prior toward 0.5


def pareto_k(weights, tail_frac=0.2):
    """PSIS Pareto-k (khat) of an importance-sampling weight vector: fit a generalized Pareto to the
    upper tail. k <~ 0.5 reliable, 0.5-0.7 marginal, > 0.7 the IS estimator is unreliable (a fat
    tail one ess can miss). Fitted to |w|, like `ess`: PSIS khat is defined for positive weights, and
    on a sign-definite flux the signed upper tail is the block nearest zero. Returns nan when the
    batch is too small to fit."""
    w = _as_weights(weights).abs()
    n = w.numel()
    if n < 20:
        return float("nan")
    x, _ = torch.sort(w)
    m = int(min(tail_frac * n, 3.0 * math.sqrt(n)))
    if m < 5:
        return float("nan")
    threshold = x[n - m - 1]
    exc = x[n - m :] - threshold
    exc = exc[exc > 0]
    if exc.numel() < 5:
        return float("nan")
    return _gpdfit(exc)


def ratio_flux(h, num_per, den_per):
    """Self-normalized ratio F = sum(h*num)/sum(h*den) and its linearized SE.

    The SE comes from the per-sample scatter e_i = h_i num_i - F h_i den_i: the realized scatter IS
    the error, so no propagated std is needed. Returns (F, se) as floats; (0, 0) on a null denominator.
    """
    u = h * num_per
    v = h * den_per
    den = v.sum()
    # one stacked fetch; the null-denominator branch is decided on the host afterwards, and the
    # clamp only guards the value that branch discards
    F = u.sum() / den.abs().clamp(min=_TINY).copysign(den)
    d, f, se = torch.stack(
        [den, F, (u - F * v).pow(2).sum().sqrt() / den.abs().clamp(min=_TINY)]
    ).tolist()
    if abs(d) < _TINY:
        return 0.0, 0.0
    return f, se


def jackknife_ratio(num_per, den_per):
    """(a_full, bias, se) of the self-normalized ratio a = sum(num)/sum(den).

    a is computed on the full batch and on each half; the half-vs-full gap is the delta-method
    estimate of the O(1/B) ratio bias, and |a_h1 - a_h2|/2 its SE.
    """
    full = num_per.sum() / den_per.sum().clamp(min=_TINY)
    h = num_per.numel() // 2  # a shape read, not a value read
    if h < 1:
        return float(full), 0.0, 0.0
    a_full, a1, a2 = torch.stack(  # one stacked fetch for all three ratios
        [
            full,
            num_per[:h].sum() / den_per[:h].sum().clamp(min=_TINY),
            num_per[h : 2 * h].sum() / den_per[h : 2 * h].sum().clamp(min=_TINY),
        ]
    ).tolist()
    return a_full, 0.5 * (a1 + a2) - a_full, 0.5 * abs(a1 - a2)
