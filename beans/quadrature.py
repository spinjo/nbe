import warnings
from functools import cache

import torch
from numpy.polynomial.hermite import hermgauss as _np_hermgauss
from numpy.polynomial.laguerre import laggauss as _np_laggauss
from numpy.polynomial.legendre import leggauss as _np_leggauss

_LAGUERRE_CACHE = {}  # (use_hermgauss, num, dtype, device) -> (nodes, weights)
_LEGENDRE_CACHE = {}  # (num, dtype, device) -> (nodes, weights)

# Node ceilings, per (use_hermgauss, dtype). The largest node grows with num while the smallest
# weight carries exp(-x) (Laguerre) / exp(-u^2) (folded Hermite). The fp64 entries are HARD: one node
# past them the weight underflows and numpy's recurrence returns all-NaN (laggauss(187) has
# x_max > 716, past -log(5e-324)). Both rules are BUILT in fp64 whatever the output dtype, so the
# Hermite entries agree. The Laguerre float32 entry is not a failure boundary but an accuracy one:
# past 30 the smallest weight leaves fp32's subnormal range and silently reads 0, so those nodes stop
# contributing -- a ~15x accuracy cap traded for a well-defined rule.
NUM_MAX = {
    (False, torch.float64): 186,
    (False, torch.float32): 30,
    (True, torch.float64): 185,
    (True, torch.float32): 185,
}


@cache  # once per distinct (num, cap, rule, dtype)
def _warn_capped(num: int, cap: int, use_hermgauss: bool, dtype):
    rule = "hermgauss" if use_hermgauss else "laggauss"
    warnings.warn(
        f"{rule} num={num} capped at {cap} for dtype={dtype}", RuntimeWarning, stacklevel=3
    )


def _capped_num(num: int, dtype, use_hermgauss: bool) -> int:
    """`num` clipped to the rule/dtype ceiling. dtype None (keep numpy's fp64) or any dtype without
    an entry falls back to the fp64 ceiling, which the construction itself is bound by."""
    rule = bool(use_hermgauss)
    cap = NUM_MAX.get((rule, dtype), NUM_MAX[(rule, torch.float64)])
    if int(num) > cap:
        _warn_capped(int(num), cap, rule, dtype)
        return cap
    return int(num)


def _resolve_device(device):
    """The device the tensors will actually live on: None -> the current default, cuda -> cuda:0."""
    return torch.empty(0, device=device).device


def get_nodes_weights(num: int, dtype=torch.float64, device=None, use_hermgauss: bool = False):
    """(nodes, weights) of shape (num,) for sum(weights * g(nodes)) ~ INT_0^inf e^{-zeta} g(zeta) dzeta.

    use_hermgauss=False: classical Gauss-Laguerre, exact for e^{-zeta}*polynomial integrands.
    use_hermgauss=True: zeta=u^2 folded Gauss-Hermite, resolves a sqrt(zeta) phase-space factor
    spectrally rather than algebraically, but is worse on smooth branch-free integrands. Both are
    capped at NUM_MAX[use_hermgauss, dtype] (warned once). Scalar-bool only -- per-batch selection is
    handled by resolve_use_hermgauss. Returns a fresh copy per call; the cache is never handed out.
    """
    num = _capped_num(num, dtype, use_hermgauss)
    key = (bool(use_hermgauss), num, dtype, _resolve_device(device))
    if key not in _LAGUERRE_CACHE:
        if use_hermgauss:
            u, w = _np_hermgauss(
                2 * num
            )  # 2*num symmetric nodes -> num strictly-positive after folding
            pos = u > 0.0
            nodes, weights = u[pos] ** 2, 2.0 * w[pos] * u[pos]
        else:
            nodes, weights = _np_laggauss(num)
        nodes = torch.as_tensor(nodes)
        weights = torch.as_tensor(weights)
        if dtype is not None:
            nodes, weights = nodes.to(dtype=dtype), weights.to(dtype=dtype)
        nodes, weights = nodes.to(device=key[-1]), weights.to(device=key[-1])
        _LAGUERRE_CACHE[key] = (nodes, weights)
    nodes, weights = _LAGUERRE_CACHE[key]
    return nodes.clone(), weights.clone()


def get_legendre_nodes_weights(num: int, dtype=torch.float64, device=None):
    """(nodes, weights) of shape (num,) for sum(weights * g(nodes)) ~ INT_0^1 g(x) dx.

    Plain Gauss-Legendre on the unit interval, for finite-range integrands with no e^{-x} weight.
    Returns a fresh copy per call; the cache is never handed out, so a caller registering these as a
    persistent buffer cannot let load_state_dict write into it.
    """
    key = (int(num), dtype, _resolve_device(device))
    if key not in _LEGENDRE_CACHE:
        x, w = _np_leggauss(num)
        nodes = torch.as_tensor(0.5 * (x + 1.0))
        weights = torch.as_tensor(0.5 * w)
        if dtype is not None:
            nodes, weights = nodes.to(dtype=dtype), weights.to(dtype=dtype)
        nodes, weights = nodes.to(device=key[-1]), weights.to(device=key[-1])
        _LEGENDRE_CACHE[key] = (nodes, weights)
    nodes, weights = _LEGENDRE_CACHE[key]
    return nodes.clone(), weights.clone()


QUADRATURES = ("laggauss", "hermgauss", "adaptive")


def resolve_use_hermgauss(quadrature, mass_T=None, mT_crit: float = 0.1):
    """Resolve a quadrature policy to None | bool | bool-Tensor, the `use_hermgauss` arg the moment
    routines consume. "laggauss" -> None; "hermgauss" -> True; None/bool pass through unchanged.
    "adaptive" -> mass_T.abs() > mT_crit, collapsed to a scalar bool when the mask is uniform and
    concrete, else kept as a bool tensor for per-element dispatch (moment routine computes both rules
    + where). mT_crit=0.1 is a shipped default well below the mass/T~1 physical scale; the accuracy
    crossover itself sits near 0.02-0.03 and drifts with num_quad, so this is a conservative choice,
    not a measured boundary.
    """
    if quadrature is None or isinstance(quadrature, bool):
        return quadrature
    if quadrature == "laggauss":
        return None
    if quadrature == "hermgauss":
        return True
    assert quadrature == "adaptive", f"quadrature={quadrature!r} not in {QUADRATURES}"
    assert mass_T is not None, "adaptive quadrature needs mass_T"
    mask = torch.as_tensor(mass_T).abs() > mT_crit
    try:  # collapse a uniform, concrete mask -> scalar (fixed-mass species); a vmap-traced mask raises
        if bool(mask.all()):
            return True
        if bool((~mask).all()):
            return False
    except RuntimeError:
        pass
    return mask.to(torch.bool)
