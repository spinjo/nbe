# Rules by range: laggauss/hermgauss for [0, inf) with weight e^{-zeta}, leggauss for finite ranges.
from functools import cache

import torch
from numpy.polynomial.hermite import hermgauss as _np_hermgauss
from numpy.polynomial.laguerre import laggauss as _np_laggauss
from numpy.polynomial.legendre import leggauss as _np_leggauss

# Node ceilings per (use_hermgauss, dtype), applied silently; past them numpy's weights go NaN.
NUM_MAX = {
    (False, torch.float64): 186,
    (False, torch.float32): 30,  # accuracy, not NaN: smaller weights are fp32 subnormal
    (True, torch.float64): 185,
    (True, torch.float32): 185,
}


def _resolve_device(device):
    # None -> the current default device, cuda -> cuda:0
    return torch.empty(0, device=device).device


@cache
def _nodes_weights(rule, num, dtype, device):
    if rule == "laguerre":
        arrays = _np_laggauss(num)
    elif rule == "hermite":
        # zeta=u^2 fold: resolves a sqrt(zeta) phase-space factor spectrally
        u, w = _np_hermgauss(2 * num)  # symmetric -> num strictly-positive nodes after folding
        pos = u > 0.0
        arrays = (u[pos] ** 2, 2.0 * w[pos] * u[pos])
    else:
        x, w = _np_leggauss(num)
        arrays = (0.5 * (x + 1.0), 0.5 * w)
    return tuple(torch.as_tensor(a).to(dtype=dtype, device=device) for a in arrays)


def get_nodes_weights(num: int, dtype=torch.float64, device=None, use_hermgauss: bool = False):
    """(nodes, weights) of shape (num,) for sum(w * g) ~ INT_0^inf e^{-zeta} g(zeta) dzeta."""
    rule = bool(use_hermgauss)
    # an unlisted dtype (incl. None) falls back to the fp64 ceiling
    num = min(int(num), NUM_MAX.get((rule, dtype), NUM_MAX[(rule, torch.float64)]))
    nodes, weights = _nodes_weights(
        "hermite" if rule else "laguerre", num, dtype, _resolve_device(device)
    )
    return nodes.clone(), weights.clone()  # callers register these as mutable buffers


def get_legendre_nodes_weights(num: int, dtype=torch.float64, device=None):
    """(nodes, weights) of shape (num,) for sum(w * g) ~ INT_0^1 g(x) dx, rescaled to any panel."""
    nodes, weights = _nodes_weights("legendre", int(num), dtype, _resolve_device(device))
    return nodes.clone(), weights.clone()


QUADRATURES = ("laggauss", "hermgauss", "adaptive")
MT_CRIT = 0.1  # adaptive switches to hermgauss above this m/T, well above the accuracy crossover


def resolve_use_hermgauss(quadrature, mass_T=None):
    """A QUADRATURES policy -> use_hermgauss: bool, or a per-element bool mask under "adaptive"."""
    if quadrature == "laggauss":
        return False
    if quadrature == "hermgauss":
        return True
    assert quadrature == "adaptive", f"quadrature={quadrature!r} not in {QUADRATURES}"
    assert mass_T is not None, "adaptive quadrature needs mass_T"
    mask = torch.as_tensor(mass_T).abs() > MT_CRIT
    try:  # collapse a uniform, concrete mask -> scalar; a vmap-traced mask raises instead
        if bool(mask.all()):
            return True
        if bool((~mask).all()):
            return False
    except RuntimeError:
        pass
    return mask  # mixed -> per-element dispatch, moment routine does both + where
