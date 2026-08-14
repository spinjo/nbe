# Rules by range: laggauss/hermgauss for [0, inf) with weight e^{-zeta}, leggauss for finite ranges.
import torch
from numpy.polynomial.hermite import hermgauss as _np_hermgauss
from numpy.polynomial.laguerre import laggauss as _np_laggauss
from numpy.polynomial.legendre import leggauss as _np_leggauss

_LAGUERRE_CACHE = {}  # (use_hermgauss, num, dtype, device) -> (nodes, weights)
_LEGENDRE_CACHE = {}  # (num, dtype, device) -> (nodes, weights)

# Node ceilings per (use_hermgauss, dtype), applied silently; past them numpy's weights go NaN.
NUM_MAX = {
    (False, torch.float64): 186,
    (False, torch.float32): 30,  # accuracy, not NaN: smaller weights are fp32 subnormal
    (True, torch.float64): 185,
    (True, torch.float32): 185,
}


def _resolve_device(device):
    """The device the tensors land on: None -> the current default, cuda -> cuda:0."""
    return torch.empty(0, device=device).device


def get_nodes_weights(num: int, dtype=torch.float64, device=None, use_hermgauss: bool = False):
    """(nodes, weights) of shape (num,) for sum(w * g) ~ INT_0^inf e^{-zeta} g(zeta) dzeta."""
    rule = bool(use_hermgauss)  # an unlisted dtype (incl. None) falls back to the fp64 ceiling
    num = min(int(num), NUM_MAX.get((rule, dtype), NUM_MAX[(rule, torch.float64)]))
    key = (rule, num, dtype, _resolve_device(device))
    if key not in _LAGUERRE_CACHE:
        if use_hermgauss:  # zeta=u^2 fold: resolves a sqrt(zeta) phase-space factor spectrally
            u, w = _np_hermgauss(2 * num)  # symmetric -> num strictly-positive nodes after folding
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
    return nodes.clone(), weights.clone()  # fresh copy: callers register these as mutable buffers


def get_legendre_nodes_weights(num: int, dtype=torch.float64, device=None):
    """(nodes, weights) of shape (num,) for sum(w * g) ~ INT_0^1 g(x) dx, rescaled to any panel."""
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
    return nodes.clone(), weights.clone()  # fresh copy: callers register these as mutable buffers


QUADRATURES = ("laggauss", "hermgauss", "adaptive")


def resolve_use_hermgauss(quadrature, mass_T=None, mT_crit: float = 0.1):
    """A QUADRATURES policy -> use_hermgauss: bool, or a per-element bool mask under "adaptive"."""
    if quadrature == "laggauss":
        return False
    if quadrature == "hermgauss":
        return True
    assert quadrature == "adaptive", f"quadrature={quadrature!r} not in {QUADRATURES}"
    assert mass_T is not None, "adaptive quadrature needs mass_T"
    # mT_crit=0.1 is conservative: the measured accuracy crossover sits near 0.02-0.03
    mask = torch.as_tensor(mass_T).abs() > mT_crit
    try:  # collapse a uniform, concrete mask -> scalar; a vmap-traced mask raises instead
        if bool(mask.all()):
            return True
        if bool((~mask).all()):
            return False
    except RuntimeError:
        pass
    return mask.to(torch.bool)  # mixed -> per-element dispatch, moment routine does both + where
