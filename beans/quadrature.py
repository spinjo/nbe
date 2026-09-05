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
    # None -> the current default device, cuda -> cuda:0
    return torch.empty(0, device=device).device


def _cached(cache, key, build, dtype, device):
    if key not in cache:
        nodes, weights = (torch.as_tensor(a) for a in build())
        if dtype is not None:
            nodes, weights = nodes.to(dtype), weights.to(dtype)
        cache[key] = (nodes.to(device), weights.to(device))
    nodes, weights = cache[key]
    return nodes.clone(), weights.clone()  # callers register these as mutable buffers


def get_nodes_weights(num: int, dtype=torch.float64, device=None, use_hermgauss: bool = False):
    """(nodes, weights) of shape (num,) for sum(w * g) ~ INT_0^inf e^{-zeta} g(zeta) dzeta."""
    rule = bool(use_hermgauss)
    # an unlisted dtype (incl. None) falls back to the fp64 ceiling
    num = min(int(num), NUM_MAX.get((rule, dtype), NUM_MAX[(rule, torch.float64)]))

    def build():
        if not rule:
            return _np_laggauss(num)
        # zeta=u^2 fold: resolves a sqrt(zeta) phase-space factor spectrally
        u, w = _np_hermgauss(2 * num)  # symmetric -> num strictly-positive nodes after folding
        pos = u > 0.0
        return u[pos] ** 2, 2.0 * w[pos] * u[pos]

    device = _resolve_device(device)
    return _cached(_LAGUERRE_CACHE, (rule, num, dtype, device), build, dtype, device)


def get_legendre_nodes_weights(num: int, dtype=torch.float64, device=None):
    """(nodes, weights) of shape (num,) for sum(w * g) ~ INT_0^1 g(x) dx, rescaled to any panel."""

    def build():
        x, w = _np_leggauss(int(num))
        return 0.5 * (x + 1.0), 0.5 * w

    device = _resolve_device(device)
    return _cached(_LEGENDRE_CACHE, (int(num), dtype, device), build, dtype, device)


QUADRATURES = ("laggauss", "hermgauss", "adaptive")


def resolve_use_hermgauss(quadrature, mass_T=None, mT_crit: float = 0.1):
    """A QUADRATURES policy -> use_hermgauss: bool, or a per-element bool mask under "adaptive"."""
    if quadrature == "laggauss":
        return False
    if quadrature == "hermgauss":
        return True
    assert quadrature == "adaptive", f"quadrature={quadrature!r} not in {QUADRATURES}"
    assert mass_T is not None, "adaptive quadrature needs mass_T"
    # mT_crit=0.1 sits well above the measured accuracy crossover
    mask = torch.as_tensor(mass_T).abs() > mT_crit
    try:  # collapse a uniform, concrete mask -> scalar; a vmap-traced mask raises instead
        if bool(mask.all()):
            return True
        if bool((~mask).all()):
            return False
    except RuntimeError:
        pass
    return mask  # mixed -> per-element dispatch, moment routine does both + where
