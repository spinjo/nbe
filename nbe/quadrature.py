# Rules for [0, inf) with weight e^{-zeta}: Gauss-Laguerre, or Gauss-Hermite folded at zeta = u^2.
from functools import cache

import torch
from numpy.polynomial.hermite import hermgauss as _np_hermgauss
from numpy.polynomial.laguerre import laggauss as _np_laggauss

# Node ceilings per rule (use_hermgauss), applied silently; past them numpy's weights go NaN.
NUM_MAX = {False: 186, True: 185}


def _resolve_device(device):
    # None -> the current default device, cuda -> cuda:0
    return torch.empty(0, device=device).device


@cache
def _nodes_weights(use_hermgauss, num, device):
    if use_hermgauss:
        # zeta=u^2 fold: resolves a sqrt(zeta) phase-space factor spectrally
        u, w = _np_hermgauss(2 * num)  # symmetric -> num strictly-positive nodes after folding
        pos = u > 0.0
        arrays = (u[pos] ** 2, 2.0 * w[pos] * u[pos])
    else:
        arrays = _np_laggauss(num)
    return tuple(torch.as_tensor(a, dtype=torch.float64, device=device) for a in arrays)


def get_nodes_weights(num: int, device=None, use_hermgauss: bool = False):
    """(nodes, weights) of shape (num,), float64, for sum(w * g) ~ INT_0^inf e^{-zeta} g dzeta."""
    rule = bool(use_hermgauss)
    num = min(int(num), NUM_MAX[rule])
    nodes, weights = _nodes_weights(rule, num, _resolve_device(device))
    return nodes.clone(), weights.clone()  # the cached rule stays untouched


MT_CRIT = 0.1  # adaptive switches to hermgauss above this m/T, well above the accuracy crossover


def resolve_use_hermgauss(quadrature, mass_T):
    """A quadrature policy -> use_hermgauss: bool, or a per-element bool mask under "adaptive"."""
    if quadrature == "laggauss":
        return False
    if quadrature == "hermgauss":
        return True
    assert quadrature == "adaptive", f"quadrature={quadrature!r} not laggauss/hermgauss/adaptive"
    mask = torch.as_tensor(mass_T).abs() > MT_CRIT
    try:  # collapse a uniform, concrete mask -> scalar; a vmap-traced mask raises instead
        if bool(mask.all()):
            return True
        if bool((~mask).all()):
            return False
    except RuntimeError:
        pass
    return mask  # mixed -> per-element dispatch, moment routine does both + where
