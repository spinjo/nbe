import torch
from numpy.polynomial.hermite import hermgauss as _np_hermgauss
from numpy.polynomial.laguerre import laggauss as _np_laggauss
from numpy.polynomial.legendre import leggauss as _np_leggauss

_CACHE = {}

# Gauss-Laguerre node ceiling: past this the roots crowd within float precision and the numpy
# recurrence loses accuracy. Hermite is uncapped here -- the zeta=u^2 moments it targets need far
# fewer nodes than Laguerre ever does (spectral vs algebraic).
NUM_MAX = {torch.float64: 186, torch.float32: 30}


def get_nodes_weights(num: int, dtype=torch.float64, device=None, use_hermgauss: bool = False):
    """(nodes, weights) of shape (num,) for sum(weights * g(nodes)) ~ INT_0^inf e^{-zeta} g(zeta) dzeta.

    use_hermgauss=False: classical Gauss-Laguerre (num capped at NUM_MAX[dtype]), exact for
    e^{-zeta}*polynomial integrands. use_hermgauss=True: zeta=u^2 folded Gauss-Hermite, resolves a
    sqrt(zeta) phase-space factor spectrally rather than algebraically; uncapped but worse on smooth
    branch-free integrands. Scalar-bool only -- per-batch selection is handled by resolve_use_hermgauss.
    """
    key = (
        bool(use_hermgauss),
        int(num),
        dtype,
        torch.device(device) if device is not None else None,
    )
    if key not in _CACHE:
        if use_hermgauss:
            u, w = _np_hermgauss(
                2 * num
            )  # 2*num symmetric nodes -> num strictly-positive after folding
            pos = u > 0.0
            nodes, weights = u[pos] ** 2, 2.0 * w[pos] * u[pos]
        else:
            nodes, weights = _np_laggauss(min(num, NUM_MAX[dtype]))
        nodes = torch.as_tensor(nodes)
        weights = torch.as_tensor(weights)
        if dtype is not None:
            nodes, weights = nodes.to(dtype=dtype), weights.to(dtype=dtype)
        if device is not None:
            nodes, weights = nodes.to(device=device), weights.to(device=device)
        _CACHE[key] = (nodes, weights)
    return _CACHE[key]


def get_legendre_nodes_weights(num: int, dtype=torch.float64, device=None):
    """(nodes, weights) of shape (num,) for sum(weights * g(nodes)) ~ INT_0^1 g(x) dx.

    Plain Gauss-Legendre on the unit interval, for finite-range integrands with no e^{-x} weight
    (the QED log integrals of beans/qed.py). Cached tensors are shared -- callers must not mutate.
    """
    key = ("legendre", int(num), dtype, torch.device(device) if device is not None else None)
    if key not in _CACHE:
        x, w = _np_leggauss(num)
        nodes = torch.as_tensor(0.5 * (x + 1.0))
        weights = torch.as_tensor(0.5 * w)
        if dtype is not None:
            nodes, weights = nodes.to(dtype=dtype), weights.to(dtype=dtype)
        if device is not None:
            nodes, weights = nodes.to(device=device), weights.to(device=device)
        _CACHE[key] = (nodes, weights)
    return _CACHE[key]


QUADRATURES = ("laggauss", "hermgauss", "adaptive")


def resolve_use_hermgauss(quadrature, mass_T=None, mT_crit: float = 0.1):
    """Resolve a quadrature policy to None | bool | bool-Tensor, the `use_hermgauss` arg the moment
    routines consume. "laggauss" -> None; "hermgauss" -> True; None/bool pass through unchanged.
    "adaptive" -> mass_T.abs() > mT_crit, collapsed to a scalar bool when the mask is uniform and
    concrete, else kept as a bool tensor for per-element dispatch (moment routine computes both rules
    + where). Default mT_crit=0.1 is the quadrature-accuracy crossover, below the mass/T~1 physical one.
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
