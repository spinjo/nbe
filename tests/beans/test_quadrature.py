import math

import pytest
import torch

from beans.quadrature import (
    _LAGUERRE_CACHE,
    NUM_MAX,
    _warn_capped,
    get_legendre_nodes_weights,
    get_nodes_weights,
    resolve_use_hermgauss,
)


@pytest.fixture(autouse=True)
def _fresh_cap_warnings():
    # both the warning memo and the node cache are process-global, so a test that counts entries in
    # either is otherwise order-dependent (and fails under -k / --lf / xdist)
    _warn_capped.cache_clear()
    saved = dict(_LAGUERRE_CACHE)
    yield
    _LAGUERRE_CACHE.clear()
    _LAGUERRE_CACHE.update(saved)


@pytest.mark.parametrize("num", [1, 5, 16, 100, 186])
def test_nodes_weights(num):
    """Nodes and weights have the correct shape and are strictly positive."""
    nodes, weights = get_nodes_weights(num)
    assert nodes.shape == (num,) and weights.shape == (num,)
    assert (nodes > 0).all()
    assert (weights > 0).all()


@pytest.mark.parametrize("num", [5, 16, 64])
def test_quadrature_exactness(num):
    """Gauss-Laguerre with n points integrates x^k * e^{-x} exactly for k <= 2n-1."""
    nodes, weights = get_nodes_weights(num)
    # sum_i w_i x_i^k = int_0^inf x^k e^{-x} dx = k!
    max_degree = min(2 * num - 1, 8)
    for k in range(max_degree + 1):
        integral = (weights * nodes**k).sum()
        torch.testing.assert_close(
            integral,
            torch.tensor(float(math.factorial(k)), dtype=integral.dtype),
            atol=1e-8,
            rtol=1e-8,
        )


def test_caching_returns_equal_but_independent_tensors():
    """Repeated calls hit the cache but each gets its own copy: EMParticle registers these as module
    buffers, and load_state_dict does buf.copy_(input) IN PLACE -- handing out the cached tensor lets
    one restore (ParameterTrajectory.restore_nearest, every march rollback) rewrite the rule for every
    later caller in the process."""
    nodes1, weights1 = get_nodes_weights(10)
    nodes2, weights2 = get_nodes_weights(10)
    assert nodes1 is not nodes2 and weights1 is not weights2
    torch.testing.assert_close(nodes1, nodes2)
    torch.testing.assert_close(weights1, weights2)

    nodes1.copy_(torch.zeros_like(nodes1))  # what load_state_dict does to a persistent buffer
    weights1.zero_()
    nodes3, weights3 = get_nodes_weights(10)
    torch.testing.assert_close(nodes3, nodes2)
    torch.testing.assert_close(weights3, weights2)


def test_legendre_caching_returns_equal_but_independent_tensors():
    nodes1, weights1 = get_legendre_nodes_weights(8)
    nodes2, weights2 = get_legendre_nodes_weights(8)
    assert nodes1 is not nodes2 and weights1 is not weights2
    nodes1.zero_()
    torch.testing.assert_close(get_legendre_nodes_weights(8)[0], nodes2)


def test_hermite_is_capped_and_never_nan():
    """The Hermite branch has its own ceiling: _np_hermgauss(2*num) overflows the weight recurrence
    past it and returns all-NaN (numpy only warns), which would then be cached."""
    with pytest.warns(RuntimeWarning, match="hermgauss num=256 capped"):
        nodes, weights = get_nodes_weights(256, use_hermgauss=True)
    cap = NUM_MAX[(True, torch.float64)]
    assert nodes.shape == (cap,) and weights.shape == (cap,)
    assert torch.isfinite(nodes).all() and (weights > 0).all()


def test_cap_is_keyed_not_just_applied():
    """Two over-cap requests must not create two cache entries holding the same capped rule."""
    with pytest.warns(RuntimeWarning):
        n200, w200 = get_nodes_weights(200)
        n500, w500 = get_nodes_weights(500)
    cap = NUM_MAX[(False, torch.float64)]
    assert n200.shape == (cap,) and n500.shape == (cap,)
    torch.testing.assert_close(n200, n500)
    torch.testing.assert_close(w200, w500)
    keys = [k for k in _LAGUERRE_CACHE if not k[0] and k[1] >= cap]
    assert len(keys) == 1  # keyed on the CAPPED count, so both requests share one entry


@pytest.mark.parametrize("dtype", [None, torch.float32, torch.float16])
def test_cap_lookup_is_total_over_dtypes(dtype):
    """dtype=None (keep numpy's fp64) and dtypes with no NUM_MAX entry fall back to the fp64 ceiling
    rather than raising KeyError."""
    with pytest.warns(RuntimeWarning):
        nodes, weights = get_nodes_weights(500, dtype=dtype)
    assert nodes.shape == (NUM_MAX[(False, torch.float64)] if dtype is not torch.float32 else 30,)
    assert nodes.dtype == (torch.float64 if dtype is None else dtype)
    assert weights.shape == nodes.shape


def test_default_device_is_resolved_in_the_cache_key():
    """device=None must key on the device the tensors actually land on, not on the literal None."""
    nodes, _ = get_nodes_weights(12, device=None)
    assert nodes.device == torch.empty(0).device
    assert (True, 12, torch.float64, nodes.device) not in _LAGUERRE_CACHE
    assert (False, 12, torch.float64, nodes.device) in _LAGUERRE_CACHE


@pytest.mark.parametrize("num", [4, 16, 64])
def test_hermite_same_convention_exact_on_sqrt_integrands(num):
    """The zeta=u^2 folded Hermite rule shares Laguerre's convention -- sum w g ~ INT_0^inf e^{-zeta} g
    dzeta -- with positive nodes/weights, and is EXACT for g = zeta^{k+1/2} = sqrt(zeta)*polynomial
    (INT e^{-zeta} zeta^{k+1/2} = Gamma(k+3/2)), the massive-phase-space integrand class it targets."""
    nodes, weights = get_nodes_weights(num, use_hermgauss=True)
    assert nodes.shape == (num,) and weights.shape == (num,)
    assert (nodes > 0).all() and (weights > 0).all()
    for k in range(min(2 * num - 1, 5)):
        integral = (weights * nodes ** (k + 0.5)).sum()  # g(zeta) = sqrt(zeta) * zeta^k
        expect = torch.tensor(math.gamma(k + 1.5), dtype=integral.dtype)
        torch.testing.assert_close(integral, expect, atol=1e-9, rtol=1e-9)


def test_hermite_beats_laguerre_on_sqrt_branch():
    """The neff EM source moment INT_0^inf e^{-zeta} sqrt(zeta) dzeta = sqrt(pi)/2 has a sqrt(zeta)
    endpoint branch: folded-Hermite is spectral, Laguerre only algebraic. n=32 Hermite must beat the
    fp64 Laguerre node ceiling by orders."""
    exact = math.sqrt(math.pi) / 2.0

    def err(use_hermgauss, n):
        nodes, weights = get_nodes_weights(n, use_hermgauss=use_hermgauss)
        return abs(float((weights * nodes.sqrt()).sum()) - exact) / exact

    assert err(True, 32) < 1e-9  # spectral
    assert err(False, 186) > 1e-5  # hard fp64 ceiling
    assert err(True, 32) < err(False, 186) / 1000


def test_resolve_use_hermgauss_static_policies():
    """The string policies map to the use_hermgauss the moment routines consume; None/bool pass through."""
    assert resolve_use_hermgauss("laggauss") is None
    assert resolve_use_hermgauss("hermgauss") is True
    assert resolve_use_hermgauss(None) is None
    assert resolve_use_hermgauss(True) is True
    assert resolve_use_hermgauss(False) is False
    with pytest.raises(AssertionError):
        resolve_use_hermgauss("bogus")


def test_resolve_use_hermgauss_adaptive_collapses_uniform_but_keeps_mixed():
    """'adaptive' collapses a UNIFORM concrete mask to a scalar bool (fixed-mass 1x path) and keeps a
    genuinely MIXED mask as a per-element bool tensor (batch-varying mass)."""
    # uniform -> scalar python bool (not a tensor)
    assert resolve_use_hermgauss("adaptive", mass_T=torch.tensor(0.5), mT_crit=1.0) is False
    assert resolve_use_hermgauss("adaptive", mass_T=torch.tensor([2.0, 5.0]), mT_crit=1.0) is True
    assert (
        resolve_use_hermgauss("adaptive", mass_T=0.0, mT_crit=1.0) is False
    )  # massless -> laguerre
    # mixed -> bool tensor mass_T.abs() > mT_crit (per-element)
    mask = resolve_use_hermgauss(
        "adaptive", mass_T=torch.tensor([0.05, 0.5, 2.0, 5.0]), mT_crit=1.0
    )
    assert torch.is_tensor(mask) and mask.dtype == torch.bool
    torch.testing.assert_close(mask, torch.tensor([False, False, True, True]))
    with pytest.raises(AssertionError):
        resolve_use_hermgauss("adaptive")  # needs mass_T


def test_resolve_use_hermgauss_adaptive_vmap_safe_keeps_tensor():
    """Under vmap the mask is traced -> bool() would raise; resolve keeps the tensor so the moment
    routine computes both rules + where (never a python-branch that breaks the trace)."""
    mT = torch.tensor([0.1, 5.0])

    def f(m):
        out = resolve_use_hermgauss("adaptive", mass_T=m, mT_crit=1.0)
        return out.to(m.dtype)  # a per-element tensor, differently-valued -> never collapsed

    got = torch.func.vmap(f)(mT)
    torch.testing.assert_close(got, torch.tensor([0.0, 1.0], dtype=mT.dtype))
