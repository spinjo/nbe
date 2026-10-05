"""Gauss-Laguerre, folded Gauss-Hermite and Legendre rules, their cache, and rule selection."""

import math

import pytest
import torch

from beans.quadrature import (
    NUM_MAX,
    _nodes_weights,
    get_legendre_nodes_weights,
    get_nodes_weights,
    resolve_use_hermgauss,
)


@pytest.fixture(autouse=True)
def _fresh_node_cache():
    # the node cache is process-global; the entry-count test is otherwise order-dependent
    _nodes_weights.cache_clear()


@pytest.mark.parametrize("num", [1, 16, 186])
def test_quadrature_exactness(num):
    """Gauss-Laguerre with n points integrates x^k * e^{-x} exactly for k <= 2n-1."""
    nodes, weights = get_nodes_weights(num)
    assert nodes.shape == (num,) and weights.shape == (num,)
    assert (nodes > 0).all() and (weights > 0).all()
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


@pytest.mark.parametrize("get", [get_nodes_weights, get_legendre_nodes_weights])
def test_caching_returns_equal_but_independent_tensors(get):
    """Each call gets its own copy, so an in-place buffer restore cannot rewrite the cached rule."""
    nodes1, weights1 = get(10)
    nodes2, weights2 = get(10)
    assert nodes1 is not nodes2 and weights1 is not weights2
    torch.testing.assert_close(nodes1, nodes2)
    nodes1.zero_()  # what load_state_dict does to a persistent buffer
    weights1.zero_()
    nodes3, weights3 = get(10)
    torch.testing.assert_close(nodes3, nodes2)
    torch.testing.assert_close(weights3, weights2)


def test_hermite_is_capped_and_never_nan():
    """An over-cap Hermite request returns the capped rule, finite, not numpy's NaN weights."""
    nodes, weights = get_nodes_weights(256, use_hermgauss=True)
    cap = NUM_MAX[(True, torch.float64)]
    assert nodes.shape == (cap,) and weights.shape == (cap,)
    assert torch.isfinite(nodes).all() and (weights > 0).all()


def test_cap_is_keyed_not_just_applied():
    """Over-cap requests share one cache entry keyed on the capped count."""
    n200, w200 = get_nodes_weights(200)
    n500, w500 = get_nodes_weights(500)
    cap = NUM_MAX[(False, torch.float64)]
    assert n200.shape == (cap,) and n500.shape == (cap,)
    torch.testing.assert_close(n200, n500)
    torch.testing.assert_close(w200, w500)
    assert _nodes_weights.cache_info().currsize == 1


@pytest.mark.parametrize("num", [4, 16, 64])
def test_hermite_same_convention_exact_on_sqrt_integrands(num):
    """The folded Hermite rule shares Laguerre's convention, exact on sqrt(zeta)*polynomial."""
    nodes, weights = get_nodes_weights(num, use_hermgauss=True)
    assert nodes.shape == (num,) and weights.shape == (num,)
    assert (nodes > 0).all() and (weights > 0).all()
    for k in range(min(2 * num - 1, 5)):
        integral = (weights * nodes ** (k + 0.5)).sum()  # g(zeta) = sqrt(zeta) * zeta^k
        expect = torch.tensor(math.gamma(k + 1.5), dtype=integral.dtype)
        torch.testing.assert_close(integral, expect, atol=1e-9, rtol=1e-9)


def test_hermite_beats_laguerre_on_sqrt_branch():
    """On a sqrt(zeta) branch 32 folded Hermite nodes beat the full fp64 Laguerre ceiling."""
    exact = math.sqrt(math.pi) / 2.0

    def err(use_hermgauss, n):
        nodes, weights = get_nodes_weights(n, use_hermgauss=use_hermgauss)
        return abs(float((weights * nodes.sqrt()).sum()) - exact) / exact

    assert err(True, 32) < 1e-9
    assert err(True, 32) < err(False, 186) / 1000


def test_resolve_use_hermgauss_adaptive_collapses_uniform_but_keeps_mixed():
    """adaptive collapses a uniform mask to a python bool and keeps a mixed one as a bool tensor."""
    assert resolve_use_hermgauss("adaptive", mass_T=torch.tensor(0.05)) is False
    assert resolve_use_hermgauss("adaptive", mass_T=torch.tensor([2.0, 5.0])) is True
    assert resolve_use_hermgauss("adaptive", mass_T=0.0) is False  # massless -> laguerre
    mask = resolve_use_hermgauss("adaptive", mass_T=torch.tensor([0.01, 0.05, 2.0, 5.0]))
    assert torch.is_tensor(mask) and mask.dtype == torch.bool
    torch.testing.assert_close(mask, torch.tensor([False, False, True, True]))


def test_resolve_use_hermgauss_adaptive_vmap_safe_keeps_tensor():
    """Under vmap the traced mask stays a tensor rather than a trace-breaking python bool."""
    mT = torch.tensor([0.05, 5.0])

    def f(m):
        out = resolve_use_hermgauss("adaptive", mass_T=m)
        return out.to(m.dtype)

    got = torch.func.vmap(f)(mT)
    torch.testing.assert_close(got, torch.tensor([0.0, 1.0], dtype=mT.dtype))
