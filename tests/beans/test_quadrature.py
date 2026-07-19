import math

import pytest
import torch

from beans.quadrature import get_nodes_weights, resolve_use_hermgauss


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


def test_caching():
    """Repeated calls with the same num return the same tensor objects."""
    nodes1, weights1 = get_nodes_weights(10)
    nodes2, weights2 = get_nodes_weights(10)
    assert nodes1 is nodes2
    assert weights1 is weights2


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
