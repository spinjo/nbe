"""Gauss-Laguerre and folded Gauss-Hermite rules: exactness on their integrands."""

import math

import pytest
import torch

from beans.quadrature import (
    get_nodes_weights,
)


@pytest.mark.parametrize("num", [16, 186])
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
