import math

import pytest
import torch

from beans.laggauss import get_nodes_weights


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
            integral, torch.tensor(float(math.factorial(k))), atol=1e-8, rtol=1e-8
        )


def test_caching():
    """Repeated calls with the same num return the same tensor objects."""
    nodes1, weights1 = get_nodes_weights(10)
    nodes2, weights2 = get_nodes_weights(10)
    assert nodes1 is nodes2
    assert weights1 is weights2
