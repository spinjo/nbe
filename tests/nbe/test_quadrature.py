"""Gauss-Laguerre and folded Gauss-Hermite rules: exactness on their integrands."""

import math

import pytest
import torch

from nbe.quadrature import get_nodes_weights


@pytest.mark.parametrize("use_hermgauss, num", [(False, 16), (False, 186), (True, 4), (True, 64)])
def test_rule_is_exact_on_its_integrands(use_hermgauss, num):
    """sum_i w_i x_i^(k+s) = Gamma(k+1+s): Laguerre at s = 0, folded Hermite at s = 1/2."""
    nodes, weights = get_nodes_weights(num, use_hermgauss=use_hermgauss)
    assert nodes.shape == (num,)  # not clipped to a smaller rule
    s = 0.5 if use_hermgauss else 0.0
    for k in range(6):
        integral = (weights * nodes ** (k + s)).sum()
        expect = torch.tensor(math.gamma(k + 1 + s), dtype=integral.dtype)
        torch.testing.assert_close(integral, expect, atol=1e-8, rtol=1e-8)
