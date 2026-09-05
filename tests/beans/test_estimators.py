"""The shared MC estimator diagnostics: the IS health meters and their device/dtype contracts."""

import math

import pytest
import torch

from beans.estimators import ess, max_share, pareto_k


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a non-default device to differ")
def test_pareto_k_survives_a_cuda_default_device():
    """_abs_weights moves the weights to CPU, so every tensor _gpdfit builds must follow the DATA's
    device, not the process default. Otherwise a GPU run crashes in the first step's ESS block."""
    try:
        torch.set_default_device("cuda")
        w = torch.arange(1, 201, dtype=torch.double, device="cuda") ** 2
        k = pareto_k(w)
        assert math.isfinite(k)
    finally:
        torch.set_default_device("cpu")


def test_ess():
    assert ess([1.0] * 100) == pytest.approx(100.0)  # uniform -> every draw counts
    assert ess([1e6] + [1.0] * 99) == pytest.approx(1.0, abs=1e-3)  # one draw carries it all
    assert ess([2.0, 2.0, 0.0, 0.0]) == pytest.approx(2.0)  # zero weights don't count
    assert math.isnan(ess([]))
    assert math.isnan(ess([0.0, 0.0]))


def test_max_share():
    assert max_share([1.0, 1.0, 1.0, 1.0]) == pytest.approx(0.25)
    assert max_share([0.0, 0.0, 10.0]) == pytest.approx(1.0)
    assert math.isnan(max_share([]))


def test_pareto_k_heavy_vs_light():
    torch.manual_seed(0)
    light = torch.rand(2000) + 0.5  # bounded -> thin tail
    k_light = pareto_k(light)
    heavy = torch.rand(2000) ** (-1.0 / 0.9)  # Pareto-like, shape ~0.9 -> fat tail
    k_heavy = pareto_k(heavy)
    assert k_light < 0.7
    assert k_heavy > 0.7
    assert math.isnan(pareto_k(torch.ones(5)))  # too small to fit
