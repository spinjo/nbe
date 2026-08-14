"""Device/dtype contracts of the shared MC estimator diagnostics."""

import math

import pytest
import torch

from beans.estimators import pareto_k


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a non-default device to differ")
def test_pareto_k_survives_a_cuda_default_device():
    """_as_weights moves the weights to CPU, so every tensor _gpdfit builds must follow the DATA's
    device, not the process default. Otherwise a GPU run crashes in the first step's ESS block."""
    torch.set_default_dtype(torch.float64)
    try:
        torch.set_default_device("cuda")
        w = torch.arange(1, 201, dtype=torch.double, device="cuda") ** 2
        k = pareto_k(w)
        assert math.isfinite(k)
    finally:
        torch.set_default_device("cpu")
