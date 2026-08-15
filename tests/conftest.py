"""Suite-wide isolation guard: snapshots torch's default dtype/device before every test and restores
them after. Some tests (and experiments/base_experiment.py) mutate this global state without
restoring it, which would otherwise leak into later tests and make the suite order-dependent."""

import pytest
import torch

# Test tensors are small enough that the thread pool costs an order of magnitude more than the math.
torch.set_num_threads(1)


@pytest.fixture(autouse=True)
def _restore_torch_global_state():
    dtype = torch.get_default_dtype()
    device = torch.get_default_device()
    try:
        yield
    finally:
        torch.set_default_dtype(dtype)
        torch.set_default_device(device)
