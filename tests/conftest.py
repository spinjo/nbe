"""Suite-wide isolation guard: snapshots torch's default dtype/device before every test and restores
them after. Some tests (and experiments/base_experiment.py) mutate this global state without
restoring it, which would otherwise leak into later tests and make the suite order-dependent."""

from functools import partial

import pytest
import torch

from beans.mlp import MLP
from beans.particle import LearnedParticle

# Test tensors are small enough that the thread pool costs an order of magnitude more than the math.
torch.set_num_threads(1)

GEN_KWARGS = dict(conc_mean=2, conc_std=5, rate_mean=1, rate_std=1, num_quad=32)
TINY_MLP = partial(MLP, hidden_channels=8, hidden_layers=2, activation="tanh")


def direct_particle(mass=0.0, is_boson=True, temperature=1.0, n_dist=8, num_quad=32, **kwargs):
    """A LearnedParticle on the direct-params (condition_dim=0) head."""
    return LearnedParticle(
        condition_dim=0,
        mass=mass,
        is_boson=is_boson,
        temperature=temperature,
        dofs=1,
        generator_kwargs=dict(GEN_KWARGS, n_dist=n_dist, num_quad=num_quad),
        **kwargs,
    )


@pytest.fixture(autouse=True)
def _restore_torch_global_state():
    dtype = torch.get_default_dtype()
    device = torch.get_default_device()
    try:
        yield
    finally:
        torch.set_default_dtype(dtype)
        torch.set_default_device(device)
