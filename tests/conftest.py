"""Suite-wide builders and isolation guard: tests run in float64, dtype and device restored."""

import math
from functools import partial

import pytest
import torch

from beans.mlp import MLP
from beans.particle import EquilibriumParticle, LearnedParticle

# Test tensors are small enough that the thread pool costs an order of magnitude more than the math.
torch.set_num_threads(1)
# Tests check the math, not the compiler: recompiling every new shape doubled the suite.
torch._dynamo.config.disable = True

GEN_KWARGS = dict(conc_mean=2, conc_std=5, rate_mean=1, rate_std=1, num_quad=32)
TINY_MLP = partial(MLP, hidden_channels=8, hidden_layers=2, activation="tanh")


def direct_particle(mass=0.0, statistics="bose", temperature=1.0, n_dist=8, num_quad=32, **kwargs):
    """A LearnedParticle on the direct-params (condition_dim=0) head."""
    return LearnedParticle(
        condition_dim=0,
        mass=mass,
        statistics=statistics,
        temperature=temperature,
        dofs=1,
        generator_kwargs=dict(GEN_KWARGS, n_dist=n_dist, num_quad=num_quad),
        **kwargs,
    )


def mlp_particle(mass=0.0, statistics="bose", n_dist=8, net=TINY_MLP, **kwargs):
    """A LearnedParticle on a one-channel MLP head, prepared on (B, 1) conditions."""
    return LearnedParticle(
        net=net,
        condition_dim=1,
        mass=mass,
        statistics=statistics,
        temperature=1.0,
        dofs=1,
        generator_kwargs=dict(GEN_KWARGS, n_dist=n_dist),
        **kwargs,
    )


def mu_particle(mass=20.0, statistics="bose", condition_dim=0, learn_temperature=False, **kwargs):
    """A mu-learning EquilibriumParticle: direct head, or a one-channel MLP head on (B, 1)
    conditions; mass 20 keeps Bose/Fermi corrections at e^-20."""
    net = TINY_MLP if condition_dim else None
    return EquilibriumParticle(
        mass=mass,
        statistics=statistics,
        temperature=1.0,
        dofs=1,
        net=net,
        condition_dim=condition_dim,
        learn_temperature=learn_temperature,
        learn_chemical_potential=True,
        **kwargs,
    )


def equilibrium_at_mu(mu, mass=0.0, mass0=1.0, **kwargs):
    """An EquilibriumParticle held at chemical potential mu by its learned (T, mu) head at logx=0; a
    boson's raw mu is inverted through the mu < mass softplus guard."""
    p = EquilibriumParticle(
        mass=mass, mass0=mass0, learn_temperature=True, learn_chemical_potential=True, **kwargs
    )
    m = mass / mass0
    mu_raw = m - math.log(math.expm1(m - mu)) if p.is_bose else mu
    with torch.no_grad():
        p.net.generator_params[1] = mu_raw / p.temperature
    return p


@pytest.fixture(autouse=True)
def _restore_torch_global_state():
    dtype = torch.get_default_dtype()
    device = torch.get_default_device()
    torch.set_default_dtype(torch.float64)  # the Gauss-Newton solves need it
    try:
        yield
    finally:
        torch.set_default_dtype(dtype)
        torch.set_default_device(device)
