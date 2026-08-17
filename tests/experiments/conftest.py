"""Shared doubles for the experiments tests: the EM electron surface every neff test builds on.

fp64 is the default throughout -- the entropy references and the Gauss-Newton solve's conditioning
depend on it, and `tests/conftest.py` restores the caller's dtype afterwards.
"""

import pytest
import torch

from experiments.neff.particle import EMParticle

ME = 0.51099895  # MeV
DOFS_E = 4


@pytest.fixture(autouse=True)
def _fp64():
    torch.set_default_dtype(torch.float64)


EM_KWARGS = dict(
    mass=ME,
    is_boson=False,
    temperature=1.0,
    dofs=DOFS_E,
    mass0=ME,  # the comoving reference mass, independent of `mass`
    num_quad=64,
    n_dist=100,
    photon_dofs=2,
)


def em_kwargs(**overrides):
    return EM_KWARGS | overrides


def em_particle(**overrides):
    return EMParticle(**em_kwargs(**overrides))
