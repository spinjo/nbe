"""detbal's SingleParticleBath: its fully-integrated collision estimator."""

import pytest
import torch

from experiments.detbal.bath import SingleParticleBath
from tests.conftest import direct_particle


@pytest.mark.parametrize("is_boson", [True, False])
def test_collision_operator_runs_and_is_finite(is_boson):
    """The operator draws both incoming legs through the bath's own phase space and stays finite."""
    p = direct_particle(n_dist=5, is_boson=is_boson)
    bath = SingleParticleBath(particle=p)
    bath.prepare(torch.zeros(1, 0))
    integrand = bath.get_collision_operator(nsamples=32)
    assert integrand.shape == (1, 32)
    assert torch.isfinite(integrand).all()
