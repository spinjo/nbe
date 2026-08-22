"""detbal's SingleParticleBath: it is a CollisionTerm, and its estimator still runs end to end."""

import pytest
import torch

from beans.bath import Bath, CollisionTerm
from experiments.detbal.bath import SingleParticleBath
from tests.conftest import direct_particle


def test_single_particle_bath_is_a_collision_term_not_a_bath():
    # _save_state gates the madnis checkpoint on isinstance(bath, Bath); detbal must not match
    assert issubclass(SingleParticleBath, CollisionTerm)
    assert not issubclass(SingleParticleBath, Bath)


@pytest.mark.parametrize("is_boson", [True, False])
def test_collision_operator_runs_and_is_finite(is_boson):
    p = direct_particle(n_dist=5, is_boson=is_boson)
    bath = SingleParticleBath(particle=p)
    bath.prepare(torch.zeros(1, 0))
    integrand = bath.get_collision_operator(nsamples=32)
    assert integrand.shape == (1, 32)
    assert torch.isfinite(integrand).all()


def test_lambda_uses_the_shared_gain_minus_loss_convention():
    # inherited get_Lambda returns (net, gain, loss, kappa) with net = gain - loss
    p = direct_particle(n_dist=5)
    bath = SingleParticleBath(particle=p)
    bath.prepare(torch.zeros(1, 0))
    mom, _ = bath._sample_phase_space(16)
    net, gain, loss, kappa = bath.get_Lambda(mom)
    torch.testing.assert_close(net, gain - loss)
    assert kappa is None
