"""detbal's SingleParticleBath: it is a CollisionTerm, and its estimator still runs end to end."""

import pytest
import torch

from beans.bath import Bath, CollisionTerm
from beans.particle import LearnedParticle
from experiments.detbal.bath import SingleParticleBath

GEN_KWARGS = dict(conc_mean=2, conc_std=5, rate_mean=1, rate_std=1, num_quad=32)


@pytest.fixture(autouse=True)
def _fp64():
    torch.set_default_dtype(torch.float64)


def _particle(is_boson=True):
    return LearnedParticle(
        condition_dim=0,
        mass=0.0,
        is_boson=is_boson,
        temperature=1.0,
        dofs=1,
        generator_kwargs=dict(n_dist=5, **GEN_KWARGS),
    )


def test_single_particle_bath_is_a_collision_term_not_a_bath():
    # _save_state gates the madnis checkpoint on isinstance(bath, Bath); detbal must not match
    assert issubclass(SingleParticleBath, CollisionTerm)
    assert not issubclass(SingleParticleBath, Bath)


@pytest.mark.parametrize("is_boson", [True, False])
def test_collision_operator_runs_and_is_finite(is_boson):
    p = _particle(is_boson)
    bath = SingleParticleBath(particle=p)
    bath.prepare(torch.zeros(1, 0))
    integrand = bath.get_collision_operator(nsamples=32)
    assert integrand.shape == (1, 32)
    assert torch.isfinite(integrand).all()


def test_lambda_uses_the_shared_gain_minus_loss_convention():
    # inherited get_Lambda returns (net, gain, loss, kappa) with net = gain - loss
    p = _particle()
    bath = SingleParticleBath(particle=p)
    bath.prepare(torch.zeros(1, 0))
    mom, _ = bath._sample_phase_space(16)
    net, gain, loss, kappa = bath.get_Lambda(mom)
    torch.testing.assert_close(net, gain - loss)
    assert kappa is None
