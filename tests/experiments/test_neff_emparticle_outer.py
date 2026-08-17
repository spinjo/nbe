"""EMParticle's outer surface is the identity: dummy sample/get_log_prob -> dummy sample_outer/
outer_log_prob, so no g_measure can draw real electron momenta with a bogus E/<E> density."""

import torch

from tests.experiments.conftest import em_particle


def test_emparticle_outer_sampler_is_identity():
    em = em_particle(mass0=1.0)
    em.set_logx(-2.0)
    em.prepare(torch.zeros(1, 0))
    ys, lqs = em.sample(6)
    yo, lqo = em.sample_outer(6)
    torch.testing.assert_close(yo, ys, rtol=0, atol=0)
    torch.testing.assert_close(lqo, lqs, rtol=0, atol=0)
    assert torch.all(yo == 1.0) and torch.all(lqo == 0.0)
    torch.testing.assert_close(em.outer_log_prob(yo), torch.zeros_like(yo), rtol=0, atol=0)
