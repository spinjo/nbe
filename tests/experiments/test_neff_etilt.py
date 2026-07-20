"""Energy-tilted outer sampler (g_measure="number"/"energy") on the neff sector.

EMParticle's outer surface is the identity (dummy sample/get_log_prob -> dummy sample_outer/
outer_log_prob), so a number/energy g_measure never draws real electron momenta with a bogus E/<E>
density.
"""

import pytest
import torch

from experiments.neff.particle import EMParticle

ME, MASS0, DOFS_E = 0.511, 1.0, 4.0


@pytest.fixture(autouse=True)
def _fp64():
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(prev)


# --- EMParticle outer surface is the identity --------------------------------------------


def test_emparticle_outer_sampler_is_identity():
    em = EMParticle(
        mass=ME,
        is_boson=False,
        temperature=1.0,
        dofs=DOFS_E,
        mass0=MASS0,
        num_quad=64,
        n_dist=100,
        photon_dofs=2,
    )
    em.set_logx(-2.0)
    em.prepare(torch.zeros(1, 0))
    ys, lqs = em.sample(6)
    yo, lqo = em.sample_outer(6)
    torch.testing.assert_close(yo, ys, rtol=0, atol=0)
    torch.testing.assert_close(lqo, lqs, rtol=0, atol=0)
    assert torch.all(yo == 1.0) and torch.all(lqo == 0.0)
    torch.testing.assert_close(em.outer_log_prob(yo), torch.zeros_like(yo), rtol=0, atol=0)
