"""pretrain: the equilibrium fit batches and their Fisher-Rao weights."""

import math
from functools import partial

import pytest
import torch

from beans.condition import ConditionPrior
from beans.pretrain import fisher_rao_weights, pretrain_batches

from ..conftest import direct_particle

_particle = partial(direct_particle, num_quad=16)


def test_batches_target_equilibrium_g_weighted_by_the_own_draw():
    """Each batch targets equilibrium_g on the particle's own draw, weighted by its own density."""
    torch.manual_seed(0)
    particles = [_particle(), _particle(mass=1.0)]
    condition0 = torch.zeros(1, particles[0].condition_dim)
    batch = pretrain_batches(particles, condition0, 64, ConditionPrior())
    for p, (condition, y, target, weights) in zip(particles, batch, strict=True):
        assert condition.shape == (64, p.condition_dim)
        p.prepare(condition0)
        torch.testing.assert_close(target, p.equilibrium_g(y))
        torch.testing.assert_close(weights, fisher_rao_weights(p.outer_log_prob(y), target))


def test_fisher_rao_weights_cancel_the_draw_density():
    """w = 1/(q*t) up to the mean-1 normalization, whatever proposal q the draw came from."""
    torch.manual_seed(0)
    q = torch.rand(500) + 0.5
    t = torch.rand(500) + 0.5
    w = fisher_rao_weights(q.log(), t)
    torch.testing.assert_close(w.mean(), torch.tensor(1.0))
    wqt = w * q * t
    torch.testing.assert_close(wqt, wqt[0].expand_as(wqt))


def test_fisher_rao_weight_floor_bounds_the_relative_error_regime():
    """t is floored at TARGET_REL_FLOOR*max(t): 1/t weighting above the floor, constant below."""
    w = fisher_rao_weights(torch.zeros(4), torch.tensor([1.0, 1e-4, 1e-8, 1e-12]))
    torch.testing.assert_close(w[3], w[2])
    torch.testing.assert_close(w[1] / w[0], torch.tensor(1e4))
    torch.testing.assert_close(w[3] / w[0], torch.tensor(1e8))


@pytest.mark.parametrize(
    "log_q,t,ratio",
    [
        ([math.log(v) for v in (1e-30, 1e-200, 1e-300)], [1e-30, 1e-200, 1e-300], 1e100),
        ([-700.0, -720.0], [1.0, 1.0], math.exp(20.0)),  # the second q is subnormal
    ],
)
def test_fisher_rao_weights_are_exact_in_the_underflowing_tail(log_q, t, ratio):
    """The log-space build keeps the tail weight ratio exact where q or q*t underflows."""
    w = fisher_rao_weights(torch.tensor(log_q), torch.tensor(t))
    assert torch.isfinite(w).all() and (w > 0).all()
    torch.testing.assert_close(w[-1] / w[-2], torch.tensor(ratio))
