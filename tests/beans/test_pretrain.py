"""pretrain: the equilibrium fit batches and their Fisher-Rao weights."""

import math

import torch

from beans.pretrain import fisher_rao_weights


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


def test_fisher_rao_weights_are_exact_in_the_underflowing_tail():
    """The log-space build keeps the tail weight ratio exact where q*t underflows."""
    t = [1e-30, 1e-200, 1e-300]
    w = fisher_rao_weights(torch.tensor([math.log(v) for v in t]), torch.tensor(t))
    assert torch.isfinite(w).all() and (w > 0).all()
    torch.testing.assert_close(w[-1] / w[-2], torch.tensor(1e100))
