"""Bath._reduce_mc_stats: the inner-MC (mean, M2, count) reduction."""

import math

import torch

from beans.bath import Bath

from ..conftest import direct_particle


class _BareBath(Bath):
    # only needs tiny/eps from a particle; the reducer touches no process list
    def __init__(self, particles):
        super().__init__(particles, mP=1e10, mass0=1.0)


def _reduce_mc(bath, delta):
    return bath._reduce_mc_stats(*bath._chunk_stats(delta))


def _bath():
    return _BareBath([direct_particle()])


def test_reduce_mc_matches_reference():
    """The reduction is the two-pass mean / var(correction=1)."""
    torch.manual_seed(0)
    bath = _bath()
    delta = torch.randn(7, 64)

    mean, std = _reduce_mc(bath, delta)

    N = delta.shape[-1]
    ref_mean = delta.mean(dim=-1)
    ref_std = (delta.var(dim=-1, correction=1).clamp(min=bath.tiny) / N).sqrt().clamp(min=bath.eps)
    torch.testing.assert_close(mean, ref_mean, rtol=0, atol=0)
    torch.testing.assert_close(std, ref_std, rtol=0, atol=0)


def test_reduce_mc_pooled_scales_std_as_inv_sqrt_n():
    """Pooling K chunks cuts the reported std by ~sqrt(K), on a synthetic Gaussian whose sample
    variance is well-behaved."""
    torch.manual_seed(0)
    bath = _bath()
    Ns, n, K = 4, 128, 25

    _, std1 = _reduce_mc(bath, torch.randn(Ns, n) + 2.0)
    _, stdK = _reduce_mc(bath, torch.randn(Ns, n * K) + 2.0)

    ratio = (stdK / std1).mean().item()
    assert 0.7 / math.sqrt(K) < ratio < 1.4 / math.sqrt(K)
