"""Bath._reduce_mc: the data-parallel inner-MC combine (no-op at world_size==1, pooled across shards)."""

import torch

from beans.bath import Bath
from beans.particle import LearnedParticle

GEN_KWARGS = dict(conc_mean=2, conc_std=5, rate_mean=1, rate_std=1, num_laggauss=32)


class _BareBath(Bath):
    # only needs tiny/eps from a particle; _reduce_mc touches no process list
    def __init__(self, particles):
        super().__init__(particles, mP=1e10, mass0=1.0, use_gpu=False)


def _bath():
    p = LearnedParticle(
        num_rho=0,
        mass=0.0,
        is_boson=True,
        temperature=1.0,
        dofs=1,
        generator_kwargs=dict(n_dist=8, **GEN_KWARGS),
    )
    return _BareBath([p])


def test_reduce_mc_world_size_one_matches_reference():
    """At world_size==1 the combine is the original two-pass mean / var(correction=1)."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    bath = _bath()
    delta = torch.randn(7, 64)

    mean, std = bath._reduce_mc(delta)

    N = delta.shape[-1]
    ref_mean = delta.mean(dim=-1)
    ref_std = (delta.var(dim=-1, correction=1).clamp(min=bath.tiny) / N).sqrt().clamp(min=bath.eps)
    torch.testing.assert_close(mean, ref_mean, rtol=0, atol=0)
    torch.testing.assert_close(std, ref_std, rtol=0, atol=0)


def test_reduce_mc_pooled_shards_match_full(monkeypatch):
    """Two shards combined via the all-reduced (s1, s2, count) equal the full single-pass result.

    Simulates world_size==2 in one process: shard A goes through _reduce_mc while all_reduce_sum_ adds
    shard B's summary stats, so n_total = N and the pooled variance must match var over all N samples."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    bath = _bath()
    delta = torch.randn(7, 128)
    a, b = delta[:, :64], delta[:, 64:]

    # reference: full-batch mean / std (the world_size==1 path on the concatenated samples)
    ref_mean, ref_std = bath._reduce_mc(delta)

    other = torch.stack([b.sum(dim=-1), b.square().sum(dim=-1)])  # shard B's (s1, s2)
    monkeypatch.setattr("beans.bath.get_world_size", lambda: 2)
    monkeypatch.setattr("beans.bath.all_reduce_sum_", lambda t: t.add_(other))

    mean, std = bath._reduce_mc(a)  # shard A + (faked) all-reduce of shard B

    torch.testing.assert_close(mean, ref_mean, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(std, ref_std, rtol=1e-12, atol=1e-12)
