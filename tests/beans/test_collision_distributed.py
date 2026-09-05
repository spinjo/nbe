"""Bath._reduce_mc_stats: the inner-MC combine (single-shard reduction and the data-parallel
pooling across shards)."""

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


def test_reduce_mc_world_size_one_matches_reference():
    """At world_size==1 the combine is the original two-pass mean / var(correction=1)."""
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
    """Standard error ~ sigma/sqrt(N): pooling K chunks of a light-tailed estimator cuts the
    reported std by ~sqrt(K). Synthetic Gaussian, so the sample variance is well-behaved -- the
    phase-space determinant's heavy tail makes the physics std a poor basis for this assertion."""
    torch.manual_seed(0)
    bath = _bath()
    Ns, n, K = 4, 128, 25

    _, std1 = _reduce_mc(bath, torch.randn(Ns, n) + 2.0)
    _, stdK = _reduce_mc(bath, torch.randn(Ns, n * K) + 2.0)

    ratio = (stdK / std1).mean().item()
    assert 0.7 / math.sqrt(K) < ratio < 1.4 / math.sqrt(K)


def _fake_two_pass_allreduce(monkeypatch, other, n_other):
    """Stand in for the two collectives _reduce_mc_stats fires on a 2-rank job.

    Call 1 carries sum(x), so add the other shard's sum. Call 2 carries the other shard's
    M2 + n*(mean_other - mean_global)^2, which needs the global mean the first call produced, so the
    fake has to be stateful."""
    state = {"n": 0, "mean": None}
    mean_other = other.mean(dim=-1)
    m2_other = (other - mean_other.unsqueeze(-1)).square().sum(dim=-1)

    def fake(t):
        state["n"] += 1
        if state["n"] == 1:
            t.add_(mean_other * n_other)
            state["sum"] = t.clone()
            return t
        mean_global = state["sum"] / (state["n_total"])
        return t.add_(m2_other + n_other * (mean_other - mean_global).square())

    monkeypatch.setattr("beans.bath.all_reduce_sum_", fake)
    return state


def test_reduce_mc_pooled_shards_match_full(monkeypatch):
    """Two shards combined by the parallel-variance reducer equal the full single-pass result.

    Simulates world_size==2 in one process: shard A goes through the reducer while all_reduce_sum_
    folds in shard B, so n_total = N and the pooled variance must match var over all N samples. A
    one-pass (S2 - S1^2/n) form cannot do this -- see the large-mean test below."""
    torch.manual_seed(0)
    bath = _bath()
    delta = torch.randn(7, 128)
    a, b = delta[:, :64], delta[:, 64:]

    # reference: full-batch mean / std (the world_size==1 path on the concatenated samples)
    ref_mean, ref_std = _reduce_mc(bath, delta)

    state = _fake_two_pass_allreduce(monkeypatch, b, b.shape[-1])
    state["n_total"] = delta.shape[-1]
    monkeypatch.setattr("beans.bath.get_world_size", lambda: 2)

    mean, std = _reduce_mc(bath, a)  # shard A + (faked) all-reduce of shard B

    torch.testing.assert_close(mean, ref_mean, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(std, ref_std, rtol=1e-12, atol=1e-12)


def test_reduce_mc_stats_survives_a_large_mean(monkeypatch):
    """The multi-rank variance must not cancel catastrophically on a large-mean/small-spread
    estimator -- the collision estimator's normal regime deep in the march, where a one-pass form
    returns a negative variance and reports the step term as noise-free."""
    torch.manual_seed(0)
    bath = _bath()
    delta = 1e8 + 1e-3 * torch.randn(3, 256)
    a, b = delta[:, :128], delta[:, 128:]

    ref_mean, ref_std = _reduce_mc(bath, delta)

    state = _fake_two_pass_allreduce(monkeypatch, b, b.shape[-1])
    state["n_total"] = delta.shape[-1]
    monkeypatch.setattr("beans.bath.get_world_size", lambda: 2)

    mean, std = _reduce_mc(bath, a)

    torch.testing.assert_close(mean, ref_mean, rtol=1e-12, atol=0)
    torch.testing.assert_close(std, ref_std, rtol=1e-5, atol=0)
    assert (std > 10 * bath.eps).all()  # a real spread, not the clamp floor

    # for contrast, the one-pass form on the same data: S2 and S1^2/n agree so closely that their
    # difference keeps no correct digits -- it collapses to an exactly zero variance on most rows,
    # reporting the step term as noise-free, and is orders too large on the rest.
    s1 = delta.sum(dim=-1)
    s2 = delta.square().sum(dim=-1)
    n = delta.shape[-1]
    one_pass = (s2 - s1 * s1 / n) / (n - 1)
    true_var = delta.var(dim=-1, correction=1)
    assert (one_pass == 0).any()
    assert ((one_pass - true_var).abs() / true_var >= 1.0).all()
