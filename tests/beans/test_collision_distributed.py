"""Bath._reduce_mc: the data-parallel inner-MC combine (no-op at world_size==1, pooled across shards)."""

import torch

from beans.bath import Bath
from beans.particle import LearnedParticle

GEN_KWARGS = dict(conc_mean=2, conc_std=5, rate_mean=1, rate_std=1, num_quad=32)


class _BareBath(Bath):
    # only needs tiny/eps from a particle; _reduce_mc touches no process list
    def __init__(self, particles):
        super().__init__(particles, mP=1e10, mass0=1.0)


def _bath():
    p = LearnedParticle(
        condition_dim=0,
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


def _fake_two_pass_allreduce(monkeypatch, other, n_other):
    """Stand in for the two collectives `_reduce_mc_stats` fires on a 2-rank job.

    Call 1 carries sum(x) -- add the other shard's sum. Call 2 carries the other shard's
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

    Simulates world_size==2 in one process: shard A goes through _reduce_mc while all_reduce_sum_
    folds in shard B, so n_total = N and the pooled variance must match var over all N samples. This
    is what the one-pass (S2 - S1^2/n) form the reducer used to run cannot do -- see
    test_reduce_mc_stats_survives_a_large_mean below."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    bath = _bath()
    delta = torch.randn(7, 128)
    a, b = delta[:, :64], delta[:, 64:]

    # reference: full-batch mean / std (the world_size==1 path on the concatenated samples)
    ref_mean, ref_std = bath._reduce_mc(delta)

    state = _fake_two_pass_allreduce(monkeypatch, b, b.shape[-1])
    state["n_total"] = delta.shape[-1]
    monkeypatch.setattr("beans.bath.get_world_size", lambda: 2)

    mean, std = bath._reduce_mc(a)  # shard A + (faked) all-reduce of shard B

    torch.testing.assert_close(mean, ref_mean, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(std, ref_std, rtol=1e-12, atol=1e-12)


def test_reduce_mc_stats_survives_a_large_mean(monkeypatch):
    """The multi-rank variance must not cancel catastrophically on a large-mean/small-spread
    estimator -- the collision estimator's normal regime deep in the march, where the retired
    one-pass form returned a negative variance and reported the step term as noise-free."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    bath = _bath()
    delta = 1e8 + 1e-3 * torch.randn(3, 256)
    a, b = delta[:, :128], delta[:, 128:]

    ref_mean, ref_std = bath._reduce_mc(delta)

    state = _fake_two_pass_allreduce(monkeypatch, b, b.shape[-1])
    state["n_total"] = delta.shape[-1]
    monkeypatch.setattr("beans.bath.get_world_size", lambda: 2)

    mean, std = bath._reduce_mc(a)

    torch.testing.assert_close(mean, ref_mean, rtol=1e-12, atol=0)
    torch.testing.assert_close(std, ref_std, rtol=1e-5, atol=0)
    assert (std > 10 * bath.eps).all()  # a real spread, not the clamp floor

    # for contrast, the retired one-pass form on the same data: S2 and S1^2/n agree to ~1e18 while
    # their difference is ~1e-6, so the subtraction keeps no correct digits -- it collapses to an
    # exactly ZERO variance on most rows (the step term reported as noise-free) and is 6 orders too
    # large on the rest.
    s1 = delta.sum(dim=-1)
    s2 = delta.square().sum(dim=-1)
    n = delta.shape[-1]
    one_pass = (s2 - s1 * s1 / n) / (n - 1)
    true_var = delta.var(dim=-1, correction=1)
    assert (one_pass == 0).any()
    assert ((one_pass - true_var).abs() / true_var >= 1.0).all()
