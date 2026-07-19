"""Bath.get_collision_step_term: per-outer-sample step term y_s^2*(C/H) + MC std."""

import math
from types import SimpleNamespace

import pytest
import torch

from beans.bath import Bath, CollisionStepTerm, CollisionTerm
from beans.particle import EquilibriumParticle, LearnedParticle

GEN_KWARGS = dict(conc_mean=2, conc_std=5, rate_mean=1, rate_std=1, num_quad=32)


class _ConstAmpCollision(CollisionTerm):
    """Constant positive amplitude; keeps the real get_Lambda (so equilibrium -> 0)."""

    amp = 1.0

    def get_amplitude(self, p):
        s = p[..., 0, 0]  # (Ns, N) shape carrier
        return self.amp * torch.ones_like(s), torch.zeros_like(s)


class _PosLambdaCollision(_ConstAmpCollision):
    """Force Lambda = +1 so integrand = det >= 0."""

    def get_Lambda(self, p, with_kappa=False):
        o = torch.ones(p.shape[:-2], dtype=p.dtype, device=p.device)  # (Ns, N)
        kappa = torch.zeros_like(o) if with_kappa else None
        return o, o, torch.zeros_like(o), kappa


class _MockBath(Bath):
    """Single self-process (0,0)<->(0,0) bath with a mock collision term."""

    def __init__(self, particles, collision_cls=_ConstAmpCollision):
        super().__init__(particles, mP=1e10, mass0=1.0, use_gpu=False)
        proc = collision_cls(idxs_in=(0, 0), idxs_out=(0, 0), particles=particles)
        self.process_list = [proc]
        self.process_list_by_particle = {0: [proc]}


def _learned_particle(mass=0.0, is_boson=True, n_dist=8):
    return LearnedParticle(
        num_rho=0,
        mass=mass,
        is_boson=is_boson,
        temperature=1.0,
        dofs=1,
        generator_kwargs=dict(n_dist=n_dist, **GEN_KWARGS),
    )


def test_shapes_and_finite():
    """step_term/std/c_over_h are (Ns,), finite, std > 0."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    ns, nsamples = 8, 64

    p = _learned_particle()
    bath = _MockBath([p])
    p.prepare(torch.zeros(ns, p.num_rho))  # B = Ns
    y1, _ = p.sample(1)  # (Ns, 1)

    out = bath.get_collision_step_term(y1, nsamples)

    for t in (out.step_term, out.std, out.c_over_h):
        assert t.shape == (ns,)
        assert torch.isfinite(t).all()
    assert (out.std > 0).all()


def test_sign_and_y2_factor():
    """Lambda=+1, amp>0 => c_over_h>=0; step_term == y_s^2 * c/H."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    ns, nsamples = 8, 64

    p = _learned_particle()
    bath = _MockBath([p], collision_cls=_PosLambdaCollision)
    p.prepare(torch.zeros(ns, p.num_rho))
    y1, _ = p.sample(1)

    out = bath.get_collision_step_term(y1, nsamples)

    assert (out.c_over_h >= 0).all()
    assert (out.c_over_h > 0).any()  # non-trivial
    torch.testing.assert_close(out.step_term, y1.reshape(-1) ** 2 * out.c_over_h, rtol=0, atol=0)


def test_reduce_mc_stable_for_large_mean():
    """_reduce_mc's two-pass variance stays exact for a large-mean estimator; the naive one-pass form
    s2 - s1^2/n cancels catastrophically here. The accumulate>1 path reduces the full list this way."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    stub = SimpleNamespace(tiny=1e-300, eps=1e-30)
    delta = 1e6 + 1e-2 * torch.randn(5, 400)  # huge mean, tiny spread -> stresses cancellation
    n = delta.shape[-1]

    _, std_two = Bath._reduce_mc(stub, delta)
    ref = (delta.var(-1, correction=1) / n).sqrt()  # exact two-pass reference
    torch.testing.assert_close(std_two, ref, rtol=1e-12, atol=0)

    # one-pass pooled form (s2 - s1^2/n) is badly wrong on this data -> justifies the two-pass list
    s1, s2 = delta.sum(-1), delta.square().sum(-1)
    var_one = (s2 - s1 * s1 / n) / (n - 1)
    var_ref = delta.var(-1, correction=1)
    assert (var_one < 0).any() or ((var_one - var_ref).abs() / var_ref > 0.1).any()


def test_reduce_mc_pooled_scales_std_as_inv_sqrt_n():
    """Standard error ~ sigma/sqrt(N): pooling K chunks of a light-tailed estimator cuts the reported
    std by ~sqrt(K). (Synthetic Gaussian, so the sample variance is well-behaved, unlike the phase-
    space determinant whose heavy tail makes the physics std a poor basis for this assertion.)"""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    stub = SimpleNamespace(tiny=1e-300, eps=1e-30)
    Ns, n, K = 4, 128, 25
    small = torch.randn(Ns, n) + 2.0
    _, std1 = Bath._reduce_mc(stub, small)
    big = torch.randn(Ns, n * K) + 2.0  # K x more samples
    _, stdK = Bath._reduce_mc(stub, big)
    ratio = (stdK / std1).mean().item()
    assert 0.7 / math.sqrt(K) < ratio < 1.4 / math.sqrt(K)


def test_accumulate_shapes_and_consistency():
    """accumulate=K on the physics bath: valid shapes/finite, and the accumulated mean agrees with the
    single-chunk mean within a few combined sigma (independent draws of the same estimator)."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    ns, nsamples, K = 8, 128, 4

    p = _learned_particle()
    bath = _MockBath([p], collision_cls=_PosLambdaCollision)
    p.prepare(torch.zeros(ns, p.num_rho))
    y1, _ = p.sample(1)

    torch.manual_seed(1)
    one = bath.get_collision_step_term(y1, nsamples, accumulate=1)
    torch.manual_seed(2)
    many = bath.get_collision_step_term(y1, nsamples, accumulate=K)

    combined = (one.std**2 + many.std**2).sqrt()
    assert ((one.step_term - many.step_term).abs() < 6 * combined).all()
    for t in (many.step_term, many.std, many.c_over_h):
        assert t.shape == (ns,) and torch.isfinite(t).all()


def test_accumulate_one_matches_direct_reduction():
    """accumulate=1 must be byte-identical to the un-accumulated path (same RNG stream)."""
    torch.set_default_dtype(torch.float64)
    p = _learned_particle()
    bath = _MockBath([p], collision_cls=_PosLambdaCollision)
    p.prepare(torch.zeros(6, p.num_rho))
    torch.manual_seed(3)
    y1, _ = p.sample(1)

    torch.manual_seed(7)
    a = bath.get_collision_step_term(y1, 48, accumulate=1)
    torch.manual_seed(7)
    b = bath.get_collision_step_term(y1, 48)  # default accumulate
    torch.testing.assert_close(a.step_term, b.step_term, rtol=0, atol=0)
    torch.testing.assert_close(a.std, b.std, rtol=0, atol=0)


def test_step_term_is_grad_free():
    """The production step term must run under no_grad: with learnable particle params, none of the
    outputs may carry an autograd graph (a retained graph multiplies the march's peak memory)."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)

    p = _learned_particle()
    bath = _MockBath([p], collision_cls=_PosLambdaCollision)
    p.prepare(torch.zeros(4, p.num_rho))
    y1, _ = p.sample(1)

    out = bath.get_collision_step_term(y1, 32, accumulate=2)
    for t in (out.step_term, out.std, out.c_over_h):
        assert not t.requires_grad and t.grad_fn is None
    for proc in bath.process_list:  # results dict must not pin a graph either
        assert not proc.results["integrand"].requires_grad


def test_x0_noop_at_equilibrium():
    """Exact equilibrium fermion => detailed balance => Lambda=0 => step_term~0."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    ns, nsamples = 8, 256

    p = EquilibriumParticle(mass=1.0, is_boson=False, temperature=1.0, dofs=1)
    bath = _MockBath([p])
    p.prepare(torch.zeros(ns, 0))  # B = Ns
    y1, _ = p.sample(1)  # (Ns, 1)

    out = bath.get_collision_step_term(y1, nsamples)

    assert torch.isfinite(out.step_term).all()
    # collision must be negligible vs the g = y^2 * f_eq scale
    g_scale = (y1.reshape(-1) ** 2 * p.get_f(y1).reshape(-1)).abs().max()
    assert out.step_term.abs().max() < 1e-6 * g_scale


def test_breakdown_shapes_and_split():
    """gain/loss/net (+ stds, hubble) are (Ns,), finite; net == gain - loss exactly; Lambda_mns=0 -> loss=0."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    ns, nsamples = 8, 64

    p = _learned_particle()
    bath = _MockBath([p], collision_cls=_PosLambdaCollision)
    p.prepare(torch.zeros(ns, p.num_rho))  # B = Ns
    y1, _ = p.sample(1)

    bd = bath.get_collision_breakdown(y1, nsamples)

    for t in (bd.gain, bd.loss, bd.net, bd.gain_std, bd.loss_std, bd.net_std, bd.hubble):
        assert t.shape == (ns,)
        assert torch.isfinite(t).all()
    assert (bd.gain_std > 0).all() and (bd.hubble > 0).all()
    torch.testing.assert_close(bd.net, bd.gain - bd.loss, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(bd.loss, torch.zeros_like(bd.loss), rtol=0, atol=0)  # Lambda_mns = 0


def test_breakdown_detailed_balance():
    """Exact equilibrium fermion => gain == loss within MC, net negligible against either."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    ns, nsamples = 8, 256

    p = EquilibriumParticle(mass=1.0, is_boson=False, temperature=1.0, dofs=1)
    bath = _MockBath([p])
    p.prepare(torch.zeros(ns, 0))  # B = Ns
    y1, _ = p.sample(1)

    bd = bath.get_collision_breakdown(y1, nsamples)

    assert (bd.gain > 0).all() and (bd.loss > 0).all()
    torch.testing.assert_close(bd.gain, bd.loss, rtol=1e-3, atol=0)  # detailed balance
    assert bd.net.abs().max() < 1e-3 * bd.gain.max()  # net = gain - loss is the small residual


class _Amp3Collision(_PosLambdaCollision):
    amp = 3.0


class _MockBath2(Bath):
    """Two self-processes with distinct amplitudes (1 and 3) for the per-process breakdown split."""

    def __init__(self, particles):
        super().__init__(particles, mP=1e10, mass0=1.0, use_gpu=False)
        p1 = _PosLambdaCollision(idxs_in=(0, 0), idxs_out=(0, 0), particles=particles)
        p2 = _Amp3Collision(idxs_in=(0, 0), idxs_out=(0, 0), particles=particles)
        self.process_list = [p1, p2]
        self.process_list_by_particle = {0: [p1, p2]}


def test_breakdown_by_process_split_and_total_identity():
    """by_process=True: per-process net/gain/loss means sum to the total (linearity of the mean),
    the amp=3 process contributes ~3x the amp=1 one, and the total is byte-identical to the
    by_process=False call under the same seed (same RNG stream, same reduction)."""
    torch.set_default_dtype(torch.float64)
    ns, nsamples = 6, 64

    p = _learned_particle()
    bath = _MockBath2([p])
    p.prepare(torch.zeros(ns, p.num_rho))
    torch.manual_seed(3)
    y1, _ = p.sample(1)

    torch.manual_seed(11)
    total_plain = bath.get_collision_breakdown(y1, nsamples)
    torch.manual_seed(11)
    total, per = bath.get_collision_breakdown(y1, nsamples, by_process=True)

    assert len(per) == 2  # identical index patterns must still yield two distinct keys
    for t_ref, t in ((total_plain.net, total.net), (total_plain.net_std, total.net_std)):
        torch.testing.assert_close(t_ref, t, rtol=0, atol=0)
    parts = list(per.values())
    for field in ("net", "gain", "loss"):
        summed = sum(getattr(b, field) for b in parts)
        torch.testing.assert_close(summed, getattr(total, field), rtol=1e-12, atol=1e-300)
    # amp=3 vs amp=1 (independent MC draws per process, so only an aggregate direction check)
    assert parts[1].gain.sum() > parts[0].gain.sum()


def test_breakdown_by_process_accumulate():
    """The accumulate>1 path carries the per-process split too and keeps shapes/finiteness."""
    torch.set_default_dtype(torch.float64)
    ns, nsamples, K = 6, 32, 4

    p = _learned_particle()
    bath = _MockBath2([p])
    p.prepare(torch.zeros(ns, p.num_rho))
    torch.manual_seed(5)
    y1, _ = p.sample(1)

    total, per = bath.get_collision_breakdown(y1, nsamples, accumulate=K, by_process=True)
    assert len(per) == 2
    for bd in (total, *per.values()):
        for t in (bd.gain, bd.loss, bd.net, bd.gain_std, bd.loss_std, bd.net_std):
            assert t.shape == (ns,) and torch.isfinite(t).all()
    summed = sum(b.net for b in per.values())
    torch.testing.assert_close(summed, total.net, rtol=1e-12, atol=1e-300)


def test_tail_diagnostics_shape_and_ranges():
    """get_collision_tail_diagnostics returns finite, sane-range diagnostics and never mutates the
    production step-term path (called independently, same MockBath instance)."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    ns, nsamples = 8, 256

    p = _learned_particle()
    bath = _MockBath([p], collision_cls=_PosLambdaCollision)
    p.prepare(torch.zeros(ns, p.num_rho))
    y1, _ = p.sample(1)

    diag = bath.get_collision_tail_diagnostics(y1, nsamples)
    assert set(diag) == {"max_share", "excess_kurtosis", "pareto_k"}
    for v in diag.values():
        assert math.isfinite(v)
    assert 0.0 < diag["max_share"] <= 1.0
    assert diag["excess_kurtosis"] > -3.0  # kurtosis of any real distribution is >= -2 in practice

    out = bath.get_collision_step_term(y1, nsamples)  # unaffected by the diagnostic call above
    assert torch.isfinite(out.step_term).all()


def test_pareto_k_light_tail_vs_heavy_tail():
    """A uniform (bounded, light-tailed) sample gets a small/negative k_hat; a heavy-tailed sample
    (few dominant outliers) gets a much larger one -- the ordering the PSIS gate relies on."""
    torch.manual_seed(0)
    light = torch.rand(5000)  # bounded support -> negative shape
    heavy = torch.distributions.Pareto(1.0, 1.5).sample((5000,))  # genuinely heavy-tailed

    k_light = Bath._pareto_k(light)
    k_heavy = Bath._pareto_k(heavy)
    assert k_light < 0.3
    assert k_heavy > k_light + 0.3


def test_collision_step_term_cat_concatenates_and_reduces_share():
    """CollisionStepTerm.cat joins independent outer batches (the stepper's accumulate_batchsize)
    field-by-field. A single spike-dominated chunk has share = max|s|/sum|s| ~ 1; concatenating
    `nbatch` such chunks dilutes it to ~1/nbatch -- the outer-batch variance reducer, at the term level."""
    torch.set_default_dtype(torch.float64)
    Ns, nbatch = 8, 4

    def spike_chunk():
        st = torch.zeros(Ns)
        st[0] = 100.0  # one dominant sample per chunk
        o = torch.ones(Ns)
        return CollisionStepTerm(step_term=st, std=1e-3 * o, c_over_h=st, kappa=0.5 * o)

    chunks = [spike_chunk() for _ in range(nbatch)]
    joined = CollisionStepTerm.cat(chunks)

    for field in ("step_term", "std", "c_over_h", "kappa"):
        assert getattr(joined, field).shape == (nbatch * Ns,)
        expected = torch.cat([getattr(c, field) for c in chunks])
        assert torch.equal(getattr(joined, field), expected)

    share_one = 100.0 / float(chunks[0].step_term.abs().sum())
    share_joined = float(joined.step_term.abs().max()) / float(joined.step_term.abs().sum())
    assert share_one > 0.99  # single chunk: one draw dominates
    assert share_joined == pytest.approx(share_one / nbatch, rel=1e-9)  # concat cuts it ~1/nbatch


def test_collision_step_term_cat_single_is_identity_and_preserves_none_kappa():
    """A single chunk returns unchanged (byte identity -> accumulate_batchsize=1 is the single-draw
    path), and a None kappa (with_kappa=False collisions) stays None through the concatenation."""
    torch.set_default_dtype(torch.float64)
    o = torch.ones(5)
    term = CollisionStepTerm(step_term=2.0 * o, std=o, c_over_h=2.0 * o, kappa=None)
    assert CollisionStepTerm.cat([term]) is term  # single chunk: exact identity
    pooled = CollisionStepTerm.cat([term, term])
    assert pooled.kappa is None  # None-preserving
    assert pooled.step_term.shape == (10,)
