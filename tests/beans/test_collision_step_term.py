"""Bath.get_collision_step_term: per-outer-sample step term y_s^2*(C/H) + MC std."""

import math

import torch

from beans.bath import Bath, CollisionTerm, _largest_remainder
from beans.particle import EquilibriumParticle, LearnedParticle, tilt_weight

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
        super().__init__(particles, mP=1e10, mass0=1.0)
        proc = collision_cls(idxs_in=(0, 0), idxs_out=(0, 0), particles=particles)
        self.process_list = [proc]
        self.process_list_by_particle = {0: [proc]}


def _learned_particle(mass=0.0, is_boson=True, n_dist=8):
    return LearnedParticle(
        condition_dim=0,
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
    p.prepare(torch.zeros(ns, p.condition_dim))  # B = Ns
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
    p.prepare(torch.zeros(ns, p.condition_dim))
    y1, _ = p.sample(1)

    out = bath.get_collision_step_term(y1, nsamples)

    assert (out.c_over_h >= 0).all()
    assert (out.c_over_h > 0).any()  # non-trivial
    torch.testing.assert_close(out.step_term, y1.reshape(-1) ** 2 * out.c_over_h, rtol=0, atol=0)


def _reducer(tiny=1e-300, eps=1e-30):
    """A Bath that can only reduce: _reduce_mc reads nothing but tiny/eps, so skip __init__."""
    bath = Bath.__new__(Bath)
    bath.tiny, bath.eps = tiny, eps
    return bath


def test_reduce_mc_stable_for_large_mean():
    """_reduce_mc's two-pass variance stays exact for a large-mean estimator; the naive one-pass form
    s2 - s1^2/n cancels catastrophically here. The accumulate>1 path reduces the full list this way."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    delta = 1e6 + 1e-2 * torch.randn(5, 400)  # huge mean, tiny spread -> stresses cancellation
    n = delta.shape[-1]

    _, std_two = _reducer()._reduce_mc(delta)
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
    reducer = _reducer()
    Ns, n, K = 4, 128, 25
    small = torch.randn(Ns, n) + 2.0
    _, std1 = reducer._reduce_mc(small)
    big = torch.randn(Ns, n * K) + 2.0  # K x more samples
    _, stdK = reducer._reduce_mc(big)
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
    p.prepare(torch.zeros(ns, p.condition_dim))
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
    p.prepare(torch.zeros(6, p.condition_dim))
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
    p.prepare(torch.zeros(4, p.condition_dim))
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
    p.prepare(torch.zeros(ns, p.condition_dim))  # B = Ns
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
        super().__init__(particles, mP=1e10, mass0=1.0)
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
    p.prepare(torch.zeros(ns, p.condition_dim))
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
    p.prepare(torch.zeros(ns, p.condition_dim))
    torch.manual_seed(5)
    y1, _ = p.sample(1)

    total, per = bath.get_collision_breakdown(y1, nsamples, accumulate=K, by_process=True)
    assert len(per) == 2
    for bd in (total, *per.values()):
        for t in (bd.gain, bd.loss, bd.net, bd.gain_std, bd.loss_std, bd.net_std):
            assert t.shape == (ns,) and torch.isfinite(t).all()
    summed = sum(b.net for b in per.values())
    torch.testing.assert_close(summed, total.net, rtol=1e-12, atol=1e-300)


# --- per-process inner-MC budget allocation ---------------------------------------------------


class _NoisyCollision(_PosLambdaCollision):
    """Same mean as _PosLambdaCollision, far wider per-sample spread: the process the allocator
    should be buying samples for."""

    spread = 30.0

    def get_amplitude(self, p):
        s = p[..., 0, 0]
        return 1.0 + self.spread * (torch.rand_like(s) - 0.5), torch.zeros_like(s)


def _two_proc_bath(particles, dynamic=True, noisy=False):
    bath = Bath(particles, mP=1e10, mass0=1.0, allocate_dynamic=dynamic)
    p1 = _PosLambdaCollision(idxs_in=(0, 0), idxs_out=(0, 0), particles=particles)
    cls = _NoisyCollision if noisy else _Amp3Collision
    p2 = cls(idxs_in=(0, 0), idxs_out=(0, 0), particles=particles)
    bath.process_list = [p1, p2]
    bath.process_list_by_particle = {0: [p1, p2]}
    return bath


def _prepared(ns=6, seed=0):
    torch.manual_seed(seed)  # before the particle: its init draws too, so this pins the whole setup
    p = _learned_particle()
    p.prepare(torch.zeros(ns, p.condition_dim))
    y1, _ = p.sample(1)
    return p, y1


def test_largest_remainder_spends_the_budget_exactly():
    """`nsamples` means TOTAL, and that rests entirely on this: whatever the shares, the counts sum
    to it. Plain rounding would drift the budget by up to P/2 samples on every step."""
    for procs in range(2, 8):
        spreads = (
            [1.0] * procs,
            [1.0] + [1e-9] * (procs - 1),
            [float(i + 1) for i in range(procs)],
        )
        for raw in spreads:
            shares = [x / sum(raw) for x in raw]
            for total in (3, 10, 250, 999, 4000):
                counts = _largest_remainder(shares, total)
                assert sum(counts) == total and min(counts) >= 0


def test_allocation_counts_sum_and_single_process():
    """The counts always spend the whole budget; one process takes all of it (so a single-process
    bath is untouched by the whole mechanism)."""
    torch.set_default_dtype(torch.float64)
    p, _ = _prepared()

    one = _MockBath([p])
    assert one._allocation_counts(0, 250) == [250]

    two = _two_proc_bath([p])
    for n in (250, 999, 4000):
        counts = two._allocation_counts(0, n)
        assert sum(counts) == n and len(counts) == 2
    assert two._allocation_counts(0, 1000) == [500, 500]  # no committed sigma yet -> even


def test_allocation_follows_sigma():
    """N_i ~ sigma_i, NOT ~ variance."""
    torch.set_default_dtype(torch.float64)
    p, _ = _prepared()
    bath = _two_proc_bath([p])
    bath._alloc_var[0] = [1.0, 100.0]  # sigma ratio 1:10

    counts = bath._allocation_counts(0, 1000)
    assert sum(counts) == 1000
    assert counts == [91, 909]  # 1/11 and 10/11
    assert bath._allocation_counts(0, 1000, uniform=True) == [500, 500]

    even = _two_proc_bath([p], dynamic=False)
    even._alloc_var[0] = [1.0, 100.0]
    assert even._allocation_counts(0, 1000) == [500, 500]  # off -> sigma ignored entirely


def test_allocation_never_starves_a_process():
    """Below 2 samples a process has no defined variance, so the split could never buy it back."""
    torch.set_default_dtype(torch.float64)
    p, _ = _prepared()
    bath = _two_proc_bath([p])
    bath._alloc_var[0] = [1e-12, 1.0]

    counts = bath._allocation_counts(0, 400)
    assert min(counts) == 2 and sum(counts) == 402  # rounded up, overspends by the deficit


def test_allocation_frozen_until_commit():
    """Every Picard iterate and every retry of a step must draw the SAME counts: only a committed
    step folds new sigma in."""
    torch.set_default_dtype(torch.float64)
    p, y1 = _prepared()
    bath = _two_proc_bath([p], noisy=True)

    torch.manual_seed(1)
    bath.get_collision_step_term(y1, 400)
    first = bath._allocation_counts(0, 400)
    bath.get_collision_step_term(y1, 400)  # another iterate of the same step
    assert bath._allocation_counts(0, 400) == first == [200, 200]
    assert 0 in bath._alloc_pending

    bath.commit_allocation()
    assert not bath._alloc_pending
    after = bath._allocation_counts(0, 400)
    assert after != first and sum(after) == 400
    assert after[1] > after[0]  # the noisy process is the one worth buying


def test_diagnostic_draw_stays_out_of_the_allocator():
    """A shadow redraw / breakdown is off the solve path and must not steer the split."""
    torch.set_default_dtype(torch.float64)
    p, y1 = _prepared()
    bath = _two_proc_bath([p], noisy=True)

    bath.get_collision_step_term(y1, 400, for_training=False)
    bath.get_collision_breakdown(y1, 400, by_process=True)
    assert not bath._alloc_pending


def test_commit_replaces_the_variance_instead_of_averaging_it():
    """The split reads the LAST committed step outright -- no running average. A second commit with
    a reversed sigma ratio reverses the split; a smoothed one would sit near the even [500, 500]."""
    torch.set_default_dtype(torch.float64)
    p, _ = _prepared()
    bath = _two_proc_bath([p])

    bath._alloc_pending[0] = torch.tensor([1.0, 100.0])  # sigma 1:10
    bath.commit_allocation()
    assert bath._allocation_counts(0, 1000) == [91, 909]

    bath._alloc_pending[0] = torch.tensor([100.0, 1.0])  # reversed, one step later
    bath.commit_allocation()
    assert bath._allocation_counts(0, 1000) == [909, 91]


def test_a_priced_out_process_still_reports_a_finite_std():
    """What the min-2 clamp actually buys, end to end: at one sample torch's correction=1 variance
    is NaN, which would propagate into the step term's std and the next step's own measurement."""
    torch.set_default_dtype(torch.float64)
    p, y1 = _prepared()
    bath = _two_proc_bath([p], noisy=True)
    bath._alloc_var[0] = [1e-30, 1.0]  # the first process is priced out entirely

    assert bath._allocation_counts(0, 400) == [2, 400]
    torch.manual_seed(5)
    out = bath.get_collision_step_term(y1, 400)
    assert torch.isfinite(out.std).all() and (out.std > 0).all()
    assert torch.isfinite(bath._alloc_pending[0]).all()  # ... so the split can buy it back


def _total_variance(var, counts):
    # the processes are drawn independently, so their variances add: sum_i v_i/n_i
    return sum(v / n for v, n in zip(var, counts, strict=True))


def test_allocation_minimizes_the_total_variance():
    """The point of the exercise: N_i ~ sigma_i minimizes sum_i v_i/n_i at a fixed total budget.

    Checked against the even split AND against a brute-force scan of every integer split. Not
    against a measured std: that is a sample sem of a heavy-tailed determinant, so at the starved
    process's small n_i a single tail hit swamps it and the meter reads the tail, not the split."""
    torch.set_default_dtype(torch.float64)
    p, _ = _prepared()
    bath = _two_proc_bath([p])
    total = 400

    for var in ([1.0, 100.0], [3.0, 7.0], [1.0, 1.0], [0.5, 900.0]):
        bath._alloc_var[0] = var
        counts = bath._allocation_counts(0, total)
        best = min((_total_variance(var, [a, total - a]), a) for a in range(2, total - 1))[0]
        assert _total_variance(var, counts) <= _total_variance(var, [total // 2] * 2)
        assert _total_variance(var, counts) <= 1.001 * best  # integerization is the only slack


def test_allocation_report():
    """The report describes the LAST draw: count + committed sigma per process."""
    torch.set_default_dtype(torch.float64)
    p, y1 = _prepared()
    bath = _two_proc_bath([p], noisy=True)
    torch.manual_seed(3)
    bath.get_collision_step_term(y1, 400)
    bath.commit_allocation()

    report = bath.allocation_report()
    assert set(report) == set(bath.process_keys())
    counts, sigmas = zip(*report.values(), strict=True)
    assert sum(counts) == 400 and all(s > 0 for s in sigmas)


def test_uniform_split_replays_the_old_summed_grid_draw():
    """The reduction changed: the per-sample grids of the processes used to be ADDED and reduced
    once; now each process is reduced on its own and the variances add. Same draw (same RNG order,
    same counts), the same MEAN to round-off, and a std that agrees to MC accuracy -- so a rescaled
    config at allocate_dynamic=false reproduces the old run, not merely something like it."""
    torch.set_default_dtype(torch.float64)
    per_proc = 200
    p, y1 = _prepared(seed=4)
    bath = _two_proc_bath([p], dynamic=False)
    y1c = y1.reshape(-1, 1)
    E1, H = p.get_energy(y1c), bath.get_hubble().reshape(-1, 1)

    ratios = []
    for seed in range(8):
        torch.manual_seed(seed)
        new = bath.get_collision_step_term(y1, 2 * per_proc)

        torch.manual_seed(seed)  # replay the identical draw and reduce it the OLD way
        grid = 0.0
        for proc in bath.process_list:
            proc.collision_contribution(
                per_proc, y1=y1c, breakdown=False, with_kappa=True, for_training=True
            )
            grid = grid + proc.results["integrand"]
        old_mean, old_std = bath._reduce_mc(grid / (2 * E1) / H)

        torch.testing.assert_close(new.c_over_h, old_mean, rtol=1e-12, atol=0.0)
        weight = tilt_weight(y1.reshape(-1) ** 2, E1.reshape(-1), p.g_power)
        ratios.append(float(((new.std / weight).mean() / old_std.mean()).detach()))

    # averaged over draws the two estimators agree; a mistake like adding the standard errors
    # instead of the variances would sit at ~sqrt(2) or 2
    assert abs(sum(ratios) / len(ratios) - 1.0) < 0.05


def test_a_budget_too_small_to_split_is_rounded_up():
    """`nsamples` is the TOTAL now, so a budget that used to be per-process can be too small to
    cover the split. Round up to the 2 samples a variance needs rather than handing madspace a 0."""
    torch.set_default_dtype(torch.float64)
    p, _ = _prepared()
    bath = _two_proc_bath([p])

    assert bath._allocation_counts(0, 4) == [2, 2]  # exactly affordable
    assert bath._allocation_counts(0, 3) == [2, 2]  # rounded up, spends 4
    assert bath._allocation_counts(0, 1) == [2, 2]

    # an even split that CAN seat everyone spends exactly the budget
    for n in range(4, 40):
        counts = bath._allocation_counts(0, n)
        assert sum(counts) == n and min(counts) >= 2


def test_a_blown_up_step_does_not_poison_the_allocation():
    """A non-finite variance must not reach the split: it would crash the NEXT step's
    integerization, a long way from the step that actually broke."""
    torch.set_default_dtype(torch.float64)
    p, y1 = _prepared()
    bath = _two_proc_bath([p], noisy=True)
    torch.manual_seed(1)
    bath.get_collision_step_term(y1, 400)
    bath.commit_allocation()
    good = list(bath._alloc_var[0])

    bath._alloc_pending[0] = torch.tensor([float("nan"), float("inf")])
    bath.commit_allocation()
    assert bath._alloc_var[0] == good  # untouched, and the split still integerizes
    assert sum(bath._allocation_counts(0, 400)) >= 400
