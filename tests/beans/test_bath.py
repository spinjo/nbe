"""beans/bath.py: inner-MC reduction, step term, breakdown, kappa and the per-process allocation."""

import math
import types

import pytest
import torch

from beans.bath import Bath, _largest_remainder
from beans.particle import EquilibriumParticle

from ..conftest import direct_particle
from .conftest import MADNIS_CFG, MockBath, PosLambdaCollision


class _Amp3Collision(PosLambdaCollision):
    amp = 3.0


class _NoisyCollision(PosLambdaCollision):
    """Same mean as PosLambdaCollision, far wider per-sample spread."""

    spread = 30.0

    def get_amplitude(self, p):
        s = p[..., 0, 0]
        return 1.0 + self.spread * (torch.rand_like(s) - 0.5)


def _prepared(ns=6, seed=0):
    torch.manual_seed(seed)  # before the particle: its init draws too
    p = direct_particle()
    p.prepare(torch.zeros(ns, p.condition_dim))
    y1, _ = p.sample(1)
    return p, y1


def _two_proc_bath(particles, noisy=False, madnis=None):
    second = _NoisyCollision if noisy else _Amp3Collision
    return MockBath(particles, madnis=madnis, cls=[PosLambdaCollision, second])


def _commit(bath, var):
    bath._pending_var[0] = torch.tensor(var, dtype=torch.float64)
    bath.commit_allocation()


# --------------------------------------------------------------------------- background / reduction


def test_set_logx_scales_hubble():
    """Massless particle: energy density is x-independent, so H is proportional to 1/x via mP."""
    p = direct_particle(n_dist=5)
    bath = Bath([p], mP=1e10, mass0=1.0)
    condition = torch.zeros(1, 0)
    p.prepare(condition)
    H1 = bath.get_hubble()
    p.set_logx(math.log(2.0))
    p.prepare(condition)
    torch.testing.assert_close(bath.get_hubble(), H1 / 2)


def test_combine_stats_equals_the_pooled_reduction():
    """Folding chunk summaries with _combine_stats reproduces the one-pass mean and M2 exactly."""
    torch.manual_seed(0)
    delta = torch.randn(7, 64) + 2.0
    merged = None
    for chunk in delta.split([10, 30, 1, 23], dim=-1):
        stats = Bath._chunk_stats(chunk)
        merged = stats if merged is None else Bath._combine_stats(merged, stats)
    mean, m2, n = Bath._chunk_stats(delta)
    assert merged[2] == n
    torch.testing.assert_close(merged[0], mean, rtol=1e-13, atol=1e-13)
    torch.testing.assert_close(merged[1], m2, rtol=1e-12, atol=1e-12)


# --------------------------------------------------------------------------- step term / breakdown


def test_sign_and_y2_factor():
    """Lambda=+1, amp>0 gives step_term >= 0, equal to y^2 times the breakdown's net on one draw."""
    p, y1 = _prepared(ns=8)
    bath = MockBath([p], cls=PosLambdaCollision)

    torch.manual_seed(1)
    out = bath.get_collision_step_term(y1, 64)
    torch.manual_seed(1)
    bd, _ = bath.get_collision_breakdown(y1, 64)

    assert (out.step_term >= 0).all() and (out.step_term > 0).any()
    torch.testing.assert_close(out.step_term, y1.reshape(-1) ** 2 * bd.net, rtol=0, atol=0)


def test_accumulate_agrees_with_a_single_chunk():
    """accumulate=K and a single chunk, independent draws of one estimator, agree within 6 sigma."""
    p, y1 = _prepared(ns=8)
    bath = MockBath([p], cls=PosLambdaCollision)

    torch.manual_seed(1)
    one = bath.get_collision_step_term(y1, 128, accumulate=1)
    torch.manual_seed(2)
    many = bath.get_collision_step_term(y1, 128, accumulate=4)

    combined = (one.std**2 + many.std**2).sqrt()
    assert ((one.step_term - many.step_term).abs() < 6 * combined).all()


def test_step_term_is_grad_free():
    """With learnable particle params no output carries an autograd graph (it would pin memory)."""
    p, y1 = _prepared(ns=4)
    bath = MockBath([p], cls=PosLambdaCollision)
    out = bath.get_collision_step_term(y1, 32, accumulate=2)
    for t in (out.step_term, out.std, out.kappa):
        assert not t.requires_grad and t.grad_fn is None


@pytest.mark.parametrize("madnis", [None, MADNIS_CFG], ids=["plain", "flow"])
def test_detailed_balance_at_equilibrium(madnis):
    """Exact equilibrium gives Lambda=0 for any proposal: step term ~ 0 and gain == loss."""
    torch.manual_seed(0)
    p = EquilibriumParticle(mass=1.0, is_boson=False, temperature=1.0, dofs=1)
    bath = MockBath([p], madnis=madnis)
    p.prepare(torch.zeros(8, 0))
    y1, _ = p.sample(1)

    out = bath.get_collision_step_term(y1, 256)
    g_scale = (y1.reshape(-1) ** 2 * p.get_f(y1).reshape(-1)).abs().max()
    assert out.step_term.abs().max() < 1e-6 * g_scale

    bd, _ = bath.get_collision_breakdown(y1, 256)
    assert (bd.gain > 0).all()
    torch.testing.assert_close(bd.gain, bd.loss, rtol=1e-3, atol=0)
    assert bd.net.abs().max() < 1e-3 * bd.gain.max()


@pytest.mark.parametrize("accumulate", [1, 4])
def test_breakdown_per_process_split_sums_to_the_total(accumulate):
    """Per-process net/gain/loss sum to the total, and net == gain - loss on every breakdown."""
    p, y1 = _prepared(seed=3)
    bath = MockBath([p], cls=[PosLambdaCollision, _Amp3Collision])

    torch.manual_seed(11)
    total, per = bath.get_collision_breakdown(y1, 64, accumulate=accumulate)

    assert len(per) == 2  # identical index patterns must still yield two distinct keys
    parts = list(per.values())
    for bd in (total, *parts):
        torch.testing.assert_close(bd.net, bd.gain - bd.loss, rtol=1e-12, atol=1e-300)
    for field in ("net", "gain", "loss"):
        summed = sum(getattr(b, field) for b in parts)
        torch.testing.assert_close(summed, getattr(total, field), rtol=1e-12, atol=1e-300)
    assert parts[1].gain.sum() > parts[0].gain.sum()


def test_get_Lambda_is_rotation_invariant():
    """Lambda depends on |p| and invariants only, so pinning the observed leg to +z is free."""
    p = direct_particle(mass=1.0)
    p.prepare(torch.zeros(4, 0))
    torch.manual_seed(0)
    y1, _ = p.sample(1)
    proc = MockBath([p]).process_list[0]
    torch.manual_seed(3)
    p_lab, _ = proc.sample_phase_space(16, y1=y1)

    g = torch.Generator().manual_seed(7)
    rot, _ = torch.linalg.qr(torch.randn(3, 3, generator=g, dtype=p_lab.dtype))
    rot = rot * torch.linalg.det(rot).sign()  # proper rotation, no parity flip
    turned = p_lab.clone()
    turned[..., 1:] = p_lab[..., 1:] @ rot.T

    for before, after in zip(proc.get_Lambda(p_lab), proc.get_Lambda(turned), strict=True):
        torch.testing.assert_close(before, after, rtol=1e-11, atol=1e-11)


# --------------------------------------------------------------------------- kappa


def test_kappa_affine_identity_boson():
    """step_term(g) = step_term(g0) - kappa*(g - g0) to fp at fixed inner-MC samples."""
    ns, nsamples, seed = 6, 400, 12345

    # A + B -> B + B observed on A: a shift of A changes only f1
    pA, pB = direct_particle(), direct_particle()
    bath = MockBath([pA, pB], idxs_in=(0, 1), idxs_out=(1, 1))
    condition = torch.zeros(ns, pA.condition_dim)
    for p in (pA, pB):
        p.prepare(condition)
    y1 = torch.linspace(0.3, 3.0, ns)

    # H depends on A's energy density, an off-diagonal Picard carries rather than kappa
    H_fixed = bath.get_hubble().detach().clone()
    bath.get_hubble = lambda: H_fixed

    torch.manual_seed(seed)
    live0 = bath.get_collision_step_term(y1, nsamples, ip=0)
    g0 = pA.fit_quantity(condition, y1).reshape(-1).detach()

    gp = pA.net.generator_params
    gp.data.copy_(pA.generator.mixture.shift_log_norm(gp.data, 1e-3))
    pA.prepare(condition)
    g1 = pA.fit_quantity(condition, y1).reshape(-1).detach()

    torch.manual_seed(seed)
    live1 = bath.get_collision_step_term(y1, nsamples, ip=0)

    assert (live0.kappa > 0).all()  # boson near equilibrium: loss > gain
    assert (g1 - g0).abs().max() > 0
    pred = live0.step_term - live0.kappa * (g1 - g0)
    torch.testing.assert_close(live1.step_term, pred, rtol=1e-9, atol=1e-12)


# --------------------------------------------------------------------------- allocation


def test_largest_remainder_spends_the_budget_exactly():
    """Whatever the shares, the integer counts sum to the total budget."""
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


def test_allocation_counts_before_any_commit():
    """One process takes all; two split evenly, exactly once 2 each fit, else rounded up to 2."""
    p, _ = _prepared()
    assert MockBath([p])._allocation_counts(0, 250) == [250]

    two = _two_proc_bath([p])
    assert two._allocation_counts(0, 1000) == [500, 500]
    for n in (1, 3, 4):
        assert two._allocation_counts(0, n) == [2, 2]
    for n in range(4, 40):
        counts = two._allocation_counts(0, n)
        assert sum(counts) == n and min(counts) >= 2


def test_allocation_follows_the_last_committed_sigma():
    """N_i scales with sigma_i, not the variance, and reads the last commit outright."""
    p, _ = _prepared()
    bath = _two_proc_bath([p])

    _commit(bath, [1.0, 100.0])
    assert bath._allocation_counts(0, 1000) == [91, 909]
    assert bath._allocation_counts(0, 1000, uniform=True) == [500, 500]

    _commit(bath, [100.0, 1.0])
    assert bath._allocation_counts(0, 1000) == [909, 91]


def test_allocation_frozen_until_commit():
    """Every Picard iterate and retry draws the same counts; only a commit folds new sigma in."""
    p, y1 = _prepared()
    bath = _two_proc_bath([p], noisy=True)

    torch.manual_seed(1)
    bath.get_collision_step_term(y1, 400)
    first = bath._allocation_counts(0, 400)
    bath.get_collision_step_term(y1, 400)
    assert bath._allocation_counts(0, 400) == first == [200, 200]
    assert 0 in bath._pending_var

    bath.commit_allocation()
    assert not bath._pending_var
    after = bath._allocation_counts(0, 400)
    assert after != first and sum(after) == 400
    assert after[1] > after[0]


def test_diagnostic_draw_stays_off_the_solve_path():
    """A breakdown feeds neither the allocator nor the flow trainers; a step term feeds both."""
    p, y1 = _prepared()
    bath = _two_proc_bath([p], noisy=True, madnis=MADNIS_CFG)

    bath.get_collision_breakdown(y1, 400)
    assert not bath._pending_var
    assert all(proc.madnis.stash is None for proc in bath.process_list)

    bath.get_collision_step_term(y1, 400)
    assert 0 in bath._pending_var
    assert all(proc.madnis.stash is not None for proc in bath.process_list)


def test_a_priced_out_process_still_reports_a_finite_std():
    """The min-2 clamp keeps a priced-out process's correction=1 variance finite end to end."""
    p, y1 = _prepared()
    bath = _two_proc_bath([p], noisy=True)
    _commit(bath, [1e-30, 1.0])

    assert bath._allocation_counts(0, 400) == [2, 400]
    torch.manual_seed(5)
    out = bath.get_collision_step_term(y1, 400)
    assert torch.isfinite(out.std).all() and (out.std > 0).all()
    assert torch.isfinite(bath._pending_var[0]).all()


def test_a_blown_up_step_does_not_poison_the_allocation():
    """A non-finite variance keeps the previous split rather than crash the next integerization."""
    p, _ = _prepared()
    bath = _two_proc_bath([p])
    _commit(bath, [1.0, 4.0])
    good = list(bath._shares[0])

    _commit(bath, [float("nan"), float("inf")])
    assert bath._shares[0] == good
    assert sum(bath._allocation_counts(0, 400)) == 400


def test_a_clock_sets_hubble_per_row():
    """With a clock, H is the clock's H(logx) on every row, whatever the species carry."""
    p = direct_particle(n_dist=5)
    clock = types.SimpleNamespace(hubble=lambda logx: 3.0 + logx)
    bath = Bath([p], clock=clock)
    p.set_logx(0.5)
    p.prepare(torch.zeros(4, 0))
    torch.testing.assert_close(bath.get_hubble(), torch.full((4, 1, 1), 3.5))
