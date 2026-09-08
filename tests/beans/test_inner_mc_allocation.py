"""Per-process inner-MC budget allocation: _largest_remainder, _allocation_counts, commit."""

import torch

from beans.bath import _largest_remainder
from beans.particle import tilt_weight

from ..conftest import direct_particle
from .conftest import MockBath, PosLambdaCollision


class _Amp3Collision(PosLambdaCollision):
    amp = 3.0


class _NoisyCollision(PosLambdaCollision):
    """Same mean as PosLambdaCollision, far wider per-sample spread: the process the allocator
    should buy samples for."""

    spread = 30.0

    def get_amplitude(self, p):
        s = p[..., 0, 0]
        return 1.0 + self.spread * (torch.rand_like(s) - 0.5)


def _two_proc_bath(particles, dynamic=True, noisy=False):
    second = _NoisyCollision if noisy else _Amp3Collision
    return MockBath(particles, cls=[PosLambdaCollision, second], allocate_dynamic=dynamic)


def _prepared(ns=6, seed=0):
    torch.manual_seed(seed)  # before the particle: its init draws too, so this pins the whole setup
    p = direct_particle()
    p.prepare(torch.zeros(ns, p.condition_dim))
    y1, _ = p.sample(1)
    return p, y1


def test_largest_remainder_spends_the_budget_exactly():
    """nsamples is the total budget, and that rests entirely on this: whatever the shares, the
    counts sum to it. Plain rounding would drift the budget by up to P/2 samples on every step."""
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
    p, _ = _prepared()

    one = MockBath([p])
    assert one._allocation_counts(0, 250) == [250]

    two = _two_proc_bath([p])
    for n in (250, 999, 4000):
        counts = two._allocation_counts(0, n)
        assert sum(counts) == n and len(counts) == 2
    assert two._allocation_counts(0, 1000) == [500, 500]  # no committed sigma yet -> even


def test_allocation_follows_sigma():
    """N_i scales with sigma_i, not with the variance."""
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
    p, _ = _prepared()
    bath = _two_proc_bath([p])
    bath._alloc_var[0] = [1e-12, 1.0]

    counts = bath._allocation_counts(0, 400)
    assert min(counts) == 2 and sum(counts) == 402  # rounded up, overspends by the deficit


def test_allocation_frozen_until_commit():
    """Every Picard iterate and every retry of a step must draw the same counts: only a committed
    step folds new sigma in."""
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
    p, y1 = _prepared()
    bath = _two_proc_bath([p], noisy=True)

    bath.get_collision_step_term(y1, 400, for_training=False)
    bath.get_collision_breakdown(y1, 400)
    assert not bath._alloc_pending


def test_commit_replaces_the_variance_instead_of_averaging_it():
    """The split reads the last committed step outright, with no running average. A second commit
    with a reversed sigma ratio reverses the split; a smoothed one would sit near the even split."""
    p, _ = _prepared()
    bath = _two_proc_bath([p])

    bath._alloc_pending[0] = torch.tensor([1.0, 100.0])  # sigma 1:10
    bath.commit_allocation()
    assert bath._allocation_counts(0, 1000) == [91, 909]

    bath._alloc_pending[0] = torch.tensor([100.0, 1.0])  # reversed, one step later
    bath.commit_allocation()
    assert bath._allocation_counts(0, 1000) == [909, 91]


def test_a_priced_out_process_still_reports_a_finite_std():
    """What the min-2 clamp buys, end to end: at one sample torch's correction=1 variance is NaN,
    which would propagate into the step term's std and the next step's own measurement."""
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
    """N_i proportional to sigma_i minimizes sum_i v_i/n_i at a fixed total budget, checked against
    the even split and against a brute-force scan of every integer split."""
    p, _ = _prepared()
    bath = _two_proc_bath([p])
    total = 400

    for var in ([1.0, 100.0], [3.0, 7.0], [1.0, 1.0], [0.5, 900.0]):
        bath._alloc_var[0] = var
        counts = bath._allocation_counts(0, total)
        best = min((_total_variance(var, [a, total - a]), a) for a in range(2, total - 1))[0]
        assert _total_variance(var, counts) <= _total_variance(var, [total // 2] * 2)
        assert _total_variance(var, counts) <= 1.001 * best  # integerization is the only slack


def test_uniform_split_replays_the_summed_grid_draw():
    """Reducing each process on its own and adding the variances reproduces the summed-per-sample-
    grid reduction: same draw, the same mean to round-off, and a std that agrees to MC accuracy."""
    per_proc = 200
    p, y1 = _prepared(seed=4)
    bath = _two_proc_bath([p], dynamic=False)
    y1c = y1.reshape(-1, 1)
    E1, H = p.get_energy(y1c), bath.get_hubble().reshape(-1, 1)

    ratios = []
    for seed in range(8):
        torch.manual_seed(seed)
        new = bath.get_collision_step_term(y1, 2 * per_proc)

        torch.manual_seed(seed)  # replay the identical draw and reduce it the summed-grid way
        grid = 0.0
        for proc in bath.process_list:
            proc.collision_contribution(
                per_proc, y1=y1c, breakdown=False, with_kappa=True, for_training=True
            )
            grid = grid + proc.results["integrand"]
        old_mean, old_std = bath._reduce_mc_stats(*bath._chunk_stats(grid / (2 * E1) / H))

        torch.testing.assert_close(new.c_over_h, old_mean, rtol=1e-12, atol=0.0)
        weight = tilt_weight(y1.reshape(-1) ** 2, E1.reshape(-1), p.g_power)
        ratios.append(float(((new.std / weight).mean() / old_std.mean()).detach()))

    # averaged over draws the two estimators agree; adding the standard errors instead of the
    # variances would sit at ~sqrt(2) or 2
    assert abs(sum(ratios) / len(ratios) - 1.0) < 0.05


def test_a_budget_too_small_to_split_is_rounded_up():
    """nsamples is the total, so a budget that would once have been per-process can be too small to
    cover the split. Round up to the 2 samples a variance needs rather than handing madspace a 0."""
    p, _ = _prepared()
    bath = _two_proc_bath([p])

    assert bath._allocation_counts(0, 4) == [2, 2]  # exactly affordable
    assert bath._allocation_counts(0, 3) == [2, 2]  # rounded up, spends 4
    assert bath._allocation_counts(0, 1) == [2, 2]

    # an even split that can seat everyone spends exactly the budget
    for n in range(4, 40):
        counts = bath._allocation_counts(0, n)
        assert sum(counts) == n and min(counts) >= 2


def test_a_blown_up_step_does_not_poison_the_allocation():
    """A non-finite variance must not reach the split: it would crash the next step's
    integerization, a long way from the step that actually broke."""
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
