"""The residual's condition strata: one under-resolved control point must set the exit, not be
averaged away by the converged ones."""

import torch

from beans.conditioning import group_median, group_sum
from beans.ode import PicardConfig

from .conftest import ConstParticle, LinearBath, make_stepper


def _metrics(stepper, r, strata=None, std=1e-9):
    """_residual_metrics on a single species whose residual is exactly `r`."""
    n = r.numel()
    g_target = torch.zeros(n, dtype=r.dtype)
    return stepper._residual_metrics(
        [g_target],
        [torch.ones(n, dtype=r.dtype)],
        [torch.full((n,), std, dtype=r.dtype)],
        [torch.ones(n, dtype=r.dtype)],
        [r],
        strata=strata,
    )


def _stepper():
    toy = ConstParticle(1.0)
    return make_stepper(toy, LinearBath(toy, lam=0.5))


def test_group_median_matches_torch_median_per_stratum():
    torch.manual_seed(0)
    v = torch.randn(97)
    inv = torch.randint(0, 4, (97,))
    got = group_median(v, inv, 4)
    for g in range(4):
        assert got[g] == v[inv == g].median()


def test_group_median_handles_an_even_count_like_torch():
    v = torch.tensor([3.0, 1.0, 4.0, 2.0])
    inv = torch.zeros(4, dtype=torch.long)
    assert group_median(v, inv, 1)[0] == v.median()  # lower middle, not the mean of the two


def test_group_sum_rows_count_each_stratum():
    inv = torch.tensor([0, 0, 0, 1, 1, 2])
    rows = group_sum(torch.ones_like(inv, dtype=torch.float64), inv, 3)
    assert rows.tolist() == [3.0, 2.0, 1.0]


def _fake_strata(inv, n_groups):
    rows = torch.bincount(inv, minlength=n_groups).to(torch.float64)
    return inv, n_groups, rows.tolist(), rows


def test_one_bad_stratum_sets_fres_instead_of_being_averaged_away():
    """The whole point: 3 converged control points and 1 that is not. Pooled, the bad point is
    diluted by 1/n_groups and the step accepts on the others' behalf."""
    stepper = _stepper()
    r = torch.zeros(40, dtype=torch.float64)
    inv = torch.arange(40) // 10  # 4 strata of 10 rows
    r[inv == 2] = 1e-3  # one control point still moving

    _, _, fres_pooled, _ = _metrics(stepper, r)
    _, _, fres_strat, _ = _metrics(stepper, r, _fake_strata(inv, 4))

    assert fres_strat > fres_pooled
    # exactly the bad stratum's own value, and exactly n_groups x the pooled one
    assert fres_strat == 4.0 * fres_pooled


def test_a_uniform_batch_reads_the_same_fres_and_sval_stratified_or_not():
    """No stratum is worse than the mean when every stratum is alike, so the max collapses back.
    redchi2 does NOT: its bar is re-scaled for the max over strata, which is the point of that
    correction, so it is checked separately."""
    stepper = _stepper()
    r = torch.full((40,), 1e-4, dtype=torch.float64)
    inv = torch.arange(40) // 10
    a = _metrics(stepper, r)
    b = _metrics(stepper, r, _fake_strata(inv, 4))
    assert a[1] == b[1] and a[2] == b[2]  # sval (pooled either way), fres


def test_sval_stays_pooled_so_the_plateau_test_still_differences_one_number():
    """It is UNNORMALIZED, so the control point carrying the largest residual already dominates the
    sum -- and it is the only metric the exit reads as a difference across iterates."""
    stepper = _stepper()
    r = torch.zeros(40, dtype=torch.float64)
    inv = torch.arange(40) // 10
    r[inv == 2] = 1e-3
    _, sval, fres, _ = _metrics(stepper, r, _fake_strata(inv, 4))
    assert isinstance(sval, float)
    _, pooled, _, _ = _metrics(stepper, r)
    assert sval == pooled  # a partition of the same rows, reduced the same way


def test_the_noise_floor_bar_holds_its_meaning_as_the_strata_multiply():
    """A max over G per-stratum medians drifts up with G at a FIXED residual, so an uncorrected
    chi2_acc would silently disarm the mc-floor accept on a conditional march."""
    torch.manual_seed(0)
    stepper = _stepper()
    got = []
    for g, k in [(1, 2000), (9, 222), (45, 44)]:
        acc = []
        for trial in range(60):
            torch.manual_seed(trial)
            z = torch.randn(g * k, dtype=torch.float64)  # exactly at the MC noise floor
            inv = torch.arange(g * k) // k
            strata = None if g == 1 else _fake_strata(inv, g)
            acc.append(_metrics(stepper, z * 1e-9, strata, std=1e-9)[0])
        got.append(sum(acc) / len(acc))
    for g, mean in zip([1, 9, 45], got, strict=True):
        assert 0.85 < mean < 1.15, f"G={g} reads redchi2={mean:.3f} at the noise floor"


def test_strata_are_built_on_the_coarsest_affordable_axis_only():
    """A discrete mass axis strata; a continuous one alongside it must not explode into one row per
    stratum -- that is the same key the flux groups on."""
    stepper = _stepper()
    mass = torch.arange(512, dtype=torch.float64).remainder(4).unsqueeze(-1)  # 4 control points
    r_axis = torch.rand(512, 1, dtype=torch.float64)  # continuous: 512 distinct values
    got = stepper._strata(torch.cat([mass, r_axis], dim=-1))
    assert got is not None
    _, n_groups, rows, _ = got
    assert n_groups == 4 and rows == [128.0] * 4


def test_a_nan_residual_is_not_hidden_by_the_stratum_fill():
    """torch.sort puts NaN past the +inf non-member fill, so a naive gather would read a clean
    median off a stratum holding a blown-up row."""
    v = torch.tensor([1.0, 2.0, float("nan"), 4.0, 5.0, 6.0])
    inv = torch.tensor([0, 0, 0, 1, 1, 1])
    got = group_median(v, inv, 2)
    assert got[0].isnan() and got[1] == 5.0


def test_a_single_control_point_is_not_a_stratification():
    stepper = _stepper()
    assert stepper._strata(torch.zeros(64, 1, dtype=torch.float64)) is None
    assert stepper._strata(torch.zeros(64, 0, dtype=torch.float64)) is None


def test_too_few_rows_per_stratum_falls_back_to_pooling():
    """Below _MIN_STRATUM_ROWS the per-stratum median is noisier than the pooling it would fix."""
    stepper = _stepper()
    condition = torch.arange(16, dtype=torch.float64).unsqueeze(-1)  # 16 points, 1 row each
    assert stepper._strata(condition) is None
    thin = torch.arange(256, dtype=torch.float64).remainder(8).unsqueeze(-1)  # 8 points, 32 rows
    assert stepper._strata(thin) is None


def test_cap_commits_relaxes_the_min_iters_collision_guard():
    """min_iters == max_iters is a deadlock while a cap rolls back, and exactly "iterate to the cap"
    once it commits."""
    try:
        PicardConfig(min_iters=8, max_iters=8)
    except ValueError as e:
        assert "cap_commits" in str(e)
    else:
        raise AssertionError("expected the collision guard to fire")
    PicardConfig(min_iters=8, max_iters=8, cap_commits=True)


def test_a_capped_step_is_usable_only_when_cap_commits():
    """A cap exit leaves an ordinary iterate; `usable` is what tells run_march whether to keep it."""
    torch.manual_seed(0)
    toy = ConstParticle(1.0)
    # max_iters=1 with the accepts disarmed: every step exits cap/max-iters
    kw = dict(chi2_acc=None, eta_plateau=None, max_iters=1)
    held = make_stepper(toy, LinearBath(toy, lam=0.5), picard=kw)
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))
    res = held.run_step(0.0, 0.1)
    assert res["flag"] == "cap" and not res["usable"] and not res["converged"]

    torch.manual_seed(0)
    toy = ConstParticle(1.0)
    committed = make_stepper(toy, LinearBath(toy, lam=0.5), picard=dict(kw, cap_commits=True))
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))
    res = committed.run_step(0.0, 0.1)
    assert res["flag"] == "cap" and res["usable"]
