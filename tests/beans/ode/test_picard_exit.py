"""The Picard exit: the plateau/expressivity floor, inner_tol, res_acc, and the divergence gates."""

import math

import pytest
import torch

from beans.ode import BDF2, ODEStepper, PicardConfig

from .conftest import ConstParticle, LinearBath, RelapseBath, SplitBath, make_stepper


def test_plateau_accepts_at_expressivity_floor():
    """A per-sample alternating drift a constant model cannot fit: the solve converges to a plateau
    ABOVE the MC floor (expressivity-limited) -> accept as healthy, NOT reject."""
    torch.manual_seed(0)
    toy = ConstParticle(0.3)
    stepper = make_stepper(toy, SplitBath(a=1.0, std=1e-2), picard=dict(plateau_patience=3))
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))

    res = stepper.run_step(0.0, 0.1)
    assert res["flag"] == "healthy" and res["converged"]
    assert (
        stepper.tel._spic.get("redchi2", [])[-1] > stepper.picard.chi2_acc
    )  # plateaued above the MC noise floor (expressivity-limited)
    assert res["iters"] >= 2  # descended, then plateaued for `patience` iters


def test_inner_tol_stops_the_solve_at_a_fraction_of_the_embedded_error():
    """inner_tol couples the inner solve to the scheme's OWN embedded error: accept once
    sqrt(fres) <= inner_tol*err. Both sides go through the same _conv_scale band, so the criterion is
    the scale-free ratio "solve residual / predictor error". Off by default; a ratio the solve cannot
    reach never fires (mc-floor still governs), so it can only ever exit EARLIER; and on a self-start
    rung, where there is no embedded estimate at all, it is simply inactive."""

    def run(**kw):
        torch.manual_seed(0)
        toy = ConstParticle(1.0)
        # contracts ~10x per Picard iterate, std=1e-9 << the atol+rtol|g| band
        stepper = make_stepper(
            toy,
            LinearBath(toy, lam=0.5),
            scheme=BDF2(),
            picard=dict(max_iters=20, plateau_patience=3, **kw),
        )
        toy.set_logx(0.0)
        toy.prepare(torch.zeros(1, 0).expand(8, -1))
        r1 = stepper.run_step(0.0, 0.1)  # self-start rung: err is None
        r2 = stepper.run_step(0.1, 0.2, old_solutions=[r1["solution_carry"]], dlogx_prevs=[0.1])
        return r1, r2

    (b1, b2) = run()
    assert b1["err"] is None and b2["err"] is not None
    assert b2["reason"] == "mc-floor"  # off by default: solves down to the noise
    assert math.sqrt(b2["fres"]) < 1e-3 * b2["err"]  # ... decades below the committed error

    for inner_tol in (0.1, 0.01):
        r1, r2 = run(inner_tol=inner_tol)
        # no embedded estimate on the self-start rung -> the criterion cannot have fired there
        assert r1["reason"] != "tol-conv"
        assert r2["flag"] == "healthy" and r2["converged"] and r2["reason"] == "tol-conv"
        assert r2["iters"] < b2["iters"]
        assert math.sqrt(r2["fres"]) <= inner_tol * r2["err"]  # inside the ratio it was asked for

    assert run(inner_tol=0.1)[1]["iters"] < run(inner_tol=0.01)[1]["iters"]  # monotone
    # unreachable ratio -> never fires, mc-floor governs exactly as with inner_tol off
    assert run(inner_tol=1e-12)[1]["iters"] == b2["iters"]


def test_inner_tol_never_accepts_before_a_gn_step():
    """The FREEZE guard. A wide-open inner_tol still has to spend one applied GN step: at iteration 0
    the residual measures the WARM START, not a solve, and a march whose whole per-step motion sits
    inside the error band would otherwise never update theta at all -- measured, phi4_1 froze 27/27
    steps under the absolute form, reporting a perfect n/n0 because nothing moved. `min_iters` can
    raise the floor but never lower it."""

    def run(**kw):
        torch.manual_seed(0)
        toy = ConstParticle(1.0)
        stepper = make_stepper(
            toy, LinearBath(toy, lam=0.5), scheme=BDF2(), picard=dict(inner_tol=1e6, **kw)
        )
        toy.set_logx(0.0)
        toy.prepare(torch.zeros(1, 0).expand(8, -1))
        r1 = stepper.run_step(0.0, 0.1)
        return stepper.run_step(0.1, 0.2, old_solutions=[r1["solution_carry"]], dlogx_prevs=[0.1])

    res = run()
    assert res["converged"] and res["reason"] == "tol-conv"
    assert res["iters"] == 2  # one applied GN step, then the exit test -- never 1
    assert run(min_iters=3)["iters"] >= 4  # min_iters raises the floor


def test_res_acc_accepts_at_an_absolute_residual_bar():
    """res_acc is the same exit against a FIXED bar in the error band, for the regime where err is
    floored by the committed fits' own residual and inner_tol therefore cannot fire. It still needs
    one applied GN step, and armed together with inner_tol the looser bar wins."""

    def run(**kw):
        torch.manual_seed(0)
        toy = ConstParticle(1.0)
        stepper = make_stepper(
            toy,
            LinearBath(toy, lam=0.5),
            scheme=BDF2(),
            picard=dict(max_iters=20, plateau_patience=3, **kw),
        )
        toy.set_logx(0.0)
        toy.prepare(torch.zeros(1, 0).expand(8, -1))
        r1 = stepper.run_step(0.0, 0.1)
        return r1, stepper.run_step(
            0.1, 0.2, old_solutions=[r1["solution_carry"]], dlogx_prevs=[0.1]
        )

    base = run()[1]
    for res_acc in (1e-2, 1e-4):
        r1, r2 = run(res_acc=res_acc)
        assert r2["flag"] == "healthy" and r2["converged"] and r2["reason"] == "res-conv"
        assert math.sqrt(r2["fres"]) <= res_acc and r2["iters"] < base["iters"]
    assert run(res_acc=1e-2)[1]["iters"] <= run(res_acc=1e-4)[1]["iters"]
    # unlike inner_tol it fires on the self-start rung too, where there is no embedded estimate
    assert run(res_acc=1e-2)[0]["reason"] == "res-conv"
    # never before an applied GN step, however wide the bar
    assert run(res_acc=1e9)[1]["iters"] == 2
    # armed together: the absolute bar carries an err-relative ratio the solve cannot reach
    assert run(res_acc=1e-2, inner_tol=1e-12)[1]["reason"] == "res-conv"


def test_the_noise_conditioned_accepts_disarm_leaving_the_residual_bar():
    """chi2_acc/eta_plateau = None removes both criteria that condition on a noise realization, so a
    pure residual-bar policy (res_acc + max-iters) governs the loop on its own."""

    def run(**kw):
        torch.manual_seed(0)
        toy = ConstParticle(1.0)
        stepper = make_stepper(
            toy, LinearBath(toy, lam=0.5), scheme=BDF2(), picard=dict(max_iters=12, **kw)
        )
        toy.set_logx(0.0)
        toy.prepare(torch.zeros(1, 0).expand(8, -1))
        return stepper.run_step(0.0, 0.1)

    disarmed = dict(chi2_acc=None, eta_plateau=None)
    assert run(**disarmed)["reason"] == "max-iters"  # nothing left to accept on
    pure = run(res_acc=1e-3, **disarmed)
    assert pure["converged"] and pure["reason"] == "res-conv"
    assert math.sqrt(pure["fres"]) <= 1e-3


def test_picard_config_rejects_an_iterate_floor_above_its_cap():
    """min_iters >= max_iters would exit every step cap/max-iters, so the march could not advance."""
    with pytest.raises(ValueError, match="collides with max_iters"):
        PicardConfig(max_iters=30, min_iters=30)
    with pytest.raises(ValueError, match="exceeds max_iters"):
        PicardConfig(max_iters=30, fixed_iters=31)
    PicardConfig(max_iters=30, min_iters=29, fixed_iters=30)


def test_picard_config_rejects_an_inert_conv_patience():
    """conv_patience counts iterates inside the inner_tol/res_acc bar; with neither armed the
    counter never leaves 0, so an arm that raised it and reported a null measured nothing."""
    with pytest.raises(ValueError, match="conv_patience=3 is inert"):
        PicardConfig(conv_patience=3)
    PicardConfig(conv_patience=3, inner_tol=0.1)
    PicardConfig(conv_patience=3, res_acc=1e-3)
    PicardConfig(conv_patience=1)  # the default is inert too, but says nothing and asks for nothing


def test_windowed_plateau_lets_steady_slow_descent_continue():
    """The exit-plateau criterion is windowed: a steady descent that improves the solve loss by less
    than eta_plateau EACH iteration but clears it CUMULATIVELY over `patience` iterations is NOT a
    plateau. A genuinely flat loss still plateaus."""
    patience, eta = 3, 0.05
    # 4%/iter descent: each step < 5%, but 1-(0.96**3) ~ 11.5% over the window -> keep going
    steady = [1.0 * 0.96**k for k in range(patience + 1)]
    assert not ODEStepper._windowed_plateau(steady, patience, eta)
    # 1%/iter: ~3% over the window < 5% -> plateau
    flat = [1.0 * 0.99**k for k in range(patience + 1)]
    assert ODEStepper._windowed_plateau(flat, patience, eta)
    # not enough history yet -> never a plateau
    assert not ODEStepper._windowed_plateau(steady[:patience], patience, eta)


def test_diverging_step_rejected():
    """A non-contractive implicit map (dlogx*lambda = 4 > 1) makes the Picard solve blow up -> stall.
    A GENUINE divergence sits outside the tolerance band (fres > div_fres), so that half of the test
    does not rescue it.

    This branch is NOT deletable, which is why it is still here: _windowed_plateau's test is
    one-sided (a GROWING solve loss trivially "improved by less than eta_plateau"), so without the
    divergence reject this very case exits `healthy`/plateau instead of rejecting."""
    torch.manual_seed(0)
    toy = ConstParticle(1.0)
    stepper = make_stepper(
        toy, LinearBath(toy, lam=40.0), picard=dict(max_iters=10, div_factor=5.0)
    )
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))

    res = stepper.run_step(0.0, 0.1)  # dlogx*lambda = 0.1*40 = 4 -> diverges
    assert res["flag"] == "stall" and not res["converged"]
    assert res["reason"] == "diverged"
    assert res["fres"] > stepper.picard.div_fres  # outside the tolerance band -> a real divergence


def test_solve_loss_spike_at_a_warm_start_still_accepts():
    """The counter-case the deleted divergence branch needed its fres floor for: a near-fixed-point
    warm start plus a resolved step-term jump spikes the Fisher solve loss by orders of magnitude
    while the residual stays far below the tolerance band. That must converge and accept -- a growth
    test on sval alone would have rejected it."""
    torch.manual_seed(0)
    # large g so sc ~ rtol*|g| ~ 0.1 dominates the MC std (1e-3)
    seq = [0.01, 0.05, 0.05, 0.05, 0.05, 0.05]  # jump at iter 1 spikes sval, then settles
    toy = ConstParticle(100.0)
    stepper = make_stepper(toy, RelapseBath(seq, std=1e-3))
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))

    res = stepper.run_step(0.0, 0.1)
    assert res["converged"] and res["flag"] in ("healthy", "noop")
    assert res["fres"] < 1.0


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
