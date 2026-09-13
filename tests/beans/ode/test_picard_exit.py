"""The Picard exit: the plateau/expressivity floor, inner_tol, and the divergence gates."""

import math

import pytest
import torch

from beans.ode import IntegratorScheme, ODEStepper, PicardConfig

from .conftest import ConstParticle, LinearBath, RelapseBath, SplitBath, make_stepper


def test_plateau_accepts_at_expressivity_floor():
    """A drift a constant model cannot fit plateaus above the MC floor: accept, not reject."""
    torch.manual_seed(0)
    toy = ConstParticle(0.3)
    stepper = make_stepper(
        toy, SplitBath(a=1.0, std=1e-2), picard=dict(max_iters=10, plateau_patience=3)
    )
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))

    res = stepper.run_step(0.0, 0.1)
    assert res["flag"] == "healthy" and res["converged"]
    assert stepper.observer.redchi2[-1] > stepper.picard.chi2_acc
    assert res["iters"] >= 2  # descended, then plateaued for `patience` iters


def test_inner_tol_stops_the_solve_at_a_fraction_of_the_embedded_error():
    """inner_tol accepts once sqrt(fres) <= inner_tol*err, and is off by default."""

    def run(**kw):
        torch.manual_seed(0)
        toy = ConstParticle(1.0)
        stepper = make_stepper(
            toy,
            LinearBath(toy, lam=0.5),
            scheme=IntegratorScheme("bdf2"),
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
    assert math.sqrt(b2["fres"]) < 1e-3 * b2["err"]

    for inner_tol in (0.1, 0.01):
        r1, r2 = run(inner_tol=inner_tol)
        assert r1["reason"] != "tol-conv"  # no embedded estimate on the self-start rung
        assert r2["flag"] == "healthy" and r2["converged"] and r2["reason"] == "tol-conv"
        assert r2["iters"] < b2["iters"]
        assert math.sqrt(r2["fres"]) <= inner_tol * r2["err"]

    assert run(inner_tol=0.1)[1]["iters"] < run(inner_tol=0.01)[1]["iters"]  # monotone
    assert run(inner_tol=1e-12)[1]["iters"] == b2["iters"]  # unreachable ratio never fires


def test_inner_tol_never_accepts_before_a_gn_step():
    """A wide-open inner_tol still spends one applied GN step before it may accept."""

    def run(**kw):
        torch.manual_seed(0)
        toy = ConstParticle(1.0)
        stepper = make_stepper(
            toy,
            LinearBath(toy, lam=0.5),
            scheme=IntegratorScheme("bdf2"),
            picard=dict(inner_tol=1e6, **kw),
        )
        toy.set_logx(0.0)
        toy.prepare(torch.zeros(1, 0).expand(8, -1))
        r1 = stepper.run_step(0.0, 0.1)
        return stepper.run_step(0.1, 0.2, old_solutions=[r1["solution_carry"]], dlogx_prevs=[0.1])

    res = run()
    assert res["converged"] and res["reason"] == "tol-conv"
    assert res["iters"] == 2  # one applied GN step, then the exit test -- never 1
    assert run(min_iters=3)["iters"] >= 4  # min_iters raises the floor but never lowers it


def test_picard_config_rejects_knob_combinations_that_cannot_march():
    """An iterate floor at or above the cap, and a loop with every accept disarmed."""
    with pytest.raises(ValueError, match="collides with max_iters"):
        PicardConfig(max_iters=30, min_iters=30)
    with pytest.raises(ValueError, match="exceeds max_iters"):
        PicardConfig(max_iters=30, fixed_iters=31)
    PicardConfig(max_iters=30, min_iters=29, fixed_iters=30)

    # min_iters == max_iters is a deadlock while a cap rolls back, and exactly "iterate to the cap"
    # once it commits
    with pytest.raises(ValueError, match="cap_commits"):
        PicardConfig(min_iters=8, max_iters=8)
    PicardConfig(min_iters=8, max_iters=8, cap_commits=True)

    with pytest.raises(ValueError, match="no reachable accept criterion"):
        PicardConfig(chi2_acc=None, eta_plateau=None)
    for armed in (
        dict(cap_commits=True),
        dict(inner_tol=0.1),
        dict(fixed_iters=5),
        dict(chi2_acc=1.2),
        dict(eta_plateau=0.05),
    ):
        PicardConfig(**{"chi2_acc": None, "eta_plateau": None, **armed})


def test_windowed_plateau_lets_steady_slow_descent_continue():
    """A descent below eta_plateau each iteration but above it cumulatively is not a plateau."""
    patience, eta = 3, 0.05
    steady = [1.0 * 0.96**k for k in range(patience + 1)]  # ~11.5% over the window
    assert not ODEStepper._windowed_plateau(steady, patience, eta)
    flat = [1.0 * 0.99**k for k in range(patience + 1)]  # ~3% over the window
    assert ODEStepper._windowed_plateau(flat, patience, eta)
    assert not ODEStepper._windowed_plateau(steady[:patience], patience, eta)  # too little history


def test_diverging_step_rejected():
    """A non-contractive implicit map is rejected as diverged, outside the tolerance band."""
    torch.manual_seed(0)
    toy = ConstParticle(1.0)
    stepper = make_stepper(
        toy, LinearBath(toy, lam=40.0), picard=dict(max_iters=10, div_factor=5.0)
    )
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))

    res = stepper.run_step(0.0, 0.1)
    assert res["flag"] == "stall" and not res["converged"]
    assert res["reason"] == "diverged"
    assert res["fres"] > stepper.picard.div_fres


def test_solve_loss_spike_at_a_warm_start_still_accepts():
    """A solve-loss spike inside the tolerance band is accepted, not read as a divergence."""
    torch.manual_seed(0)
    seq = [0.01, 0.05, 0.05, 0.05, 0.05, 0.05]  # the jump at iter 1 spikes sval, then settles
    toy = ConstParticle(100.0)  # large g so sc ~ rtol*|g| dominates the MC std
    stepper = make_stepper(toy, RelapseBath(seq, std=1e-3))
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))

    res = stepper.run_step(0.0, 0.1)
    assert res["converged"] and res["flag"] in ("healthy", "noop")
    assert res["fres"] < 1.0


def test_a_capped_step_is_usable_only_when_cap_commits():
    """A cap exit leaves an ordinary iterate; usable tells run_march whether to keep it."""
    torch.manual_seed(0)
    toy = ConstParticle(1.0)
    # inner_tol without an embedded error keeps an accept armed but unreachable: every step caps
    kw = dict(chi2_acc=None, eta_plateau=None, inner_tol=0.0, max_iters=1)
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
