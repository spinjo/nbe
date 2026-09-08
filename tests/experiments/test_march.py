"""run_march's retry/hold loop and select-bias accounting, plus log_step."""

import pytest
from omegaconf import OmegaConf

from beans.ode.controllers import StepController
from beans.telemetry import Telemetry
from experiments.march import log_step, run_march


def _ev(**kw):
    # exactly the fields run_march reads; the retry floor comes from controller.dlogx_floor
    base = dict(step_control="fixed", max_retries=4, shrink=0.5, max_holds=5)
    base.update(kw)
    return OmegaConf.create(base)


def _rec(converged, flag, reason=None, inj=None, solution_carry=None):
    return {
        "converged": converged,
        "flag": flag,
        # what the stepper stamps at picard.cap_commits=false
        "usable": flag not in ("stall", "cap"),
        "reason": reason,
        "solution_carry": solution_carry,
        "telemetry_inj": inj,  # (dn, dE) species-0 moment increments, or None
        "err": None,
    }


class FakeBath:
    """The bath surface run_march itself touches: the inner-MC allocation commit."""

    def __init__(self):
        self.commits = 0

    def commit_allocation(self):
        self.commits += 1


class FakeTelemetry:
    """The telemetry surface run_march touches: the open slot's rec(...) values (end_step, which
    would commit the slot, is the caller's job and never runs here)."""

    def __init__(self):
        self.slot = {}

    def begin_step(self):
        self.slot = {}

    def rec(self, name, value):
        self.slot[name] = value


class FakeStepper:
    def __init__(self, results):
        self.results = list(results)
        self.calls = 0
        self.call_kwargs = []  # records each run_step call's (old_solutions, dlogx_prevs)
        self.bath = FakeBath()
        self.telemetry = FakeTelemetry()

    def run_step(self, logx, logx_new, **kw):
        self.telemetry.begin_step()  # as ODEStepper: every attempt re-opens the slot
        self.call_kwargs.append(kw)
        r = self.results[self.calls]
        self.calls += 1
        return r


class FakeFixedController(StepController):  # the base supplies ceiling()
    def __init__(self, dlogx):
        self.dlogx = dlogx
        self.dlogx_floor = dlogx  # so this fake's own on_reject is a well-defined no-op
        self.on_reject_calls = 0

    # logx says which ceiling the control state may sit at; the march passes it so the state cannot
    # stay parked above dlogx_max_tail for the whole tail (controllers.py _commit_dlogx)
    def next_dlogx(self, last_result, logx):
        return self.dlogx

    def on_reject(self, *, shrink, logx):
        self.on_reject_calls += 1
        self.dlogx = max(self.dlogx * shrink, self.dlogx_floor)
        return self.dlogx


class FakePIController(FakeFixedController):
    def __init__(self, dlogx, dlogx_floor):
        super().__init__(dlogx)
        self.dlogx_floor = dlogx_floor


class FakeTrajectory:
    def __init__(self):
        self.snapshots = []

    def restore_nearest(self, logx, condition0):
        pass

    def snapshot(self, logx):
        self.snapshots.append(logx)


def _run_one_slot(stepper, controller, ev):
    march = run_march(
        stepper,
        controller,
        FakeTrajectory(),
        ev,
        logx0=0.0,
        logx_max=1.0,
        condition0=None,
        telemetry=stepper.telemetry,
    )
    return next(march)


# --------------------------------------------------------------------------------- the march loop


def test_fixed_control_resamples_without_on_reject():
    """Under fixed control a failed attempt is redrawn at the same dlogx."""
    stepper = FakeStepper(
        [
            _rec(False, "cap", reason="max-iters"),
            _rec(False, "cap", reason="max-iters"),
            _rec(True, "healthy"),
        ]
    )
    controller = FakeFixedController(dlogx=1.0)
    logx_new, dlogx, last = _run_one_slot(stepper, controller, _ev())
    assert controller.on_reject_calls == 0
    assert stepper.calls == 3  # 2 resampled attempts, then the commit
    assert last["rolled_back"] is False


def test_stall_resample_budget_capped_at_one():
    """A stall gets one resample only, then holds."""
    # non-contraction is not a bad-draw problem, so it does not draw on the shared retry pool
    stepper = FakeStepper([_rec(False, "stall", reason="diverged") for _ in range(3)])
    controller = FakeFixedController(dlogx=1.0)
    logx_new, dlogx, last = _run_one_slot(stepper, controller, _ev(max_retries=4))
    assert stepper.calls == 2  # the attempt plus its single resample
    assert last["rolled_back"] is True


def test_held_slot_does_not_advance_and_retries_in_place():
    """A held slot yields at the same logx, snapshots nothing and commits no MC allocation."""
    stepper = FakeStepper(
        [
            _rec(False, "stall", reason="diverged"),  # attempt
            _rec(False, "stall", reason="diverged"),  # its 1 stall resample -> held slot
            _rec(True, "healthy"),  # the in-place retry commits
        ]
    )
    controller = FakeFixedController(dlogx=1.0)
    trajectory = FakeTrajectory()
    march = run_march(
        stepper,
        controller,
        trajectory,
        _ev(),
        logx0=0.0,
        logx_max=1.0,
        condition0=None,
        telemetry=stepper.telemetry,
    )
    yields = list(march)
    assert len(yields) == 2  # one held yield + one committed yield, both for the same slot
    assert yields[0][2]["rolled_back"] is True
    assert yields[0][0] == pytest.approx(1.0)  # attempted target
    assert yields[1][2]["rolled_back"] is False
    assert yields[1][0] == pytest.approx(1.0)
    assert trajectory.snapshots == [1.0]  # held slot never snapshots
    # ... and never folds its variances into the inner-MC allocation either: the split follows the
    # committed sigma, so a rolled-back attempt's measurement is simply overwritten
    assert stepper.bath.commits == 1


def test_consecutive_holds_exhaust_max_holds_and_stop_gracefully():
    """A march stuck at one slot ends the generator after max_holds instead of raising."""
    stepper = FakeStepper([_rec(False, "stall", reason="diverged") for _ in range(20)])
    controller = FakeFixedController(dlogx=1.0)
    trajectory = FakeTrajectory()
    march = run_march(
        stepper,
        controller,
        trajectory,
        _ev(max_holds=2),
        logx0=0.0,
        logx_max=1.0,
        condition0=None,
        telemetry=stepper.telemetry,
    )
    held = 0
    for _logx_new, _dlogx, last in march:  # exhausts cleanly, no raise
        assert last["rolled_back"] is True
        held += 1
    assert held == 3  # max_holds+1 held yields, then the generator returns


def test_degenerate_proposal_stops_gracefully():
    """A collapsed proposal mid-march ends the generator after the committed slots, without
    raising."""
    from beans.particle import DegenerateProposalError

    class _RaisingStepper(FakeStepper):
        def run_step(self, logx, logx_new, **kw):
            if self.calls == 0:
                self.calls += 1
                return _rec(True, "healthy")  # first slot commits
            raise DegenerateProposalError("acceptance ~0")  # second slot: proposal collapsed

    stepper = _RaisingStepper([])
    controller = FakeFixedController(dlogx=0.4)
    trajectory = FakeTrajectory()
    march = run_march(
        stepper,
        controller,
        trajectory,
        _ev(),
        logx0=0.0,
        logx_max=1.0,
        condition0=None,
        telemetry=stepper.telemetry,
    )
    yields = list(march)  # must not raise
    assert len(yields) == 1  # only the committed slot; the degenerate slot ends the generator
    assert yields[0][2]["flag"] == "healthy"


def test_fixed_control_exhausts_retries_and_holds():
    """An exhausted retry budget holds the slot and records the resample count and the hold."""
    stepper = FakeStepper([_rec(False, "cap", reason="max-iters") for _ in range(5)])
    controller = FakeFixedController(dlogx=1.0)
    logx_new, dlogx, last = _run_one_slot(stepper, controller, _ev(max_retries=4))
    assert stepper.calls == 5  # the attempt plus max_retries resamples
    assert last["rolled_back"] is True
    assert last["flag"] == "cap"
    assert stepper.telemetry.slot["n_retry_resample"] == 4
    assert stepper.telemetry.slot["held"] is True


def test_pi_shrinks_away_from_floor():
    """Above the floor, pi control retries by shrinking dlogx once per rejected attempt."""
    stepper = FakeStepper(
        [
            _rec(False, "stall", reason="diverged"),
            _rec(False, "stall", reason="diverged"),
            _rec(True, "healthy"),
        ]
    )
    controller = FakePIController(dlogx=1.0, dlogx_floor=0.01)
    logx_new, dlogx, last = _run_one_slot(stepper, controller, _ev(step_control="pi"))
    assert controller.on_reject_calls == 2  # both retries shrank
    assert controller.dlogx == pytest.approx(1.0 * 0.5 * 0.5)


def test_pi_resamples_once_at_floor_without_on_reject():
    """At the floor, pi control retries by resampling and leaves dlogx untouched."""
    stepper = FakeStepper([_rec(False, "stall", reason="diverged"), _rec(True, "healthy")])
    controller = FakePIController(dlogx=0.01, dlogx_floor=0.01)  # already at floor
    logx_new, dlogx, last = _run_one_slot(stepper, controller, _ev(step_control="pi"))
    assert controller.on_reject_calls == 0
    assert controller.dlogx == pytest.approx(0.01)


def test_accuracy_gate_at_the_floor_commits_without_retrying():
    """A floor-locked accuracy miss commits instead of burning the retry budget."""
    # shrinking is impossible at the floor and a resample cannot move a curvature-dominated err
    stepper = FakeStepper([_rec(False, "healthy", reason="err"), _rec(True, "healthy")])
    controller = FakePIController(dlogx=0.01, dlogx_floor=0.01)  # already at floor
    _logx_new, _dlogx, last = _run_one_slot(stepper, controller, _ev(step_control="pi"))
    assert stepper.calls == 1  # no second attempt
    assert controller.on_reject_calls == 0
    assert not last["rolled_back"] and not last["converged"]  # committed, missing the tolerance
    assert last["reason"] == "err"


def test_select_bias_commit_case():
    """On a commit the select bias is the rejected attempts' injection against the committed one,
    and zero when no attempt carried an injection."""
    rejected = (1.0, 2.0)
    final = (0.5, 1.0)
    stepper = FakeStepper(
        [
            _rec(False, "stall", reason="diverged", inj=rejected),
            _rec(True, "healthy", inj=final),
        ]
    )
    _run_one_slot(stepper, FakeFixedController(dlogx=1.0), _ev())
    assert stepper.telemetry.slot["select_bias_n"] == pytest.approx(0.5)  # 1.0 - 0.5
    assert stepper.telemetry.slot["select_bias_E"] == pytest.approx(1.0)  # 2.0 - 1.0

    bare = FakeStepper([_rec(False, "cap", reason="max-iters"), _rec(True, "healthy")])
    _run_one_slot(bare, FakeFixedController(dlogx=1.0), _ev())
    assert bare.telemetry.slot["select_bias_n"] == 0.0
    assert bare.telemetry.slot["select_bias_E"] == 0.0


def test_select_bias_hold_case():
    """On a hold every rejected attempt contributes in full, the replacement being a null move."""
    rejected = (1.0, 2.0)
    stepper = FakeStepper([_rec(False, "cap", reason="max-iters", inj=rejected) for _ in range(2)])
    controller = FakeFixedController(dlogx=1.0)
    _run_one_slot(stepper, controller, _ev(max_retries=1))
    tel = stepper.telemetry
    # the mid-loop retried attempt and the terminal held attempt both contribute
    assert tel.slot["select_bias_n"] == pytest.approx(2.0)  # 1.0 + 1.0
    assert tel.slot["select_bias_E"] == pytest.approx(4.0)  # 2.0 + 2.0


def test_slot_reports_a_floor_commit():
    """An unconverged but usable iterate commits at the floor rather than holding."""
    # reason=None so max_retries=0 breaks the loop immediately, without a retry attempt
    stepper = FakeStepper([_rec(False, "healthy")])
    controller = FakeFixedController(dlogx=1.0)
    logx_new, dlogx, last = _run_one_slot(stepper, controller, _ev(max_retries=0))
    assert last["rolled_back"] is False
    assert last["converged"] is False


def test_solution_history_carry_pairs_correctly_through_commit_hold_commit():
    """The 2-deep solution/step-size carry shifts once per commit and never inside a held slot."""
    stepper = FakeStepper(
        [
            _rec(True, "healthy", solution_carry="SA"),  # slot A commits
            _rec(True, "healthy", solution_carry="SB"),  # slot B commits
            _rec(False, "stall", reason="diverged"),  # slot C: attempt
            _rec(False, "stall", reason="diverged"),  # slot C: its 1 stall resample -> held
            _rec(True, "healthy", solution_carry="SC"),  # slot C: in-place retry commits
            _rec(True, "healthy", solution_carry="SD"),  # slot D commits
        ]
    )
    controller = FakeFixedController(dlogx=0.3)
    trajectory = FakeTrajectory()
    march = run_march(
        stepper,
        controller,
        trajectory,
        _ev(),
        logx0=0.0,
        logx_max=1.2,
        condition0=None,
        telemetry=stepper.telemetry,
    )
    list(march)  # drain: 4 commits + 1 held yield

    def _check(i, solutions, dlogxs):
        kw = stepper.call_kwargs[i]
        assert kw["old_solutions"] == solutions
        for got, want in zip(kw["dlogx_prevs"], dlogxs, strict=True):
            assert got == want if want is None else got == pytest.approx(want)

    _check(0, [None, None], [None, None])  # slot A: no history yet
    _check(1, ["SA", None], [0.3, None])  # slot B: one commit behind
    _check(2, ["SB", "SA"], [0.3, 0.3])  # slot C attempt: two commits behind
    _check(3, ["SB", "SA"], [0.3, 0.3])  # slot C resample retry: hold must not touch the carry
    _check(
        4, ["SB", "SA"], [0.3, 0.3]
    )  # slot C in-place retry that finally commits: still unchanged
    _check(5, ["SC", "SB"], [0.3, 0.3])  # slot D: shifted only by the commit that ended slot C


def test_march_clips_the_step_to_step_ceiling():
    """The march clips with step_ceiling, so no step crosses logx_tail carrying the loose cap."""
    ctrl = FakeFixedController(0.5)
    ctrl.dlogx_max, ctrl.logx_tail, ctrl.dlogx_max_tail = 0.5, 0.6, 0.05
    stepper = FakeStepper([_rec(True, "healthy") for _ in range(40)])
    trajectory = FakeTrajectory()
    steps = []
    orig = stepper.run_step

    def spy(logx, logx_new, **kw):
        steps.append((logx, logx_new))
        return orig(logx, logx_new, **kw)

    stepper.run_step = spy
    march = run_march(
        stepper,
        ctrl,
        trajectory,
        _ev(),
        logx0=0.0,
        logx_max=1.0,
        condition0=None,
        telemetry=stepper.telemetry,
    )
    for _ in march:  # run_march yields one commit per slot
        pass
    assert steps, "the march took no step"
    # the boundary is a grid point: some step ends exactly on it, and none straddles it
    assert any(hi == pytest.approx(0.6) for _, hi in steps)
    assert not any(lo < 0.6 - 1e-12 < hi - 1e-12 for lo, hi in steps)
    # ... and every step inside the tail respects the tighter cap
    assert all(hi - lo <= 0.05 + 1e-12 for lo, hi in steps if lo >= 0.6 - 1e-12)


# ------------------------------------------------------------------------------------ log_step


class _Logger:
    def __init__(self):
        self.infos = []
        self.warnings = []

    def info(self, msg, *a, **k):
        self.infos.append(msg)

    def warning(self, msg, *a, **k):
        self.warnings.append(msg)


def _slot(**step):
    tel = Telemetry(1, 100)
    tel.begin_step()
    for k, v in step.items():
        tel.rec(k, v)
    return tel


def test_log_step_routes_a_commit_to_info_and_a_hold_to_warning():
    """A converged step logs at info, a held one at warning with the HELD suffix."""
    logger = _Logger()
    log_step(
        logger,
        _slot(flag="healthy", n_over_n0=1.0, e_over_e0=1.0),
        "t=1",
        {"converged": True, "flag": "healthy", "reason": None},
    )
    assert len(logger.infos) == 1 and logger.infos[0].startswith("t=1 ")
    assert logger.warnings == []

    logger = _Logger()
    tel = _slot(flag="cap", reason="max-iters", n_over_n0=1.0, e_over_e0=1.0)
    last = {"converged": False, "rolled_back": True, "flag": "cap", "reason": "max-iters"}
    log_step(logger, tel, "t=1", last)
    assert logger.infos == []
    assert "[cap/max-iters]" in logger.warnings[0]  # the bracket comes from step_line
    assert logger.warnings[0].endswith("-- HELD")


def test_log_step_floor_commit_logs_info():
    """A floor-commit stays at info and reports the missed tolerance."""
    logger = _Logger()
    tel = _slot(flag="healthy", reason="plateau", n_over_n0=1.0, e_over_e0=1.0)
    last = {
        "converged": False,
        "rolled_back": False,
        "flag": "healthy",
        "reason": "plateau",
        "err": 1.4,
    }
    log_step(logger, tel, "t=1", last, tol=1.0)
    assert logger.warnings == []
    assert "[healthy/plateau]" in logger.infos[0]  # the bracket comes from step_line
    assert logger.infos[0].endswith("-- FLOOR-COMMIT err=1.4>tol=1")


def test_log_step_pin_skip_warning():
    """A pin skip is emitted as its own event warning."""
    logger = _Logger()
    tel = _slot(flag="healthy", n_over_n0=1.0, e_over_e0=1.0)
    last = {"converged": True, "flag": "healthy", "reason": None, "pin_skipped": True}
    log_step(logger, tel, "t=1", last)
    assert logger.warnings == ["[event] pin-skip (no leverage)"]
