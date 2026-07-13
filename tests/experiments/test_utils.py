"""run_march's resample-retry loop, sel_* selection accounting, and the format_step_line/
log_step_events helpers (STEPPING_LOGGING_PLAN.md §9 Task C). Fakes only -- no real stepper/
collision machinery, per the standing no-heavy-e2e preference."""

import math

import pytest

from experiments.utils import (
    enforce_pretrain_gate,
    format_step_line,
    log_step_events,
    run_march,
)


class _Cfg(dict):
    """Minimal stand-in for the OmegaConf `evolution` node: attribute access + .get(...)."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key) from None


def _ev(**kw):
    base = dict(step_control="fixed", max_retries=4, dlogx_min=0.0, shrink=0.5, cfl_guard=None)
    base.update(kw)
    return _Cfg(base)


def _rec(converged, flag, reason=None, cfl=None, telemetry=None, eta_diag=None):
    return {
        "converged": converged,
        "flag": flag,
        "reason": reason,
        "cfl": cfl,
        "node": None,
        "solution_carry": None,
        "telemetry": telemetry,
        "eta_diag": eta_diag,
        "iters": 1,
        "fres": 1.0,
        "err": None,
    }


class FakeStepper:
    def __init__(self, results):
        self.results = list(results)
        self.calls = 0

    def prime_node(self, logx0):
        return None

    def run_step(self, logx, logx_new, **kw):
        r = self.results[self.calls]
        self.calls += 1
        return r


class FakeFixedController:
    def __init__(self, dlogx):
        self.dlogx = dlogx
        self.on_reject_calls = 0

    def next_dlogx(self, last_result=None):
        return self.dlogx

    def on_reject(self, *, shrink, floor):
        self.on_reject_calls += 1
        self.dlogx = max(self.dlogx * shrink, floor)
        return self.dlogx


class FakePIController(FakeFixedController):
    def __init__(self, dlogx, dlogx_floor):
        super().__init__(dlogx)
        self.dlogx_floor = dlogx_floor


class FakeTrajectory:
    def __init__(self):
        self.restores = []
        self.snapshots = []

    def restore_nearest(self, logx, rho0):
        self.restores.append(logx)

    def snapshot(self, logx):
        self.snapshots.append(logx)


class FakeMonitor:
    def __init__(self):
        self.calls = []

    def update_selection(self, n_delta, n_se, E_delta, E_se, t):
        self.calls.append((n_delta, n_se, E_delta, E_se, t))


def _run_one_slot(stepper, controller, ev, monitor=None):
    trajectory = FakeTrajectory()
    march = run_march(
        stepper, controller, trajectory, ev, logx0=0.0, logx_max=1.0, rho0=None, monitor=monitor
    )
    return next(march), trajectory


def test_fixed_control_resamples_without_on_reject():
    stepper = FakeStepper(
        [
            _rec(False, "cap", reason="max-iters"),
            _rec(False, "cap", reason="max-iters"),
            _rec(True, "healthy"),
        ]
    )
    controller = FakeFixedController(dlogx=1.0)
    (logx_new, dlogx, last, retries, events), _traj = _run_one_slot(stepper, controller, _ev())
    assert controller.on_reject_calls == 0
    assert stepper.calls == 3
    assert retries.shrink == 0
    assert retries.resample == 2
    assert last["rolled_back"] is False


def test_stall_resample_budget_capped_at_one():
    # non-contraction is not a bad-draw problem: a stall gets exactly 1 resample, then holds
    stepper = FakeStepper([_rec(False, "stall", reason="diverged") for _ in range(3)])
    controller = FakeFixedController(dlogx=1.0)
    (logx_new, dlogx, last, retries, events), _traj = _run_one_slot(
        stepper, controller, _ev(max_retries=4)
    )
    assert stepper.calls == 2
    assert retries.resample == 1
    assert last["rolled_back"] is True


def test_held_slot_does_not_advance_and_retries_in_place():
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
        stepper, controller, trajectory, _ev(), logx0=0.0, logx_max=1.0, rho0=None, monitor=None
    )
    yields = list(march)
    assert len(yields) == 2  # one held yield + one committed yield, both for the same slot
    assert yields[0][2]["rolled_back"] is True
    assert yields[0][0] == pytest.approx(1.0)  # attempted target
    assert yields[1][2]["rolled_back"] is False
    assert yields[1][0] == pytest.approx(1.0)
    assert trajectory.snapshots == [1.0]  # held slot never snapshots


def test_consecutive_holds_exhaust_max_holds_and_stop_gracefully():
    # A march stuck at one slot (max_holds+1 consecutive held/rolled-back yields) stops gracefully:
    # it logs MARCH INCOMPLETE and returns the partial trajectory instead of raising.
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
        rho0=None,
        monitor=None,
    )
    held = 0
    for _logx_new, _dlogx, last, _retries, _events in march:  # exhausts cleanly, no raise
        assert last["rolled_back"] is True
        held += 1
    assert held == 3  # max_holds+1 held yields, then the generator returns


def test_degenerate_proposal_stops_gracefully():
    # A DegenerateProposalError from the sampler mid-step is un-steppable (resampling can't help);
    # the march stops gracefully after the already-committed slots instead of crashing the run.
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
        stepper, controller, trajectory, _ev(), logx0=0.0, logx_max=1.0, rho0=None, monitor=None
    )
    yields = list(march)  # must not raise
    assert len(yields) == 1  # only the committed slot; the degenerate slot ends the generator
    assert yields[0][2]["flag"] == "healthy"


def test_fixed_control_exhausts_retries_and_holds():
    stepper = FakeStepper([_rec(False, "cap", reason="max-iters") for _ in range(5)])
    controller = FakeFixedController(dlogx=1.0)
    (logx_new, dlogx, last, retries, events), _traj = _run_one_slot(
        stepper, controller, _ev(max_retries=4)
    )
    assert stepper.calls == 5
    assert retries.resample == 4
    assert last["rolled_back"] is True
    assert events.cap == 1


def test_pi_shrinks_away_from_floor():
    stepper = FakeStepper(
        [
            _rec(False, "stall", reason="diverged"),
            _rec(False, "stall", reason="diverged"),
            _rec(True, "healthy"),
        ]
    )
    controller = FakePIController(dlogx=1.0, dlogx_floor=0.01)
    (logx_new, dlogx, last, retries, events), _traj = _run_one_slot(
        stepper, controller, _ev(step_control="pi", dlogx_min=0.01)
    )
    assert controller.on_reject_calls == 2
    assert retries.shrink == 2
    assert retries.resample == 0
    assert controller.dlogx == pytest.approx(1.0 * 0.5 * 0.5)


def test_pi_resamples_once_at_floor_without_on_reject():
    stepper = FakeStepper([_rec(False, "stall", reason="diverged"), _rec(True, "healthy")])
    controller = FakePIController(dlogx=0.01, dlogx_floor=0.01)  # already at floor
    (logx_new, dlogx, last, retries, events), _traj = _run_one_slot(
        stepper, controller, _ev(step_control="pi", dlogx_min=0.01)
    )
    assert controller.on_reject_calls == 0
    assert retries.shrink == 0
    assert retries.resample == 1
    assert controller.dlogx == pytest.approx(0.01)  # untouched by the resample


def test_jump_exhausts_resamples_and_holds():
    # regression test for the confirmed live bug: pre-fix, rolled_back never checked reason=="jump",
    # so a fired-and-exhausted jump gate would silently commit (flag stays "healthy").
    stepper = FakeStepper([_rec(False, "healthy", reason="jump") for _ in range(3)])
    controller = FakeFixedController(dlogx=1.0)
    (logx_new, dlogx, last, retries, events), _traj = _run_one_slot(
        stepper, controller, _ev(jump_guard={"max_resamples": 2})
    )
    assert last["rolled_back"] is True
    assert events.jump == 2
    assert controller.on_reject_calls == 0


def test_jump_never_calls_on_reject_under_pi():
    stepper = FakeStepper([_rec(False, "healthy", reason="jump"), _rec(True, "healthy")])
    controller = FakePIController(dlogx=1.0, dlogx_floor=0.01)
    _yielded, _traj = _run_one_slot(
        stepper, controller, _ev(step_control="pi", dlogx_min=0.01, jump_guard={"max_resamples": 2})
    )
    assert controller.on_reject_calls == 0


def test_sel_accounting_commit_case():
    rejected = {"inj_n": 1.0, "inj_n_se": 0.1, "inj_E": 2.0, "inj_E_se": 0.2}
    final = {"inj_n": 0.5, "inj_n_se": 0.05, "inj_E": 1.0, "inj_E_se": 0.1}
    stepper = FakeStepper(
        [
            _rec(False, "stall", reason="diverged", telemetry=rejected),
            _rec(True, "healthy", telemetry=final),
        ]
    )
    controller = FakeFixedController(dlogx=1.0)
    monitor = FakeMonitor()
    _yielded, _traj = _run_one_slot(stepper, controller, _ev(), monitor=monitor)
    assert len(monitor.calls) == 1
    n_delta, n_se, E_delta, E_se, t = monitor.calls[0]
    assert n_delta == pytest.approx(0.5)
    assert n_se == pytest.approx(math.sqrt(0.1**2 + 0.05**2))
    assert E_delta == pytest.approx(1.0)
    assert E_se == pytest.approx(math.sqrt(0.2**2 + 0.1**2))


def test_sel_accounting_hold_case():
    rejected = {"inj_n": 1.0, "inj_n_se": 0.1, "inj_E": 2.0, "inj_E_se": 0.2}
    stepper = FakeStepper(
        [_rec(False, "cap", reason="max-iters", telemetry=rejected) for _ in range(2)]
    )
    controller = FakeFixedController(dlogx=1.0)
    monitor = FakeMonitor()
    _yielded, _traj = _run_one_slot(stepper, controller, _ev(max_retries=1), monitor=monitor)
    # the mid-loop retried attempt AND the terminal held attempt both contribute (replacement = null)
    assert len(monitor.calls) == 2
    for n_delta, n_se, E_delta, E_se, _t in monitor.calls:
        assert n_delta == pytest.approx(1.0)
        assert n_se == pytest.approx(0.1)
        assert E_delta == pytest.approx(2.0)
        assert E_se == pytest.approx(0.2)


def test_sel_accounting_noop_without_telemetry():
    stepper = FakeStepper([_rec(False, "cap", reason="max-iters"), _rec(True, "healthy")])
    controller = FakeFixedController(dlogx=1.0)
    monitor = FakeMonitor()
    _yielded, _traj = _run_one_slot(stepper, controller, _ev(), monitor=monitor)
    assert monitor.calls == []


def test_monitor_none_default_never_crashes():
    stepper = FakeStepper([_rec(False, "stall", reason="diverged"), _rec(True, "healthy")])
    controller = FakeFixedController(dlogx=1.0)
    (logx_new, dlogx, last, retries, events), _traj = _run_one_slot(stepper, controller, _ev())
    assert last["converged"] is True


def test_events_floor_and_pin_skip():
    # converged=False, flag=healthy, no cfl/jump -> commits at the floor (not held); reason=None so
    # max_retries=0 means the loop breaks immediately without a retry attempt.
    stepper = FakeStepper([_rec(False, "healthy", eta_diag={"skipped": True})])
    controller = FakeFixedController(dlogx=1.0)
    (logx_new, dlogx, last, retries, events), _traj = _run_one_slot(
        stepper, controller, _ev(max_retries=0)
    )
    assert last["rolled_back"] is False
    assert events.floor == 1
    assert events.pin_skip == 1


def test_yield_shape_and_field_names():
    stepper = FakeStepper([_rec(True, "healthy")])
    controller = FakeFixedController(dlogx=1.0)
    (logx_new, dlogx, last, retries, events), _traj = _run_one_slot(stepper, controller, _ev())
    assert retries._fields == ("shrink", "resample")
    assert events._fields == ("stall", "cap", "jump", "resample", "pin_skip", "floor")


def test_format_step_line_matches_example_fields():
    line = format_step_line(
        "t=6.020e+03",
        dt=10.0,
        iters=7,
        flag="healthy",
        reason="plateau",
        n_ratio=1.00012,
        e_ratio=0.99981,
        dn=1.2e-06,
        dE=-3.4e-05,
        cfl=2.1e-04,
        fres=0.53,
    )
    assert line == (
        "t=6.020e+03 dt=10 it=7 [healthy/plateau] n/n0=1.00012 e/e0=0.99981 "
        "dn=+1.2e-06 dE=-3.4e-05 cfl=2.1e-04 fres=0.53"
    )


def test_format_step_line_omits_none_fields_and_appends_extra():
    line = format_step_line(
        "logx=1.234",
        dt=5.0,
        iters=3,
        flag="noop",
        reason=None,
        n_ratio=1.0,
        e_ratio=1.0,
        fres=0.9,
        extra="n/n_eq=0.500",
    )
    assert (
        line == "logx=1.234 dt=5 it=3 [noop/None] n/n0=1.00000 e/e0=1.00000 n/n_eq=0.500 fres=0.9"
    )
    assert "dn=" not in line and "dE=" not in line and "cfl=" not in line


class _Logger:
    def __init__(self):
        self.infos = []
        self.warnings = []

    def info(self, msg, *a, **k):
        self.infos.append(msg)

    def warning(self, msg, *a, **k):
        self.warnings.append(msg)


def test_log_step_events_converged_logs_info():
    logger = _Logger()
    log_step_events(logger, "line", {"converged": True, "flag": "healthy", "reason": None})
    assert logger.infos == ["line"]
    assert logger.warnings == []


def test_log_step_events_held_logs_warning():
    logger = _Logger()
    last = {"converged": False, "rolled_back": True, "flag": "cap", "reason": "max-iters"}
    log_step_events(logger, "line", last)
    assert logger.infos == []
    assert logger.warnings == ["line -- HELD [cap/max-iters]"]


def test_log_step_events_floor_commit_logs_info():
    logger = _Logger()
    last = {
        "converged": False,
        "rolled_back": False,
        "flag": "healthy",
        "reason": "plateau",
        "err": 1.4,
    }
    log_step_events(logger, "line", last, tol=1.0)
    assert logger.warnings == []
    assert logger.infos == ["line -- FLOOR-COMMIT [healthy/plateau] err=1.4>tol=1"]


def test_log_step_events_pin_skip_warning():
    logger = _Logger()
    last = {
        "converged": True,
        "flag": "healthy",
        "reason": None,
        "eta_diag": {"skipped": True},
    }
    log_step_events(logger, "line", last)
    assert logger.warnings == ["[event] pin-skip species=0 (no leverage)"]


class _GateExp:
    def __init__(self, gate_tol=0.1, gate_strict=True, gate_retries=2):
        self.cfg = _Cfg(
            pretrain=_Cfg(gate_tol=gate_tol, gate_strict=gate_strict, gate_retries=gate_retries)
        )


def _gate_evaluate(rels):
    it = iter(rels)

    def evaluate():
        rel = next(it)
        return rel, f"gate rel={rel}"

    return evaluate


def test_pretrain_gate_retry_melts_a_convergence_miss():
    exp = _GateExp()
    retrains = []
    enforce_pretrain_gate(
        exp, _gate_evaluate([0.5, 0.05]), lambda: retrains.append(1), fail_hint="bad IC"
    )
    assert len(retrains) == 1
    assert exp.pretrain_gate_passed is True
    assert exp.pretrain_gate_rel == pytest.approx(0.05)


def test_pretrain_gate_strict_raises_after_exhausted_retries():
    exp = _GateExp(gate_retries=2)
    retrains = []
    with pytest.raises(RuntimeError, match="bad IC"):
        enforce_pretrain_gate(
            exp, _gate_evaluate([0.5, 0.5, 0.5]), lambda: retrains.append(1), fail_hint="bad IC"
        )
    assert len(retrains) == 2
    assert exp.pretrain_gate_passed is False


def test_pretrain_gate_non_strict_warns_and_returns():
    exp = _GateExp(gate_strict=False, gate_retries=0)
    enforce_pretrain_gate(exp, _gate_evaluate([0.5]), lambda: None, fail_hint="bad IC")
    assert exp.pretrain_gate_passed is False
    assert exp.pretrain_gate_rel == pytest.approx(0.5)
