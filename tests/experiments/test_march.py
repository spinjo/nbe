"""run_march's retry/hold loop, MarchingExperiment._march and the control-point grids."""

import types

import pytest
import torch
from omegaconf import OmegaConf

from beans.condition import ConditionPrior, LinearAxis, LogAxis
from beans.particle import DegenerateProposalError
from experiments.march import run_march
from experiments.march_experiment import MarchingExperiment, condition_grid
from tests.experiments.conftest import RecordingTelemetry


def _ev(**kw):
    base = dict(step_control="fixed", max_retries=4, shrink=0.5, max_holds=5)
    return OmegaConf.create(base | kw)


def _rec(converged, flag, reason=None, solution_carry=None):
    return {
        "converged": converged,
        "flag": flag,
        "usable": flag not in ("stall", "cap"),  # as the stepper stamps it at cap_commits=false
        "reason": reason,
        "solution_carry": solution_carry,
        "err": None,
    }


STALL = dict(converged=False, flag="stall", reason="diverged")
CAP = dict(converged=False, flag="cap", reason="max-iters")
HEALTHY = dict(converged=True, flag="healthy")


class FakeBath:
    def __init__(self):
        self.commits = 0

    def commit_allocation(self):
        self.commits += 1


class FakeStepper:
    def __init__(self, results):
        self.results = list(results)
        self.calls = 0
        self.call_kwargs = []
        self.bath = FakeBath()
        self.telemetry = RecordingTelemetry()

    def run_step(self, logx, logx_new, **kw):
        self.telemetry.begin_step()  # as StepRecorder.on_step_begin: each attempt re-opens
        self.call_kwargs.append(kw)
        r = self.results[self.calls]
        self.calls += 1
        return r


class FakeController:
    def __init__(self, dlogx, dlogx_floor=None):
        self.dlogx = dlogx
        self.dlogx_floor = dlogx if dlogx_floor is None else dlogx_floor
        self.on_reject_calls = 0

    def next_dlogx(self, last_result):
        return self.dlogx

    def on_reject(self, *, shrink):
        self.on_reject_calls += 1
        self.dlogx = max(self.dlogx * shrink, self.dlogx_floor)
        return self.dlogx


class FakeTrajectory:
    def __init__(self):
        self.snapshots = []

    def restore_nearest(self, logx):
        pass

    def snapshot(self, logx):
        self.snapshots.append(logx)

    def snapshot_flows(self, logx):
        pass


def _march(stepper, controller, ev=None, logx_max=1.0, first_only=False):
    """(yields, trajectory); first_only stops after the first yielded slot."""
    trajectory = FakeTrajectory()
    march = run_march(
        stepper,
        controller,
        trajectory,
        ev or _ev(),
        logx0=0.0,
        logx_max=logx_max,
        telemetry=stepper.telemetry,
    )
    return ([next(march)] if first_only else list(march)), trajectory


@pytest.mark.parametrize(
    "results, calls, held",
    [
        ([CAP, CAP, HEALTHY], 3, False),
        # non-contraction is not a bad-draw problem, so it gets one resample, not the retry pool
        ([STALL] * 3, 2, True),
        ([CAP] * 5, 5, True),
    ],
)
def test_fixed_control_resample_budget(results, calls, held):
    stepper = FakeStepper([_rec(**r) for r in results])
    controller = FakeController(dlogx=1.0)
    [(_, _, last)], _ = _march(stepper, controller, first_only=True)
    assert controller.on_reject_calls == 0
    assert stepper.calls == calls
    assert last["held"] is held and last["flag"] == results[calls - 1]["flag"]
    assert stepper.telemetry.step["held"] is held
    assert stepper.telemetry.step["n_retry_resample"] == calls - 1


def test_held_slot_retries_in_place():
    """A held slot snapshots nothing and folds nothing into the inner-MC allocation."""
    stepper = FakeStepper([_rec(**STALL), _rec(**STALL), _rec(**HEALTHY)])
    yields, trajectory = _march(stepper, FakeController(dlogx=1.0))
    assert [y[2]["held"] for y in yields] == [True, False]
    assert [y[0] for y in yields] == pytest.approx([1.0, 1.0])
    assert trajectory.snapshots == [1.0]
    assert stepper.bath.commits == 1


def test_max_holds_stops_march():
    stepper = FakeStepper([_rec(**STALL) for _ in range(20)])
    yields, _ = _march(stepper, FakeController(dlogx=1.0), _ev(max_holds=2))
    assert [y[2]["held"] for y in yields] == [True] * 3


def test_degenerate_proposal_stops_gracefully():
    class _RaisingStepper(FakeStepper):
        def run_step(self, logx, logx_new, **kw):
            if self.calls == 0:
                self.calls += 1
                return _rec(**HEALTHY)
            raise DegenerateProposalError("acceptance ~0")

    yields, _ = _march(_RaisingStepper([]), FakeController(dlogx=0.4))
    assert [y[2]["flag"] for y in yields] == ["healthy"]


@pytest.mark.parametrize(
    "dlogx, results, on_reject_calls, dlogx_after",
    [
        (1.0, [STALL, STALL, HEALTHY], 2, 0.25),  # above the floor: shrink per rejection
        (0.01, [STALL, HEALTHY], 0, 0.01),  # at the floor: resample, dlogx untouched
    ],
)
def test_pi_control_shrinks_above_floor(dlogx, results, on_reject_calls, dlogx_after):
    stepper = FakeStepper([_rec(**r) for r in results])
    controller = FakeController(dlogx=dlogx, dlogx_floor=0.01)
    _march(stepper, controller, _ev(step_control="pi"), first_only=True)
    assert controller.on_reject_calls == on_reject_calls
    assert controller.dlogx == pytest.approx(dlogx_after)


def test_accuracy_gate_at_floor_commits():
    """At the floor neither a shrink nor a resample can move a curvature-dominated err."""
    stepper = FakeStepper([_rec(False, "healthy", reason="err"), _rec(**HEALTHY)])
    controller = FakeController(dlogx=0.01, dlogx_floor=0.01)
    [(_, _, last)], _ = _march(stepper, controller, _ev(step_control="pi"), first_only=True)
    assert stepper.calls == 1
    assert controller.on_reject_calls == 0
    assert not last["held"] and not last["converged"]
    assert last["reason"] == "err"


def test_solution_carry_shifts_per_commit_only():
    stepper = FakeStepper(
        [
            _rec(True, "healthy", solution_carry="SA"),
            _rec(True, "healthy", solution_carry="SB"),
            _rec(**STALL),  # slot C attempt
            _rec(**STALL),  # slot C stall resample -> held
            _rec(True, "healthy", solution_carry="SC"),  # slot C in-place retry commits
            _rec(True, "healthy", solution_carry="SD"),
        ]
    )
    _march(stepper, FakeController(dlogx=0.3), logx_max=1.2)
    expected = [
        ([None, None], [None, None]),
        (["SA", None], [0.3, None]),
        (["SB", "SA"], [0.3, 0.3]),
        (["SB", "SA"], [0.3, 0.3]),
        (["SB", "SA"], [0.3, 0.3]),
        (["SC", "SB"], [0.3, 0.3]),
    ]
    for kw, (solutions, dlogxs) in zip(stepper.call_kwargs, expected, strict=True):
        assert kw["old_solutions"] == solutions
        for got, want in zip(kw["dlogx_prevs"], dlogxs, strict=True):
            assert got == want if want is None else got == pytest.approx(want)


@pytest.mark.parametrize(
    "logx0, logx_max, madnis, pretrain, built_drove",
    [
        # a zero-step march with Adam must not build: build_stepper refuses non-natgrad optimizers
        (-2.0, -2.0, False, True, (0, 0)),
        (0.0, 0.0, True, True, (1, 0)),  # the flow pretrain samples through the stepper
        (0.0, 0.0, True, False, (0, 0)),
        (-4.605, 5.0, False, True, (1, 1)),
    ],
)
def test_march_builds_only_what_interval_needs(logx0, logx_max, madnis, pretrain, built_drove):
    exp = types.SimpleNamespace(
        logx0=logx0,
        logx_max=logx_max,
        CLOCK=MarchingExperiment.CLOCK,
        cfg=OmegaConf.create(
            {"collision": {"madnis": {"enabled": madnis, "pretrain": {"enabled": pretrain}}}}
        ),
        trajectory=FakeTrajectory(),
        built=0,
        drove=0,
    )
    exp._build_stepper = lambda: setattr(exp, "built", exp.built + 1)
    exp._drive_march = lambda: setattr(exp, "drove", exp.drove + 1)
    MarchingExperiment._march(exp)
    assert (exp.built, exp.drove) == built_drove


def test_condition_grid_bounds_per_axis():
    """The log eval grid drops the least-supported endpoints; a linear axis keeps its bounds."""
    prior = ConditionPrior(mass=LogAxis(1.0))
    gate = condition_grid(prior, {"mass": 5}, gate=True)
    assert [float(gate[i]) for i in (0, 2, 4)] == [-1.0, 0.0, 1.0]
    assert torch.allclose(
        prior.value("mass", gate), torch.tensor([0.1, 10**-0.5, 1.0, 10**0.5, 10.0])
    )

    g = condition_grid(prior, {"mass": 5})
    assert torch.allclose(g.reshape(-1), torch.tensor([-2 / 3, -1 / 3, 0.0, 1 / 3, 2 / 3]))
    assert float(g[2]) == 0.0
    assert torch.allclose(g.reshape(-1), condition_grid(prior, {"mass": 7}, gate=True)[1:-1, 0])
    assert float(condition_grid(prior, {"mass": 1})) == 0.0

    linear = ConditionPrior(r=LinearAxis(2.01, 2.7))
    for gate in (False, True):
        g = condition_grid(linear, {"r": 3}, gate=gate)
        assert linear.value("r", g).tolist() == pytest.approx([2.01, 2.355, 2.7])


def test_grid_is_first_axis_major_meshgrid():
    prior = ConditionPrior(mass=LogAxis(0.5), r=LinearAxis(2.0, 3.0))
    g = condition_grid(prior, {"mass": 3, "r": 2})
    m = condition_grid(ConditionPrior(mass=LogAxis(0.5)), {"mass": 3}).reshape(-1)
    assert torch.equal(g[:, 0], m.repeat_interleave(2))
    assert torch.equal(g[:, 1], torch.tensor([-1.0, 1.0]).repeat(3))
    gate = condition_grid(prior, {"mass": 3, "r": 2}, gate=True)
    assert torch.equal(gate[:, 1], g[:, 1]) and gate[:, 0].abs().max() == 1.0
    assert condition_grid(prior, {"mass": 3, "r": 2}, gate=True, gate_points=5).shape == (25, 2)
    # a count dict may carry axes this prior does not have
    only_mass = condition_grid(ConditionPrior(mass=LogAxis(0.5)), {"mass": 3, "r": 9})
    assert torch.equal(only_mass, m[:, None])
