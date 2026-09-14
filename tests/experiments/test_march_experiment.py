"""MarchingExperiment._march's boundary-condition-only path (logx_max <= logx0) and the control-point
grids."""

import types

import pytest
import torch
from omegaconf import OmegaConf

from beans.conditioning import ConditionPrior, LinearAxis, LogAxis
from experiments.march_experiment import MarchingExperiment, condition_grid


def _exp(*, logx0, logx_max, madnis, pretrain=True):
    """A bare object carrying only the attributes _march touches, plus call recorders."""
    self = types.SimpleNamespace(
        logx0=logx0,
        logx_max=logx_max,
        CLOCK=MarchingExperiment.CLOCK,
        cfg=OmegaConf.create(
            {"collision": {"madnis": {"enabled": madnis, "pretrain": {"enabled": pretrain}}}}
        ),
        built=0,
        drove=0,
    )
    self._build_stepper = lambda: setattr(self, "built", self.built + 1)
    self._drive_march = lambda: setattr(self, "drove", self.drove + 1)
    return self


def test_boundary_only_run_without_madnis_builds_no_stepper():
    """A zero-step march with the flow off builds nothing."""
    # paper/equilibrium_runs.sh marches zero steps with Adam, and build_stepper refuses a
    # non-natgrad optimizer outright, so an unconditional build would kill the run
    exp = _exp(logx0=-2.0, logx_max=-2.0, madnis=False)
    MarchingExperiment._march(exp)
    assert (exp.built, exp.drove) == (0, 0)


def test_boundary_only_run_with_madnis_builds_a_stepper_but_does_not_march():
    """A zero-step march with the flow pretrain on still builds the stepper it samples through."""
    exp = _exp(logx0=0.0, logx_max=0.0, madnis=True)
    MarchingExperiment._march(exp)
    assert (exp.built, exp.drove) == (1, 0)


def test_boundary_only_run_skips_the_build_when_only_the_flow_pretrain_is_off():
    """With the flow on but its pretrain off, a zero-step march needs no stepper."""
    exp = _exp(logx0=0.0, logx_max=0.0, madnis=True, pretrain=False)
    MarchingExperiment._march(exp)
    assert (exp.built, exp.drove) == (0, 0)


def test_a_real_march_builds_and_drives():
    """A non-empty interval builds the stepper and drives the march."""
    exp = _exp(logx0=-4.605, logx_max=5.0, madnis=False)
    MarchingExperiment._march(exp)
    assert (exp.built, exp.drove) == (1, 1)


def test_gate_grid_covers_the_endpoints():
    """The gate grid runs from -1 to +1 inclusive and hits the reference point for odd counts."""
    prior = ConditionPrior(mass=LogAxis(1.0))
    g = condition_grid(prior, {"mass": 5}, gate=True)
    assert g.shape == (5, 1)
    assert float(g[0]) == -1.0 and float(g[-1]) == 1.0
    assert float(g[2]) == 0.0  # odd grids contain the reference control point exactly
    assert torch.allclose(prior.value("mass", g), torch.tensor([0.1, 10**-0.5, 1.0, 10**0.5, 10.0]))


def test_log_eval_grid_drops_the_endpoints_but_keeps_the_reference_point():
    """A log axis reports strictly inside the prior -- the endpoints are its least-supported control
    points. Still symmetric, still evenly spaced, still exactly through c=0 for odd n."""
    prior = ConditionPrior(mass=LogAxis(1.0))
    g = condition_grid(prior, {"mass": 5})
    assert g.shape == (5, 1)
    assert torch.allclose(g.reshape(-1), torch.tensor([-2 / 3, -1 / 3, 0.0, 1 / 3, 2 / 3]))
    assert float(g[2]) == 0.0
    # evenly spaced on the same lattice the endpoint-inclusive grid of n+2 points would use
    gate = condition_grid(prior, {"mass": 7}, gate=True)
    assert torch.allclose(g.reshape(-1), gate.reshape(-1)[1:-1])
    # a single point sits on the centre whatever the spacing policy
    assert float(condition_grid(prior, {"mass": 1})) == 0.0


def test_a_linear_axis_keeps_its_bounds_on_both_grids():
    """A linear axis's anchors sit at its bounds, on the eval and the gate grid alike."""
    prior = ConditionPrior(r=LinearAxis(2.01, 2.7))
    for gate in (False, True):
        g = condition_grid(prior, {"r": 3}, gate=gate)
        assert prior.value("r", g).tolist() == pytest.approx([2.01, 2.355, 2.7])


def test_grid_is_the_first_axis_major_meshgrid():
    """A multi-axis grid is the meshgrid with the first axis varying slowest."""
    prior = ConditionPrior(mass=LogAxis(0.5), r=LinearAxis(2.0, 3.0))
    g = condition_grid(prior, {"mass": 3, "r": 2})
    assert g.shape == (6, 2)
    m = condition_grid(ConditionPrior(mass=LogAxis(0.5)), {"mass": 3}).reshape(-1)
    assert torch.equal(g[:, 0], m.repeat_interleave(2))  # the first axis varies slowest
    assert torch.equal(g[:, 1], torch.tensor([-1.0, 1.0]).repeat(3))
    # the gate spans every axis's bounds, so only the log axis's interior policy separates them
    gate = condition_grid(prior, {"mass": 3, "r": 2}, gate=True)
    assert torch.equal(gate[:, 1], g[:, 1]) and not torch.equal(gate[:, 0], g[:, 0])
    assert gate[:, 0].abs().max() == 1.0
    every_axis_at_5 = condition_grid(prior, {"mass": 3, "r": 2}, gate=True, gate_points=5)
    assert every_axis_at_5.shape == (25, 2)
    # a count dict may carry axes this prior does not have
    only_mass = condition_grid(ConditionPrior(mass=LogAxis(0.5)), {"mass": 3, "r": 9})
    assert torch.equal(only_mass, m[:, None])
