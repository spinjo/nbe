"""MarchingExperiment._march's boundary-condition-only path (logx_max <= logx0)."""

import types

from omegaconf import OmegaConf

from experiments.march_experiment import MarchingExperiment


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
