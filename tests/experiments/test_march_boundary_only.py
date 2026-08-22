"""MarchingExperiment._march's boundary-condition-only path (logx_max <= logx0).

Two callers need it and they need OPPOSITE things from the stepper, which is what makes this worth
pinning: best's *_collision configs march zero steps but must still pretrain the MadNIS flow, which
needs a stepper; paper/equilibrium_runs.sh's Adam legs march zero steps and must NOT build one,
because build_stepper refuses a non-natgrad optimizer outright. An unconditional build satisfies the
first and breaks the second silently -- the figure's whole second page is those Adam legs.
Fakes only, per the standing no-heavy-e2e preference."""

import types

from experiments.march_experiment import MarchingExperiment


class _Node(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key) from None


def _exp(*, logx0, logx_max, madnis, pretrain=True):
    """A bare object carrying only the attributes _march touches, plus call recorders."""
    self = types.SimpleNamespace(
        logx0=logx0,
        logx_max=logx_max,
        CLOCK=MarchingExperiment.CLOCK,
        cfg=_Node(collision=_Node(madnis=_Node(enabled=madnis, pretrain=_Node(enabled=pretrain)))),
        built=0,
        drove=0,
    )
    self._build_stepper = lambda: setattr(self, "built", self.built + 1)
    self._drive_march = lambda: setattr(self, "drove", self.drove + 1)
    return self


def test_boundary_only_run_without_madnis_builds_no_stepper():
    # paper/equilibrium_runs.sh: training=gd + Adam, logx_max == logx_min. Building a stepper here
    # raises ValueError("the march needs training.mode=natgrad") and kills the run.
    exp = _exp(logx0=-2.0, logx_max=-2.0, madnis=False)
    MarchingExperiment._march(exp)
    assert (exp.built, exp.drove) == (0, 0)


def test_boundary_only_run_with_madnis_builds_a_stepper_but_does_not_march():
    # best_2to2_collision / best_2to3_collision: t_max = 0, flow on. The flow pretrain samples
    # through the stepper, so it has to exist even though no step is ever taken.
    exp = _exp(logx0=0.0, logx_max=0.0, madnis=True)
    MarchingExperiment._march(exp)
    assert (exp.built, exp.drove) == (1, 0)


def test_boundary_only_run_skips_the_build_when_only_the_flow_pretrain_is_off():
    exp = _exp(logx0=0.0, logx_max=0.0, madnis=True, pretrain=False)
    MarchingExperiment._march(exp)
    assert (exp.built, exp.drove) == (0, 0)


def test_a_real_march_builds_and_drives():
    exp = _exp(logx0=-4.605, logx_max=5.0, madnis=False)
    MarchingExperiment._march(exp)
    assert (exp.built, exp.drove) == (1, 1)
