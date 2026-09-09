"""MarchingExperiment._march's boundary-condition-only path (logx_max <= logx0), plus log_step."""

import types

from omegaconf import OmegaConf

from beans.telemetry import Telemetry
from experiments.march_experiment import MarchingExperiment, log_step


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
