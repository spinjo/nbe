"""best/'s pretrain val-loss gate decision (BEST_TUNING_PLAN.md Phase A) -- pure-function test only,
per the standing no-heavy-e2e preference."""

from experiments.best.experiment import _gate_val_fail


def test_gate_val_off_when_tol_none():
    assert _gate_val_fail(1e3, None) is False


def test_gate_val_fails_at_or_above_tol():
    assert _gate_val_fail(6.7e-5, 6.7e-5) is True
    assert _gate_val_fail(1.0, 6.7e-5) is True


def test_gate_val_passes_below_tol():
    assert _gate_val_fail(1e-5, 6.7e-5) is False
