"""The shared MC estimator diagnostics."""

import math

import pytest

from beans.estimators import ess


def test_ess():
    """Effective sample size at the uniform, single-dominant, zero-weight and empty limits."""
    assert ess([1.0] * 100) == pytest.approx(100.0)  # uniform -> every draw counts
    assert ess([1e6] + [1.0] * 99) == pytest.approx(1.0, abs=1e-3)  # one draw carries it all
    assert ess([2.0, 2.0, 0.0, 0.0]) == pytest.approx(2.0)  # zero weights don't count
    assert math.isnan(ess([]))
    assert math.isnan(ess([0.0, 0.0]))
