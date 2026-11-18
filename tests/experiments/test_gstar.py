"""experiments/gstar.py against the Drees et al. table it interpolates, and its march clock."""

import numpy as np
import pytest

from experiments.gstar import DOF, SMClock


def test_sqrt_gstar_column_matches_its_definition():
    """g_*^(1/2) = h_eff / sqrt(g_eff) (1 + dln h_eff / dln T / 3), here on the march window."""
    T = np.array([10.0, 3.0, 1.0, 0.3])
    lhs = DOF.h_eff(T) / np.sqrt(DOF.g_eff(T)) * (1 + DOF.dlnh_dlnT(T) / 3)
    assert np.max(np.abs(lhs / DOF.sqrt_gstar(T) - 1)) < 1e-2


def test_temperature_conserves_comoving_entropy():
    a = np.array([1.0, 3.0, 10.0, 50.0])
    T = DOF.temperature(a, 10.0)
    S = DOF.entropy(T) * a**3
    assert T[0] == pytest.approx(10.0, rel=1e-10)
    assert np.max(np.abs(S / S[0] - 1)) < 1e-10
    # h_eff falls across the window, so the bath cools slower than 1/a
    assert np.all(np.diff(T * a) > 0)


def test_clock_inverts_temperature_and_x_phys():
    clock = SMClock(x0=10.0, m=100.0)
    for logx in (2.302585, 3.5, 6.214608):
        assert clock.logx_at(clock.temperature(logx)) == pytest.approx(logx, abs=1e-9)
        assert clock.logx_of(clock.x_phys(logx)) == pytest.approx(logx, abs=1e-9)
