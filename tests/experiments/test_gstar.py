"""experiments/gstar.py against the Drees et al. table it interpolates, and its march clock."""

import math

import numpy as np
import pytest

from experiments.gstar import DOF, M_PL, SMClock


def test_table_nodes_are_reproduced():
    # rows of dof_Drees_etal.dat: T, h_eff, sqrt(g_eff), sqrt(g_*)
    assert DOF.h_eff(12589.25) == pytest.approx(106.83001038648813, rel=1e-12)
    assert DOF.g_eff(12589.25) == pytest.approx(10.335866352203652**2, rel=1e-12)
    assert DOF.h_eff(1e-38) == pytest.approx(3.938717600158463, rel=1e-12)
    assert DOF.sqrt_gstar(1e-38) == pytest.approx(2.141153043250102, rel=1e-12)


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


def test_hubble_is_the_radiation_form():
    T = 5.0
    rho = math.pi**2 / 30 * DOF.g_eff(T) * T**4
    assert DOF.hubble(T) == pytest.approx(math.sqrt(8 * math.pi / 3 * rho) / M_PL, rel=1e-12)


def test_clock_is_tau_one_at_x0_and_hubble_is_comoving():
    clock = SMClock(x0=10.0, m=100.0)
    assert clock.tau(math.log(10.0)) == pytest.approx(1.0, rel=1e-12)
    T = clock.temperature(math.log(10.0))
    assert clock.hubble(math.log(10.0)) == pytest.approx(float(DOF.hubble(T)) / T, rel=1e-12)
    # h_eff falls from x = 10 to 100: tau rises, x_phys < x_clock
    assert clock.tau(math.log(100.0)) > 1.0
    assert clock.x_phys(math.log(100.0)) < 100.0


def test_clock_inverts_temperature_and_x_phys():
    clock = SMClock(x0=10.0, m=100.0)
    for logx in (2.302585, 3.5, 6.214608):
        assert clock.logx_at(clock.temperature(logx)) == pytest.approx(logx, abs=1e-9)
        assert clock.logx_of(clock.x_phys(logx)) == pytest.approx(logx, abs=1e-9)
