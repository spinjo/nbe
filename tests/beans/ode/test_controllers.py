"""The step-size controllers: the PI law, its floors and caps."""

import pytest

from beans.ode import PIController


def _result(converged, err, err_trusted=True):
    return {"converged": converged, "err": err, "err_trusted": err_trusted}


@pytest.mark.parametrize(("converged", "err", "expected"), [(False, 1.0, 0.02), (True, 1e-9, 0.3)])
def test_pi_shrinks_above_tol_and_grows_capped_below(converged, err, expected):
    """An err above tol shrinks the step to rho_min; one far below grows it by rho_grow only."""
    c = PIController(0.2, tol=1e-3, dlogx_floor=0.01, dlogx_max=0.5, rho_min=0.1, rho_grow=1.5)
    assert c.next_dlogx(_result(converged, err)) == pytest.approx(expected)


def test_pi_holds_when_the_stepper_distrusts_err():
    """An err the accept gate refused to judge on must not drive the control law either."""
    c = PIController(0.2, tol=1e-3, dlogx_floor=0.01, dlogx_max=0.5, rho_min=0.1)
    assert c.next_dlogx(_result(True, 1e-1, err_trusted=False)) == 0.2
    assert c._err_prev is None  # the skipped step does not drag the next trusted one


def test_pi_never_grows_after_reject():
    """A non-converged step never earns a larger dt, however small its err."""
    c = PIController(0.2, tol=1.0, dlogx_floor=0.01, dlogx_max=0.5, rho_grow=1.5)
    assert c.next_dlogx(_result(False, 1e-9)) <= 0.2 + 1e-12


def test_pi_err_floor_collapses_subfloor_error():
    """err below err_floor is controlled as if it were the floor, so the law cannot chase noise."""
    floored = PIController(0.2, tol=1e-2, dlogx_floor=0.01, dlogx_max=0.5, err_floor=1e-2)
    ref = PIController(0.2, tol=1e-2, dlogx_floor=0.01, dlogx_max=0.5, err_floor=1e-2)
    raw = PIController(0.2, tol=1e-2, dlogx_floor=0.01, dlogx_max=0.5)
    out_floored = floored.next_dlogx(_result(True, 1e-8))
    assert out_floored == pytest.approx(ref.next_dlogx(_result(True, 1e-2)))
    assert raw.next_dlogx(_result(True, 1e-8)) > out_floored


def test_pi_clamps_at_floor():
    """A shrink never takes the step below dlogx_floor."""
    c = PIController(0.05, tol=1e-3, dlogx_max=0.5, dlogx_floor=0.04, rho_min=0.1)
    assert c.next_dlogx(_result(False, 1.0)) == pytest.approx(0.04)


def test_pi_falls_back_without_error_estimate():
    """No usable err -> coarse shrink on reject, hold on accept."""
    c = PIController(0.2, tol=1e-3, dlogx_floor=0.01, dlogx_max=0.5, rho_min=0.5)
    assert c.next_dlogx(_result(False, None)) == pytest.approx(0.1)
    assert c.next_dlogx(_result(True, None)) == pytest.approx(0.1)


def test_on_reject_shrinks_and_floors():
    """on_reject commits through _commit_dlogx, so a retry can never step below dlogx_floor."""
    c = PIController(0.2, tol=1e-3, dlogx_floor=0.01, dlogx_max=0.5)
    assert c.on_reject(shrink=0.5) == pytest.approx(0.1)
    assert c.dlogx == pytest.approx(0.1)
    assert c.on_reject(shrink=0.5) == pytest.approx(0.05)
