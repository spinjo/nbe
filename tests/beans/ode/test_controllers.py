import pytest

from beans.ode import FixedStep, PIController


def test_pi_shrinks_when_error_exceeds_tol():
    c = PIController(0.2, tol=1e-3, dlogx_floor=0.01, dlogx_max=0.5, rho_min=0.1)
    assert c.next_dlogx({"converged": False, "err": 1e-1}, 0.0) < 0.2


def test_pi_grows_capped_when_error_below_tol():
    c = PIController(0.2, tol=1e-3, dlogx_floor=0.01, dlogx_max=0.5, rho_grow=1.5)
    assert c.next_dlogx({"converged": True, "err": 1e-9}, 0.0) == pytest.approx(0.2 * 1.5)


def test_pi_holds_when_the_stepper_distrusts_err():
    """An err the accept gate refused to judge on must not drive the control law either."""
    c = PIController(0.2, tol=1e-3, dlogx_floor=0.01, dlogx_max=0.5, rho_min=0.1)
    assert c.next_dlogx({"converged": True, "err": 1e-1, "err_trusted": False}, 0.0) == 0.2
    assert c._err_prev is None  # the skipped step does not drag the next trusted one


def test_pi_never_grows_after_reject():
    """A non-converged step never earns a larger dt, however small its err."""
    c = PIController(0.2, tol=1.0, dlogx_floor=0.01, dlogx_max=0.5, rho_grow=1.5)
    assert c.next_dlogx({"converged": False, "err": 1e-9}, 0.0) <= 0.2 + 1e-12
    c2 = PIController(0.2, tol=1.0, dlogx_floor=0.01, dlogx_max=0.5, rho_grow=1.5)
    assert c2.next_dlogx({"converged": True, "err": 1e-9}, 0.0) == pytest.approx(0.3)


def test_pi_err_floor_collapses_subfloor_error():
    """err below err_floor is controlled as if it were the floor, so the law cannot chase noise.

    tol == err_floor keeps the at-floor step unclamped, so the collapse is observable."""
    floored = PIController(0.2, tol=1e-2, dlogx_floor=0.01, dlogx_max=0.5, err_floor=1e-2)
    ref = PIController(0.2, tol=1e-2, dlogx_floor=0.01, dlogx_max=0.5, err_floor=1e-2)
    raw = PIController(0.2, tol=1e-2, dlogx_floor=0.01, dlogx_max=0.5)
    out_floored = floored.next_dlogx({"converged": True, "err": 1e-8}, 0.0)
    assert out_floored == pytest.approx(ref.next_dlogx({"converged": True, "err": 1e-2}, 0.0))
    assert raw.next_dlogx({"converged": True, "err": 1e-8}, 0.0) > out_floored


def test_pi_clamps_at_floor():
    c = PIController(0.05, tol=1e-3, dlogx_max=0.5, dlogx_floor=0.04, rho_min=0.1)
    assert c.next_dlogx({"converged": False, "err": 1.0}, 0.0) == pytest.approx(0.04)


def test_pi_falls_back_without_error_estimate():
    """No usable err -> coarse shrink on reject, hold on accept."""
    c = PIController(0.2, tol=1e-3, dlogx_floor=0.01, dlogx_max=0.5, rho_min=0.5)
    assert c.next_dlogx({"converged": False, "err": None}, 0.0) == pytest.approx(0.1)
    assert c.next_dlogx({"converged": True, "err": None}, 0.0) == pytest.approx(0.1)


def test_on_reject_shrinks_and_floors():
    """on_reject commits through _commit_dlogx, so a retry can never step below dlogx_floor."""
    c = PIController(0.2, tol=1e-3, dlogx_floor=0.01, dlogx_max=0.5)
    assert c.on_reject(shrink=0.5, logx=0.0) == pytest.approx(0.1)
    assert c.dlogx == pytest.approx(0.1)  # state updated in place
    assert c.on_reject(shrink=0.5, logx=0.0) == pytest.approx(0.05)
    assert FixedStep(0.2).on_reject(shrink=0.5, logx=0.0) == pytest.approx(0.2)  # floor IS the step


def test_tail_cap_clips_the_step_and_clamps_the_control_state():
    """Past logx_tail both the applied step and the control state land on the tail cap, so err and a
    rejection's shrink still bite instead of running open under a saturated dlogx_max."""
    c = PIController(0.4, tol=1e-3, dlogx_floor=0.01, dlogx_max=0.5)
    c.logx_tail, c.dlogx_max_tail = 2.0, 0.05
    assert c.ceiling(1.0) == 0.5 and c.ceiling(2.0) == 0.05
    assert c.next_dlogx(None, 1.0) == 0.4
    assert c.next_dlogx(None, 3.0) == 0.05
    assert FixedStep(0.1).ceiling(3.0) == 0.1  # a fixed grid has no second ceiling

    wide = PIController(1.5, tol=1e-3, dlogx_floor=1e-4, dlogx_max=1.5, rho_min=0.5)
    wide.logx_tail, wide.dlogx_max_tail = -3.0, 0.05
    assert wide.next_dlogx({"converged": True, "err": 1e-9}, -2.0) == 0.05
    assert wide.on_reject(shrink=0.5, logx=-2.0) == pytest.approx(0.025)
    assert wide.next_dlogx({"converged": False, "err": 1.0}, -2.0) < 0.025


def test_step_ceiling_lands_on_the_boundary_instead_of_crossing_it_uncapped():
    """A step starting before logx_tail stops on the boundary rather than carrying the loose
    pre-tail ceiling across it."""
    c = PIController(1.5, tol=1e-3, dlogx_floor=0.01, dlogx_max=1.5)
    c.logx_tail, c.dlogx_max_tail = -3.0, 0.05
    assert c.ceiling(-3.1175) == 1.5
    assert c.step_ceiling(-3.1175) == pytest.approx(0.1175)
    assert c.step_ceiling(-4.0) == pytest.approx(1.0)
    # inside the tail the two agree, and a step shorter than the cap may cross freely
    assert c.step_ceiling(-3.0) == 0.05 and c.step_ceiling(-2.0) == 0.05
    assert c.step_ceiling(-3.01) == pytest.approx(0.05)
    d = PIController(0.4, tol=1e-3, dlogx_floor=0.01, dlogx_max=0.5)
    assert d.step_ceiling(1.0) == 0.5
    assert FixedStep(0.1).step_ceiling(3.0) == 0.1
