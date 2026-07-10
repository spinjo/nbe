import pytest

from beans.ode import FixedStep, PIController


def test_fixed_step():
    ctrl = FixedStep(0.1)
    assert ctrl.next_dlogx() == 0.1
    assert ctrl.next_dlogx(last_result={"converged": False, "iters": 99}) == 0.1


def test_pi_first_call_returns_initial():
    c = PIController(0.2, tol=1e-3, dlogx_min=0.01, dlogx_max=0.5)
    assert c.next_dlogx(None) == pytest.approx(0.2)


def test_pi_shrinks_when_error_exceeds_tol():
    c = PIController(0.2, tol=1e-3, dlogx_min=0.01, dlogx_max=0.5, rho_min=0.1)
    # err >> tol -> step ratio < 1
    out = c.next_dlogx({"converged": False, "err": 1e-1})
    assert out < 0.2


def test_pi_grows_capped_when_error_below_tol():
    c = PIController(0.2, tol=1e-3, dlogx_min=0.01, dlogx_max=0.5, rho_grow=1.5)
    out = c.next_dlogx({"converged": True, "err": 1e-9})  # tiny error -> grow, capped at rho_grow
    assert out == pytest.approx(0.2 * 1.5)


def test_pi_clamps_at_floor():
    c = PIController(0.05, tol=1e-3, dlogx_min=0.01, dlogx_max=0.5, dlogx_floor=0.04, rho_min=0.1)
    out = c.next_dlogx({"converged": False, "err": 1.0})  # wants to shrink hard, floored
    assert out == pytest.approx(0.04)


def test_pi_falls_back_without_error_estimate():
    # no err (Euler / under-solved) -> coarse shrink on reject, hold on accept
    c = PIController(0.2, tol=1e-3, dlogx_min=0.01, dlogx_max=0.5, rho_min=0.5)
    assert c.next_dlogx({"converged": False, "err": None}) == pytest.approx(0.1)
    assert c.next_dlogx({"converged": True, "err": None}) == pytest.approx(0.1)


def test_on_reject_shrinks_and_floors():
    # the controller owns dlogx: on_reject shrinks it and clamps at the floor (no external mutation)
    c = PIController(0.2, tol=1e-3, dlogx_min=0.01, dlogx_max=0.5)
    assert c.on_reject(shrink=0.5, floor=0.01) == pytest.approx(0.1)
    assert c.dlogx == pytest.approx(0.1)  # state updated in place
    assert c.on_reject(shrink=0.5, floor=0.08) == pytest.approx(0.08)  # floored, not 0.05
    # FixedStep inherits the same behaviour
    f = FixedStep(0.2)
    assert f.on_reject(shrink=0.5, floor=0.01) == pytest.approx(0.1)


class _Logger:
    def __init__(self):
        self.infos = []

    def info(self, msg, *a, **k):
        self.infos.append(msg)

    def warning(self, msg, *a, **k):
        pass


def test_dt_floor_message_rate_limited():
    # logs on first hit + every 50th, not every floor-binding call (would flood a long floor-locked march)
    logger = _Logger()
    c = PIController(0.05, tol=1e-3, dlogx_min=0.01, dlogx_max=0.5, dlogx_floor=0.04, logger=logger)
    for _ in range(51):
        c.next_dlogx({"converged": False, "err": 1.0})  # wants to shrink hard, floored every time
    assert c._floor_hits == 51
    assert len(logger.infos) == 2  # hit 1 and hit 50
    assert "dt floor binding" in logger.infos[0]
    assert "hit=1" in logger.infos[0]
    assert "hit=50" in logger.infos[1]
