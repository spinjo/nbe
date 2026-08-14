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


def test_pi_holds_when_the_stepper_distrusts_err():
    # the accept gate skipped this err (err_trusted=False), so the control law must too: an exit
    # whose err cannot reject the step must not shrink it either
    c = PIController(0.2, tol=1e-3, dlogx_min=0.01, dlogx_max=0.5, rho_min=0.1)
    assert c.next_dlogx({"converged": True, "err": 1e-1, "err_trusted": False}) == 0.2
    # and it left _err_prev clean, so the next trusted step is not dragged by the skipped one
    assert c._err_prev is None


def test_pi_never_grows_after_reject():
    # A jump-held step carries a tiny (frozen-sector) err that would otherwise grow dt every retry ->
    # the raw moment delta grows with it and the jump gate keeps firing (spiral). A non-converged step
    # must never earn a larger dt, even with err << tol.
    c = PIController(0.2, tol=1.0, dlogx_min=0.01, dlogx_max=0.5, rho_grow=1.5)
    out = c.next_dlogx({"converged": False, "err": 1e-9})  # tiny err but rejected -> no growth
    assert out <= 0.2 + 1e-12
    # the converged twin with the same tiny err does grow (unchanged behaviour)
    c2 = PIController(0.2, tol=1.0, dlogx_min=0.01, dlogx_max=0.5, rho_grow=1.5)
    assert c2.next_dlogx({"converged": True, "err": 1e-9}) == pytest.approx(0.3)


def test_pi_err_floor_collapses_subfloor_error():
    # A converged step with err far below err_floor is controlled as if err == err_floor: the law
    # cannot chase (nor whiplash on) sub-floor noise. tol == err_floor keeps the at-floor step
    # unclamped (rho = beta), so the collapse is observable rather than masked by rho_grow.
    floored = PIController(0.2, tol=1e-2, dlogx_min=0.01, dlogx_max=0.5, err_floor=1e-2)
    ref = PIController(0.2, tol=1e-2, dlogx_min=0.01, dlogx_max=0.5, err_floor=1e-2)
    raw = PIController(0.2, tol=1e-2, dlogx_min=0.01, dlogx_max=0.5)  # err_floor=0.0 default
    out_floored = floored.next_dlogx({"converged": True, "err": 1e-8})
    out_ref = ref.next_dlogx({"converged": True, "err": 1e-2})
    out_raw = raw.next_dlogx({"converged": True, "err": 1e-8})
    assert out_floored == pytest.approx(out_ref)  # 1e-8 treated exactly as the floor value
    assert out_raw > out_floored  # unfloored chases the tiny err and grows harder


def test_pi_err_floor_zero_is_noop():
    # default err_floor=0.0 leaves every existing trajectory byte-identical (incl. the kP ratio term
    # across a decade-spanning err pair)
    seq = [{"converged": True, "err": 1e-3}, {"converged": True, "err": 1e-9}]
    a = PIController(0.2, tol=1.0, dlogx_min=0.01, dlogx_max=0.5)
    b = PIController(0.2, tol=1.0, dlogx_min=0.01, dlogx_max=0.5, err_floor=0.0)
    for s in seq:
        assert a.next_dlogx(dict(s)) == pytest.approx(b.next_dlogx(dict(s)))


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
    # the controller owns dlogx AND its own floor: on_reject shrinks through _commit_dlogx, so a
    # retry can never step below dlogx_floor (which run_march used to bypass by passing dlogx_min)
    c = PIController(0.2, tol=1e-3, dlogx_min=0.01, dlogx_max=0.5)
    assert c.on_reject(shrink=0.5) == pytest.approx(0.1)
    assert c.dlogx == pytest.approx(0.1)  # state updated in place
    assert c.on_reject(shrink=0.5) == pytest.approx(0.05)
    # FixedStep's floor IS its step, so the inherited shrink is clamped straight back
    f = FixedStep(0.2)
    assert f.on_reject(shrink=0.5) == pytest.approx(0.2)  # FixedStep sits at its floor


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
