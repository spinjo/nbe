import pytest

from beans.ode import FixedStep, PIController


def test_pi_shrinks_when_error_exceeds_tol():
    c = PIController(0.2, tol=1e-3, dlogx_floor=0.01, dlogx_max=0.5, rho_min=0.1)
    # err >> tol -> step ratio < 1
    out = c.next_dlogx({"converged": False, "err": 1e-1})
    assert out < 0.2


def test_pi_grows_capped_when_error_below_tol():
    c = PIController(0.2, tol=1e-3, dlogx_floor=0.01, dlogx_max=0.5, rho_grow=1.5)
    out = c.next_dlogx({"converged": True, "err": 1e-9})  # tiny error -> grow, capped at rho_grow
    assert out == pytest.approx(0.2 * 1.5)


def test_pi_holds_when_the_stepper_distrusts_err():
    # the accept gate skipped this err (err_trusted=False), so the control law must too: an exit
    # whose err cannot reject the step must not shrink it either
    c = PIController(0.2, tol=1e-3, dlogx_floor=0.01, dlogx_max=0.5, rho_min=0.1)
    assert c.next_dlogx({"converged": True, "err": 1e-1, "err_trusted": False}) == 0.2
    # and it left _err_prev clean, so the next trusted step is not dragged by the skipped one
    assert c._err_prev is None


def test_pi_never_grows_after_reject():
    # A jump-held step carries a tiny (frozen-sector) err that would otherwise grow dt every retry ->
    # the raw moment delta grows with it and the jump gate keeps firing (spiral). A non-converged step
    # must never earn a larger dt, even with err << tol.
    c = PIController(0.2, tol=1.0, dlogx_floor=0.01, dlogx_max=0.5, rho_grow=1.5)
    out = c.next_dlogx({"converged": False, "err": 1e-9})  # tiny err but rejected -> no growth
    assert out <= 0.2 + 1e-12
    # the converged twin with the same tiny err does grow (unchanged behaviour)
    c2 = PIController(0.2, tol=1.0, dlogx_floor=0.01, dlogx_max=0.5, rho_grow=1.5)
    assert c2.next_dlogx({"converged": True, "err": 1e-9}) == pytest.approx(0.3)


def test_pi_err_floor_collapses_subfloor_error():
    # A converged step with err far below err_floor is controlled as if err == err_floor: the law
    # cannot chase (nor whiplash on) sub-floor noise. tol == err_floor keeps the at-floor step
    # unclamped (rho = beta), so the collapse is observable rather than masked by rho_grow.
    floored = PIController(0.2, tol=1e-2, dlogx_floor=0.01, dlogx_max=0.5, err_floor=1e-2)
    ref = PIController(0.2, tol=1e-2, dlogx_floor=0.01, dlogx_max=0.5, err_floor=1e-2)
    raw = PIController(0.2, tol=1e-2, dlogx_floor=0.01, dlogx_max=0.5)  # err_floor=0.0 default
    out_floored = floored.next_dlogx({"converged": True, "err": 1e-8})
    out_ref = ref.next_dlogx({"converged": True, "err": 1e-2})
    out_raw = raw.next_dlogx({"converged": True, "err": 1e-8})
    assert out_floored == pytest.approx(out_ref)  # 1e-8 treated exactly as the floor value
    assert out_raw > out_floored  # unfloored chases the tiny err and grows harder


def test_pi_err_floor_zero_is_noop():
    # default err_floor=0.0 leaves every existing trajectory byte-identical (incl. the kP ratio term
    # across a decade-spanning err pair)
    seq = [{"converged": True, "err": 1e-3}, {"converged": True, "err": 1e-9}]
    a = PIController(0.2, tol=1.0, dlogx_floor=0.01, dlogx_max=0.5)
    b = PIController(0.2, tol=1.0, dlogx_floor=0.01, dlogx_max=0.5, err_floor=0.0)
    for s in seq:
        assert a.next_dlogx(dict(s)) == pytest.approx(b.next_dlogx(dict(s)))


def test_pi_clamps_at_floor():
    c = PIController(0.05, tol=1e-3, dlogx_max=0.5, dlogx_floor=0.04, rho_min=0.1)
    out = c.next_dlogx({"converged": False, "err": 1.0})  # wants to shrink hard, floored
    assert out == pytest.approx(0.04)


def test_pi_falls_back_without_error_estimate():
    # no err (Euler / under-solved) -> coarse shrink on reject, hold on accept
    c = PIController(0.2, tol=1e-3, dlogx_floor=0.01, dlogx_max=0.5, rho_min=0.5)
    assert c.next_dlogx({"converged": False, "err": None}) == pytest.approx(0.1)
    assert c.next_dlogx({"converged": True, "err": None}) == pytest.approx(0.1)


def test_on_reject_shrinks_and_floors():
    # the controller owns dlogx AND its own floor: on_reject shrinks through _commit_dlogx, so a
    # retry can never step below dlogx_floor
    c = PIController(0.2, tol=1e-3, dlogx_floor=0.01, dlogx_max=0.5)
    assert c.on_reject(shrink=0.5) == pytest.approx(0.1)
    assert c.dlogx == pytest.approx(0.1)  # state updated in place
    assert c.on_reject(shrink=0.5) == pytest.approx(0.05)
    # FixedStep's floor IS its step, so the inherited shrink is clamped straight back
    f = FixedStep(0.2)
    assert f.on_reject(shrink=0.5) == pytest.approx(0.2)  # FixedStep sits at its floor


def test_tail_ceiling_clips_the_step_and_the_control_state_follows_it():
    # the neff EM tail: the error norm does not see the sector that needs the small step, so a second
    # ceiling applies from logx_tail on. The march clips the STEP to it; the control state has to be
    # clamped to it too, or the loop runs open -- see the next test.
    c = PIController(0.4, tol=1e-3, dlogx_floor=0.01, dlogx_max=0.5)
    c.logx_tail, c.dlogx_max_tail = 2.0, 0.05
    assert c.ceiling(1.0) == 0.5 and c.ceiling(2.0) == 0.05
    assert c.next_dlogx(None, 1.0) == 0.4  # before the tail: the loose ceiling, state untouched
    assert c.next_dlogx(None, 3.0) == 0.05  # inside it: the state itself lands on the tail cap
    assert c.next_dlogx(None) == 0.05  # no logx offered -> dlogx_max, which no longer binds
    assert FixedStep(0.1).ceiling(3.0) == 0.1  # a fixed grid has no second ceiling


def test_control_state_clamped_to_the_tail_cap_so_the_loop_is_not_open_past_logx_tail():
    # with dlogx_max=1.5 against dlogx_max_tail=0.05, clamping the state to dlogx_max alone leaves
    # it saturated at 1.5 for the whole tail: the applied step is the cap whatever `err` says, and a
    # rejection's shrink (1.5 -> 0.75) is still above the cap, so the next slot forgets it
    kw = dict(tol=1e-3, dlogx_floor=1e-4, dlogx_max=1.5, rho_min=0.5)
    c = PIController(1.5, **kw)
    c.logx_tail, c.dlogx_max_tail = -3.0, 0.05
    inside = -2.0
    assert c.next_dlogx({"converged": True, "err": 1e-9}, inside) == 0.05  # state ON the cap
    assert c.on_reject(shrink=0.5, logx=inside) == pytest.approx(0.025)  # ... so a shrink bites
    assert c.next_dlogx({"converged": False, "err": 1.0}, inside) < 0.025  # and err drives it down

    # the legacy path, kept for callers with no position: the state stays open at dlogx_max
    d = PIController(1.5, **kw)
    d.logx_tail, d.dlogx_max_tail = -3.0, 0.05
    assert d.next_dlogx({"converged": True, "err": 1e-9}) == 1.5
    assert d.on_reject(shrink=0.5) == 0.75  # >> the 0.05 the march will clip to: no effect at all


def test_equal_ceilings_are_bit_identical_with_and_without_logx():
    # every config that sets dlogx_max == dlogx_max_tail (neff_converged, and so both precision
    # configs) is unchanged by the clamp above, exactly: ceiling(logx) == dlogx_max everywhere
    states = [
        {"converged": True, "err": 1e-9},
        {"converged": False, "err": 1.0},
        {"converged": True, "err": 1e-4},
        {"converged": True, "err": 3e-3, "err_trusted": False},
    ]
    a, b = (PIController(0.02, tol=1.0, dlogx_floor=0.0025, dlogx_max=0.025) for _ in range(2))
    for ctrl in (a, b):
        ctrl.logx_tail, ctrl.dlogx_max_tail = -3.0, 0.025
    for logx, state in zip([-4.0, -3.5, -2.0, 0.0], states, strict=True):
        assert a.next_dlogx(dict(state), logx) == b.next_dlogx(dict(state))
    assert a.on_reject(shrink=0.5, logx=0.0) == b.on_reject(shrink=0.5)


def test_step_ceiling_lands_on_the_boundary_instead_of_crossing_it_uncapped():
    # ceiling() reads the ceiling AT a point, so clipping to it alone lets a step that STARTS before
    # logx_tail carry the loose pre-tail ceiling across -- 0.1233 from logx=-3.1175 against a 0.05
    # cap. step_ceiling stops on the boundary instead.
    c = PIController(1.5, tol=1e-3, dlogx_floor=0.01, dlogx_max=1.5)
    c.logx_tail, c.dlogx_max_tail = -3.0, 0.05
    assert c.ceiling(-3.1175) == 1.5  # unchanged: the ceiling AT that point really is the loose one
    assert c.step_ceiling(-3.1175) == pytest.approx(0.1175)  # ... but the STEP stops at -3.0
    assert c.step_ceiling(-4.0) == pytest.approx(1.0)
    # once inside the tail the two agree, and a step shorter than the tail cap may cross freely
    assert c.step_ceiling(-3.0) == 0.05 and c.step_ceiling(-2.0) == 0.05
    assert c.step_ceiling(-3.01) == pytest.approx(0.05)
    # no tail cap configured -> step_ceiling is just the ceiling
    d = PIController(0.4, tol=1e-3, dlogx_floor=0.01, dlogx_max=0.5)
    assert d.step_ceiling(1.0) == 0.5
    assert FixedStep(0.1).step_ceiling(3.0) == 0.1
