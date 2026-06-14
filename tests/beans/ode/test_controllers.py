import pytest

from beans.ode import AdaptiveStep, FixedStep


def test_fixed_step():
    ctrl = FixedStep(0.1)
    assert ctrl.next_dlogx() == 0.1
    assert ctrl.next_dlogx(last_result={"converged": False, "iters": 99}) == 0.1


def test_adaptive_first_call_returns_initial():
    c = AdaptiveStep(0.2, dlogx_min=0.02, dlogx_max=0.5)
    assert c.next_dlogx(None) == pytest.approx(0.2)


def test_adaptive_shrinks_on_nonconvergence():
    c = AdaptiveStep(0.2, dlogx_min=0.02, dlogx_max=0.5, shrink=0.5)
    assert c.next_dlogx({"converged": False, "iters": 30}) == pytest.approx(0.1)
    assert c.next_dlogx({"converged": False, "iters": 30}) == pytest.approx(0.05)


def test_adaptive_grows_only_when_iters_low():
    c = AdaptiveStep(0.1, dlogx_min=0.02, dlogx_max=0.5, grow=1.5, grow_below=5)
    assert c.next_dlogx({"converged": True, "iters": 3}) == pytest.approx(0.15)
    # iters above grow_below -> hold
    assert c.next_dlogx({"converged": True, "iters": 10}) == pytest.approx(0.15)


def test_adaptive_growth_disabled_by_default():
    c = AdaptiveStep(0.1, dlogx_min=0.02, dlogx_max=0.5, grow=2.0)
    assert c.next_dlogx({"converged": True, "iters": 1}) == pytest.approx(0.1)


def test_adaptive_clamps_to_bounds():
    assert AdaptiveStep(1.0, dlogx_min=0.02, dlogx_max=0.5).dlogx == pytest.approx(0.5)
    assert AdaptiveStep(0.001, dlogx_min=0.02, dlogx_max=0.5).dlogx == pytest.approx(0.02)
    # shrink clamped to dlogx_min
    c = AdaptiveStep(0.03, dlogx_min=0.02, dlogx_max=0.5, shrink=0.5)
    assert c.next_dlogx({"converged": False, "iters": 1}) == pytest.approx(0.02)
    # grow clamped to dlogx_max
    c2 = AdaptiveStep(0.4, dlogx_min=0.02, dlogx_max=0.5, grow=2.0, grow_below=10)
    assert c2.next_dlogx({"converged": True, "iters": 3}) == pytest.approx(0.5)
