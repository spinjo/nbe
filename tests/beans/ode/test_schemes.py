"""Integrator schemes: target assembly + embedded error, and the FSAL NodeCollision interpolant."""

import pytest
import torch

from beans.ode import (
    BDF2,
    AdamsBashforth2,
    CrankNicolson,
    ExplicitEuler,
    ImplicitEuler,
    NodeCollision,
    interp1d,
)

from .conftest import Step


def _step(step_term, std):
    t = torch.tensor(step_term)
    return Step(step_term=t, std=torch.tensor(std), c_over_h=t)


def test_implicit_euler_target_exact():
    g_minus = torch.tensor([0.5, 1.0, 2.0])
    live = _step([0.1, -0.2, 0.3], [0.01, 0.02, 0.03])
    g_target, std, err = ImplicitEuler().build(g_minus, live, None, dlogx=0.25)
    torch.testing.assert_close(g_target, g_minus + 0.25 * live.step_term, rtol=0, atol=0)
    torch.testing.assert_close(std, 0.25 * live.std, rtol=0, atol=0)
    assert err is None


def test_crank_nicolson_target_and_error():
    g_minus = torch.tensor([0.5, 1.0])
    old = _step([0.2, 0.4], [0.03, 0.04])
    live = _step([0.1, -0.2], [0.01, 0.02])
    h = 0.5
    g_target, std, err = CrankNicolson().build(g_minus, live, old, dlogx=h)
    torch.testing.assert_close(g_target, g_minus + 0.5 * h * (old.step_term + live.step_term))
    torch.testing.assert_close(std, 0.5 * h * (old.std**2 + live.std**2).sqrt())
    torch.testing.assert_close(err, 0.5 * h * (live.step_term - old.step_term))
    assert CrankNicolson().needs_old_node and CrankNicolson().order == 2


def test_crank_nicolson_self_starts_as_euler():
    # no old node yet -> falls back to an implicit-Euler step (1st order), no error estimate
    g_minus = torch.tensor([0.5])
    live = _step([0.1], [0.01])
    g_target, std, err = CrankNicolson().build(g_minus, live, None, dlogx=0.2)
    torch.testing.assert_close(g_target, g_minus + 0.2 * live.step_term)
    assert err is None


def test_bdf2_self_starts_as_euler():
    # no g_{n-1} yet -> falls back to an implicit-Euler step (1st order), no error estimate
    g_minus = torch.tensor([0.5, 1.0])
    live = _step([0.1, -0.2], [0.01, 0.02])
    g_target, std, err = BDF2().build(g_minus, live, None, dlogx=0.2)
    torch.testing.assert_close(g_target, g_minus + 0.2 * live.step_term)
    torch.testing.assert_close(std, 0.2 * live.std)
    assert err is None


def test_bdf2_constant_step():
    # equal steps (w=1): coeffs 4/3, -1/3, 2/3; std from the live term only; Milne err vs the
    # noise-free extrapolation predictor 2*g_n - g_{n-1}
    g_minus = torch.tensor([0.5, 1.0])
    g_minus2 = torch.tensor([0.4, 0.9])
    live = _step([0.1, -0.2], [0.01, 0.02])
    h = 0.3
    g_target, std, err = BDF2().build(g_minus, live, None, dlogx=h, g_minus2=g_minus2, dlogx_prev=h)
    expected = (4 / 3) * g_minus - (1 / 3) * g_minus2 + (2 / 3) * h * live.step_term
    torch.testing.assert_close(g_target, expected)
    torch.testing.assert_close(std, (2 / 3) * h * live.std)  # err std == target std
    torch.testing.assert_close(err, g_target - (2 * g_minus - g_minus2))
    b = BDF2()
    assert b.needs_prev_solution and b.order == 2 and b.has_embedded_error and not b.needs_old_node


def test_bdf2_variable_step():
    # general ratio w = h_new/h_prev: a+b == 1 (preserves constants), c = (1+w)/(1+2w)
    g_minus = torch.tensor([0.5, 1.0])
    g_minus2 = torch.tensor([0.4, 0.9])
    live = _step([0.1, -0.2], [0.01, 0.02])
    h, h_prev = 0.3, 0.2
    w = h / h_prev
    a = (1 + w) ** 2 / (1 + 2 * w)
    b = -(w**2) / (1 + 2 * w)
    c = (1 + w) / (1 + 2 * w)
    assert abs((a + b) - 1.0) < 1e-12
    g_target, std, err = BDF2().build(
        g_minus, live, None, dlogx=h, g_minus2=g_minus2, dlogx_prev=h_prev
    )
    torch.testing.assert_close(g_target, a * g_minus + b * g_minus2 + c * h * live.step_term)
    torch.testing.assert_close(std, c * h * live.std)
    torch.testing.assert_close(err, g_target - (g_minus + w * (g_minus - g_minus2)))


def test_explicit_euler_target():
    # same algebra as implicit Euler, but `live` is the stage evaluated at g_n (the stepper's job)
    g_minus = torch.tensor([0.5, 1.0, 2.0])
    live = _step([0.1, -0.2, 0.3], [0.01, 0.02, 0.03])
    g_target, std, err = ExplicitEuler().build(g_minus, live, None, dlogx=0.25)
    torch.testing.assert_close(g_target, g_minus + 0.25 * live.step_term, rtol=0, atol=0)
    torch.testing.assert_close(std, 0.25 * live.std, rtol=0, atol=0)
    assert err is None
    s = ExplicitEuler()
    assert s.is_explicit and s.order == 1 and not s.has_embedded_error and not s.needs_old_node


def test_ab2_self_starts_as_euler():
    # no old stage yet -> one explicit-Euler step (1st order), no error estimate
    g_minus = torch.tensor([0.5, 1.0])
    live = _step([0.1, -0.2], [0.01, 0.02])
    g_target, std, err = AdamsBashforth2().build(g_minus, live, None, dlogx=0.2, dlogx_prev=None)
    torch.testing.assert_close(g_target, g_minus + 0.2 * live.step_term)
    torch.testing.assert_close(std, 0.2 * live.std)
    assert err is None
    # an old stage but no previous step size (first proper call) also self-starts
    old = _step([0.3, 0.5], [0.03, 0.04])
    _, _, err = AdamsBashforth2().build(g_minus, live, old, dlogx=0.2, dlogx_prev=None)
    assert err is None


def test_ab2_constant_step():
    # equal steps (w=1): coeffs 3/2, -1/2; std from BOTH stages; err vs the explicit-Euler predictor
    g_minus = torch.tensor([0.5, 1.0])
    old = _step([0.2, 0.4], [0.03, 0.04])
    live = _step([0.1, -0.2], [0.01, 0.02])
    h = 0.3
    g_target, std, err = AdamsBashforth2().build(g_minus, live, old, dlogx=h, dlogx_prev=h)
    b1, b2 = 1.5, -0.5
    torch.testing.assert_close(g_target, g_minus + h * (b1 * live.step_term + b2 * old.step_term))
    # std = h*sqrt((9/4)sigma_n^2 + (1/4)sigma_o^2)
    torch.testing.assert_close(std, h * (b1**2 * live.std**2 + b2**2 * old.std**2).sqrt())
    torch.testing.assert_close(err, 0.5 * h * (live.step_term - old.step_term))
    s = AdamsBashforth2()
    assert s.is_explicit and s.needs_old_node and s.has_embedded_error and s.order == 2
    assert not s.needs_prev_solution


def test_ab2_variable_step():
    # general ratio w = h_new/h_prev: b1 = 1 + w/2, b2 = -w/2, err = h*(w/2)*(s_n - s_{n-1})
    g_minus = torch.tensor([0.5, 1.0])
    old = _step([0.2, 0.4], [0.03, 0.04])
    live = _step([0.1, -0.2], [0.01, 0.02])
    h, h_prev = 0.3, 0.2
    w = h / h_prev
    b1, b2 = 1 + 0.5 * w, -0.5 * w
    g_target, std, err = AdamsBashforth2().build(g_minus, live, old, dlogx=h, dlogx_prev=h_prev)
    torch.testing.assert_close(g_target, g_minus + h * (b1 * live.step_term + b2 * old.step_term))
    torch.testing.assert_close(std, h * (b1**2 * live.std**2 + b2**2 * old.std**2).sqrt())
    torch.testing.assert_close(err, 0.5 * h * w * (live.step_term - old.step_term))


def test_em_balance():
    # EMBalance coefficients for the neff EM energy-balance solve (schemes-consistent quadrature)
    def bal(scheme, *, has_old=False, has_prev=False, dlogx=0.2, dlogx_prev=0.1):
        return scheme.em_balance(
            has_old=has_old, has_prev=has_prev, dlogx=dlogx, dlogx_prev=dlogx_prev
        )

    assert bal(ImplicitEuler(), has_old=True) == (1.0, 0.0, 0.0, 1.0)
    assert bal(ImplicitEuler()) == (1.0, 0.0, 0.0, 1.0)
    assert bal(CrankNicolson(), has_old=True) == (1.0, 0.0, 0.5, 0.5)
    assert bal(CrankNicolson(), has_old=False) == (
        1.0,
        0.0,
        0.0,
        1.0,
    )  # self-start -> implicit Euler
    assert bal(ExplicitEuler()) == (1.0, 0.0, 1.0, 0.0)  # source at the old endpoint

    # BDF2: self-start (no history) is implicit Euler; with history it is (a, b, 0, c), a+b=1
    assert bal(BDF2(), has_prev=False) == (1.0, 0.0, 0.0, 1.0)
    w = 0.2 / 0.1
    c_n, c_nm1, w_old, w_new = bal(BDF2(), has_prev=True, dlogx=0.2, dlogx_prev=0.1)
    assert w_old == 0.0  # source evaluated only at the live endpoint (F3 moot under bdf2)
    assert abs(c_n - (1 + w) ** 2 / (1 + 2 * w)) < 1e-12
    assert abs(c_nm1 - (-(w**2) / (1 + 2 * w))) < 1e-12
    assert abs(c_n + c_nm1 - 1.0) < 1e-12  # preserves constants
    assert abs(w_new - (1 + w) / (1 + 2 * w)) < 1e-12

    with pytest.raises(NotImplementedError):  # AB2 EM balance is not needed for neff
        bal(AdamsBashforth2(), has_old=True)


def test_interp1d_linear_and_clamped():
    x = torch.tensor([0.0, 1.0, 2.0])
    v = torch.tensor([0.0, 10.0, 20.0])
    xq = torch.tensor([-1.0, 0.5, 1.5, 3.0])  # below / interior / interior / above
    out = interp1d(xq, x, v)
    torch.testing.assert_close(out, torch.tensor([0.0, 5.0, 15.0, 20.0]))


def test_node_collision_roundtrip_on_shuffle():
    # a smooth field recovered (within linear-interp error) after shuffling the query momenta
    y = torch.linspace(0.1, 3.0, 64)
    field = torch.sin(y) + 0.5 * y  # smooth 1-D scalar field
    node = NodeCollision(y, field, 0.01 * torch.ones_like(y))
    yq = y[torch.randperm(y.numel())]
    old = node.query(yq)
    # compare to the field evaluated at the (unsorted) query points
    expected = torch.sin(yq) + 0.5 * yq
    torch.testing.assert_close(old.step_term, expected, rtol=0, atol=2e-3)
    torch.testing.assert_close(old.std, 0.01 * torch.ones_like(yq))
