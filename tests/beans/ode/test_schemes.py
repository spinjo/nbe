"""Integrator schemes: target assembly + embedded error, and the FSAL NodeCollision interpolant."""

import torch

from beans.ode import CrankNicolson, ImplicitEuler, NodeCollision, interp1d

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
