"""EulerTarget: g_target = g_minus + dlogx*step_term, std = dlogx*step.std."""

import torch

from beans.ode import EulerTarget

from .conftest import Step


def test_explicit_euler_target_exact():
    g_minus = torch.tensor([0.5, 1.0, 2.0])
    step = Step(
        step_term=torch.tensor([0.1, -0.2, 0.3]),
        std=torch.tensor([0.01, 0.02, 0.03]),
        c_over_h=torch.tensor([0.1, -0.2, 0.3]),
    )
    dlogx = 0.25

    g_target, std = EulerTarget().build(g_minus, step, dlogx)

    torch.testing.assert_close(g_target, g_minus + dlogx * step.step_term, rtol=0, atol=0)
    torch.testing.assert_close(std, dlogx * step.std, rtol=0, atol=0)
