"""Integrator schemes: exactness on polynomials and the embedded error."""

import itertools

import pytest
import torch

from nbe.ode import IntegratorScheme

from .conftest import Step

POLY = (0.3, -0.7, 1.1, -0.9, 0.6, 0.45)  # g(t) = sum_k POLY[k] t^k, cut at the degree a test needs
STEPS = [(0.1, 0.1, 0.1, 0.1), (0.12, 0.1, 0.09, 0.11), (0.08, 0.1, 0.12, 0.1)]  # newest first
BDF = (None, "implicit_euler", "bdf2", "bdf3", "bdf4")  # by order


def _build(name, degree, steps):
    """(SchemeTarget, exact g_{n+1}) on the degree's polynomial, steps reaching back from t = 0."""
    coefs = POLY[: degree + 1]
    gs = [
        torch.tensor([sum(c * (-t) ** k for k, c in enumerate(coefs))])
        for t in (0.0, *itertools.accumulate(steps))
    ]
    live = Step(torch.tensor([coefs[1]]), std=torch.zeros(1))
    out = IntegratorScheme(name).build(
        gs[1], live, dlogx=steps[0], g_prevs=tuple(gs[2:]), dlogx_prevs=steps[1:]
    )
    return out, gs[0]


@pytest.mark.parametrize("name", BDF[1:])
def test_err_vanishes_on_linear_and_not_on_quadratic(name):
    steps = (0.12, 0.08, 0.1)
    assert float(_build(name, 1, steps)[0].err[0]) == pytest.approx(0.0, abs=1e-12)
    assert abs(float(_build(name, 2, steps)[0].err[0])) > 1e-3


@pytest.mark.parametrize(
    ("name", "degree"),
    [("implicit_euler", 1), ("bdf2", 2), ("bdf3", 3), ("bdf4", 4)],
)
def test_exact_on_its_degree_and_self_starts_on_the_lower_bdfs(name, degree):
    """Exact at any step ratios; with fewer solutions than it needs it takes their BDF's step."""
    depth = IntegratorScheme(name).depth
    for steps in STEPS:
        out, exact = _build(name, degree, steps[:depth])
        torch.testing.assert_close(out.g_target, exact, rtol=0, atol=1e-12)
        for low in range(1, depth):
            got, _ = _build(name, degree, steps[:low])
            want, _ = _build(BDF[low], degree, steps[:low])
            torch.testing.assert_close(got.g_target, want.g_target, rtol=0, atol=0)
