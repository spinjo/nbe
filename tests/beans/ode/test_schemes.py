"""Integrator schemes: exactness on polynomials and the embedded error."""

import itertools

import pytest
import torch

from beans.ode import IntegratorScheme

from .conftest import Step

SCHEMES = ["implicit_euler", "bdf2", "crank_nicolson", "bdf3", "bdf4"]


def _step(step_term, std, kappa=None):
    return Step(step_term=torch.as_tensor(step_term), std=torch.as_tensor(std), kappa=kappa)


@pytest.mark.parametrize("name", SCHEMES)
def test_err_vanishes_on_linear_and_not_on_quadratic(name):
    """The embedded error is exactly zero on a linear solution and nonzero on a curved one."""

    def err(g, gp):
        h2, h1, h = 0.1, 0.08, 0.12
        t0, t1, t2, t3 = 0.0, h2, h2 + h1, h2 + h1 + h
        out = IntegratorScheme(name).build(
            torch.tensor([g(t2)]),
            _step([gp(t3)], [0.0]),
            dlogx=h,
            g_prevs=(torch.tensor([g(t1)]), torch.tensor([g(t0)])),
            dlogx_prevs=(h1, h2),
        )
        return float(out.err[0])

    assert err(lambda t: 0.3 - 0.7 * t, lambda t: -0.7) == pytest.approx(0.0, abs=1e-12)
    assert abs(err(lambda t: 0.3 - 0.7 * t + 1.1 * t * t, lambda t: -0.7 + 2.2 * t)) > 1e-3


def test_crank_nicolson_exact_on_quadratics():
    """A quadratic g is reproduced exactly by the 3-point history fit, at any step ratios."""
    a, b, c = 0.3, -0.7, 1.1

    def g(t):
        return a + b * t + c * t * t

    def gp(t):
        return b + 2 * c * t

    for r1, r2 in [(1.0, 1.0), (1.3, 0.8), (0.75, 1.35), (1.4, 0.7)]:
        h2, h1 = 0.1, 0.1 * r2
        h = h1 * r1
        t0, t1, t2, t3 = 0.0, h2, h2 + h1, h2 + h1 + h
        out = IntegratorScheme("crank_nicolson").build(
            torch.tensor([g(t2)]),
            _step([gp(t3)], [0.0]),
            dlogx=h,
            g_prevs=(torch.tensor([g(t1)]), torch.tensor([g(t0)])),
            dlogx_prevs=(h1, h2),
        )
        torch.testing.assert_close(out.g_target, torch.tensor([g(t3)]), rtol=0, atol=1e-9)


POLY = (0.3, -0.7, 1.1, -0.9, 0.6, 0.45)  # g(t) = sum_k POLY[k] t^k, cut at the degree a test needs
BDF = (None, "implicit_euler", "bdf2", "bdf3", "bdf4")  # by order


def _poly(degree):
    coefs = POLY[: degree + 1]
    return (
        lambda t: sum(c * t**k for k, c in enumerate(coefs)),
        lambda t: sum(k * c * t ** (k - 1) for k, c in enumerate(coefs) if k),
    )


def _snapshots(g, steps):
    """[g_{n+1}, g_n, ...] at the nodes the steps (h_{n+1}, h_n, ...) reach back from t = 0."""
    return [torch.tensor([g(-t)]) for t in (0.0, *itertools.accumulate(steps))]


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_bdf_exact_on_degree_k_and_climbs_the_ladder(k):
    """BDF-k reproduces a degree-k polynomial exactly at any step ratios; with fewer solutions it
    takes the lower BDF's step."""
    g, gp = _poly(k)
    live = _step([gp(0.0)], [0.0])
    for steps in [(0.1, 0.1, 0.1, 0.1), (0.12, 0.1, 0.09, 0.11), (0.08, 0.1, 0.12, 0.1)]:
        gs = _snapshots(g, steps[:k])
        out = IntegratorScheme(BDF[k]).build(
            gs[1], live, dlogx=steps[0], g_prevs=tuple(gs[2:]), dlogx_prevs=steps[1:k]
        )
        torch.testing.assert_close(out.g_target, gs[0], rtol=0, atol=1e-12)
        for low in range(1, k):
            kw = {"g_prevs": tuple(gs[2 : 1 + low]), "dlogx_prevs": steps[1:low]}
            want = IntegratorScheme(BDF[low]).build(gs[1], live, dlogx=steps[0], **kw)
            got = IntegratorScheme(BDF[k]).build(gs[1], live, dlogx=steps[0], **kw)
            torch.testing.assert_close(got.g_target, want.g_target, rtol=0, atol=0)
