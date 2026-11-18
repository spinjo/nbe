"""Integrator schemes: target assembly, history weights, embedded error and the Patankar form."""

import math

import pytest
import torch

from beans.ode import IntegratorScheme
from beans.ode.schemes import log_balance_shift

from .conftest import Step

SCHEMES = ["implicit_euler", "bdf2", "crank_nicolson"]


def _step(step_term, std, kappa=None):
    return Step(step_term=torch.as_tensor(step_term), std=torch.as_tensor(std), kappa=kappa)


@pytest.mark.parametrize("name", SCHEMES)
def test_self_starts_as_euler(name):
    """With no previous solution every scheme takes an exact implicit-Euler step and no err."""
    g_minus = torch.tensor([0.5, 1.0])
    live = _step([0.1, -0.2], [0.01, 0.02])
    out = IntegratorScheme(name).build(g_minus, live, dlogx=0.2)
    torch.testing.assert_close(out.g_target, g_minus + 0.2 * live.step_term, rtol=0, atol=0)
    torch.testing.assert_close(out.err_std, 0.2 * live.std, rtol=0, atol=0)
    assert out.err is None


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
            g_prev=torch.tensor([g(t1)]),
            dlogx_prev=h1,
            g_prev2=torch.tensor([g(t0)]),
            dlogx_prev2=h2,
        )
        return float(out.err[0])

    assert err(lambda t: 0.3 - 0.7 * t, lambda t: -0.7) == pytest.approx(0.0, abs=1e-12)
    assert abs(err(lambda t: 0.3 - 0.7 * t + 1.1 * t * t, lambda t: -0.7 + 2.2 * t)) > 1e-3


def test_crank_nicolson_second_rung_matches_bdf2():
    """With only one snapshot CN routes through the same BDF2 rung, bit for bit."""
    g_minus = torch.tensor([0.5, 1.0])
    g_prev = torch.tensor([0.4, 0.9])
    live = _step([0.1, -0.2], [0.01, 0.02])
    kw = dict(dlogx=0.3, g_prev=g_prev, dlogx_prev=0.2)
    cn = IntegratorScheme("crank_nicolson").build(g_minus, live, **kw)
    bdf2 = IntegratorScheme("bdf2").build(g_minus, live, **kw)
    torch.testing.assert_close(cn.g_target, bdf2.g_target, rtol=0, atol=0)
    torch.testing.assert_close(cn.err, bdf2.err, rtol=0, atol=0)
    torch.testing.assert_close(cn.err_std, bdf2.err_std, rtol=0, atol=0)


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
            g_prev=torch.tensor([g(t1)]),
            dlogx_prev=h1,
            g_prev2=torch.tensor([g(t0)]),
            dlogx_prev2=h2,
        )
        torch.testing.assert_close(out.g_target, torch.tensor([g(t3)]), rtol=0, atol=1e-9)


@pytest.mark.parametrize(
    ("n_hist", "n_live", "terms", "rho"),
    [
        (1.3, 0.9, [(0.0, 0.0, (1,), (0,))], 1.3 / 0.9),  # no rates
        (1.0, 1.0, [(0.5, 0.8, (1,), (0,))], 1.5 / 1.8),  # linear loss
        (1.0, 1.0, [(4e8, 1e8, (2,), (0,))], 2.0),  # stiff annihilation: rho^2 = G/L
        # stiff 2<->3 from both sides: only the sums grouped by exponent balance
        (1.0, 1.0, [(2e8, 2e8 * math.e, (2,), (3,)), (3e8 * math.e, 3e8, (3,), (2,))], math.e),
    ],
)
def test_log_balance_shift_exact_limits(n_hist, n_live, terms, rho):
    (u,) = log_balance_shift([n_hist], [n_live], [terms])
    assert math.exp(u) == pytest.approx(rho, rel=1e-6)


def test_log_balance_shift_is_joint_across_reacting_species():
    """chi chibar -> light at stiff rate: only the product rho*rhobar = G/L is fixed."""
    term = (1e8, 4e8, (1, 1), (0, 0))
    u = log_balance_shift([1.0, 1.0], [1.0, 1.0], [[term], [term]])
    assert u[0] == pytest.approx(u[1], rel=1e-12)
    assert math.exp(u[0] + u[1]) == pytest.approx(0.25, rel=1e-6)


def test_log_balance_shift_keeps_what_no_rate_changes():
    """Two rare species and an abundant one under stiff (i,i)<->(j,j): the total n is kept."""
    n = [1e-3, 2e-3, 1.0]
    terms = [[], [], []]
    for i, j, k in [(0, 2, 1e3), (1, 2, 1e3), (0, 1, 3e2)]:
        fwd, rev = 2 * k * n[i], 2 * k * n[i] * math.exp(-0.3)  # c * observed number moments
        e_i, e_j = tuple(2 * (s == i) for s in range(3)), tuple(2 * (s == j) for s in range(3))
        terms[i].append((rev, fwd, e_i, e_j))
        terms[j].append((fwd, rev, e_j, e_i))
    u = log_balance_shift(n, n, terms)
    total = sum(ni * math.exp(ui) for ni, ui in zip(n, u, strict=True)) / sum(n)
    assert total == pytest.approx(1.0, abs=1e-4)
    assert abs(u[2]) < 1e-3
    assert u[0] == pytest.approx(-0.178, rel=0.03)  # the stiff root
