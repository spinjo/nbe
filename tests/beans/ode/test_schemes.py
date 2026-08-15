"""Integrator schemes: target assembly + embedded error (BDF2 and the solution-history CrankNicolson)."""

import pytest
import torch

from beans.ode import BDF2, CrankNicolson, ImplicitEuler, SchemeInputs
from beans.ode.schemes import _bdf2_terms

from .conftest import Step


def _step(step_term, std):
    t = torch.tensor(step_term)
    return Step(step_term=t, std=torch.tensor(std), c_over_h=t)


def _coeffs(r1, r2):
    cA = r1 * (2 * r2 + 1) / (r2 + 1)
    cB = -r1 * (r2 + 1)
    cC = r1 * r2**2 / (r2 + 1)
    return cA, cB, cC


def test_implicit_euler_target_exact():
    g_minus = torch.tensor([0.5, 1.0, 2.0])
    live = _step([0.1, -0.2, 0.3], [0.01, 0.02, 0.03])
    out = ImplicitEuler().build(SchemeInputs(g_minus, live, dlogx=0.25))
    torch.testing.assert_close(out.g_target, g_minus + 0.25 * live.step_term, rtol=0, atol=0)
    torch.testing.assert_close(out.err_std, 0.25 * live.std, rtol=0, atol=0)
    assert out.err is None


def test_bdf2_self_starts_as_euler():
    # no g_{n-1} yet -> falls back to an implicit-Euler step (1st order), no error estimate
    g_minus = torch.tensor([0.5, 1.0])
    live = _step([0.1, -0.2], [0.01, 0.02])
    out = BDF2().build(SchemeInputs(g_minus, live, dlogx=0.2))
    torch.testing.assert_close(out.g_target, g_minus + 0.2 * live.step_term)
    torch.testing.assert_close(out.err_std, 0.2 * live.std)
    assert out.err is None


def test_bdf2_constant_step():
    # equal steps (w=1): coeffs 4/3, -1/3, 2/3; noise from the live term only; err vs the noise-free
    # extrapolation predictor 2*g_n - g_{n-1}
    g_minus = torch.tensor([0.5, 1.0])
    g_prev = torch.tensor([0.4, 0.9])
    live = _step([0.1, -0.2], [0.01, 0.02])
    h = 0.3
    out = BDF2().build(SchemeInputs(g_minus, live, dlogx=h, g_prev=g_prev, dlogx_prev=h))
    expected = (4 / 3) * g_minus - (1 / 3) * g_prev + (2 / 3) * h * live.step_term
    torch.testing.assert_close(out.g_target, expected)
    torch.testing.assert_close(out.err_std, (2 / 3) * h * live.std)
    torch.testing.assert_close(out.err, out.g_target - (2 * g_minus - g_prev))
    b = BDF2()
    assert b.n_prev_solutions == 1 and b.has_embedded_error


def test_bdf2_variable_step():
    # general ratio w = h_new/h_prev: a+b == 1 (preserves constants), c = (1+w)/(1+2w)
    g_minus = torch.tensor([0.5, 1.0])
    g_prev = torch.tensor([0.4, 0.9])
    live = _step([0.1, -0.2], [0.01, 0.02])
    h, h_prev = 0.3, 0.2
    w = h / h_prev
    a = (1 + w) ** 2 / (1 + 2 * w)
    b = -(w**2) / (1 + 2 * w)
    c = (1 + w) / (1 + 2 * w)
    assert abs((a + b) - 1.0) < 1e-12
    out = BDF2().build(SchemeInputs(g_minus, live, dlogx=h, g_prev=g_prev, dlogx_prev=h_prev))
    torch.testing.assert_close(out.g_target, a * g_minus + b * g_prev + c * h * live.step_term)
    torch.testing.assert_close(out.err_std, c * h * live.std)
    torch.testing.assert_close(out.err, out.g_target - (g_minus + w * (g_minus - g_prev)))


def test_crank_nicolson_self_starts_as_euler():
    # rung 1: no g_{n-1} yet -> falls back to an implicit-Euler step, no error estimate
    g_minus = torch.tensor([0.5])
    live = _step([0.1], [0.01])
    out = CrankNicolson().build(SchemeInputs(g_minus, live, dlogx=0.2))
    torch.testing.assert_close(out.g_target, g_minus + 0.2 * live.step_term)
    assert out.err is None


def test_crank_nicolson_second_rung_matches_bdf2():
    """Rung 2 (g_prev/dlogx_prev present, g_prev2/dlogx_prev2 absent): CN routes through the same
    _bdf2_terms helper as BDF2.build -- bit-for-bit identical on the same inputs."""
    g_minus = torch.tensor([0.5, 1.0])
    g_prev = torch.tensor([0.4, 0.9])
    live = _step([0.1, -0.2], [0.01, 0.02])
    h, h_prev = 0.3, 0.2
    inp = SchemeInputs(g_minus, live, dlogx=h, g_prev=g_prev, dlogx_prev=h_prev)
    cn = CrankNicolson().build(inp)
    bdf2 = BDF2().build(inp)
    history, coef, predictor = _bdf2_terms(inp)
    direct = history + coef * live.step_term
    torch.testing.assert_close(cn.g_target, bdf2.g_target, rtol=0, atol=0)
    torch.testing.assert_close(cn.g_target, direct, rtol=0, atol=0)
    torch.testing.assert_close(cn.err, direct - predictor, rtol=0, atol=0)
    torch.testing.assert_close(cn.err_std, bdf2.err_std, rtol=0, atol=0)


def test_crank_nicolson_constant_step_coefficients():
    """Constant step (r1=r2=1): coefficients (cA,cB,cC) = (1.5,-2,0.5); matches the hand-derived
    target/noise/err. Sanity identities: cA+cB+cC == 0, history weight sums to 1."""
    g_minus = torch.tensor([0.5, 1.0])
    g_prev = torch.tensor([0.45, 0.95])
    g_prev2 = torch.tensor([0.4, 0.9])
    live = _step([0.1, -0.2], [0.01, 0.02])
    h = 0.3
    cA, cB, cC = _coeffs(1.0, 1.0)
    torch.testing.assert_close(torch.tensor([cA, cB, cC]), torch.tensor([1.5, -2.0, 0.5]))
    assert abs(cA + cB + cC) < 1e-12
    assert abs((1.0 + 0.5 * (cA + cB + cC)) - 1.0) < 1e-12  # history weight sums to 1
    out = CrankNicolson().build(
        SchemeInputs(
            g_minus,
            live,
            dlogx=h,
            g_prev=g_prev,
            dlogx_prev=h,
            g_prev2=g_prev2,
            dlogx_prev2=h,
        )
    )
    hist = g_minus + 0.5 * (cA * g_minus + cB * g_prev + cC * g_prev2)
    torch.testing.assert_close(out.g_target, hist + 0.5 * h * live.step_term)
    torch.testing.assert_close(out.err_std, 0.5 * h * live.std)
    g_pred = g_minus + (g_minus - g_prev)  # r1 = 1
    torch.testing.assert_close(out.err, out.g_target - g_pred)
    cn = CrankNicolson()
    assert cn.n_prev_solutions == 2 and cn.has_embedded_error


def test_crank_nicolson_coefficient_identities():
    """cA+cB+cC == 0 exactly (history weight sums to 1) for any variable-step ratios, and r2->0
    collapses the 3-point difference to a plain two-point backward difference scaled by r1."""
    for r1, r2 in [(1.0, 1.0), (1.3, 0.8), (0.75, 1.35), (1.4, 0.7)]:
        cA, cB, cC = _coeffs(r1, r2)
        assert abs(cA + cB + cC) < 1e-12
    cA, cB, cC = _coeffs(1.2, 1e-9)
    assert abs(cA - 1.2) < 1e-6 and abs(cB - (-1.2)) < 1e-6 and abs(cC) < 1e-6


def test_crank_nicolson_exact_on_quadratics():
    """g(t) quadratic -> s=g' linear -> the trapezoidal-in-history target is exact to machine
    precision for ANY unequal step ratios, since the 3-point history fit recovers the exact
    derivative and trapezoidal integration is exact for a linear integrand."""
    torch.manual_seed(0)
    a, b, c = 0.3, -0.7, 1.1  # g(t) = a + b*t + c*t^2

    def g(t):
        return a + b * t + c * t * t

    def gp(t):
        return b + 2 * c * t

    for r1, r2 in [(1.0, 1.0), (1.3, 0.8), (0.75, 1.35), (1.4, 0.7)]:
        h2, h1 = 0.1, 0.1 * r2  # dlogx_prev2, dlogx_prev
        h = h1 * r1  # dlogx
        t3 = h2 + h1 + h  # t_{n+1}; t_n = h2+h1, t_{n-1} = h2, t_{n-2} = 0
        t0, t1, t2 = 0.0, h2, h2 + h1
        g_prev2, g_prev, g_minus = (
            torch.tensor([g(t0)]),
            torch.tensor([g(t1)]),
            torch.tensor([g(t2)]),
        )
        live = _step([gp(t3)], [0.0])  # exact derivative, zero noise
        out = CrankNicolson().build(
            SchemeInputs(
                g_minus,
                live,
                dlogx=h,
                g_prev=g_prev,
                dlogx_prev=h1,
                g_prev2=g_prev2,
                dlogx_prev2=h2,
            )
        )
        torch.testing.assert_close(out.g_target, torch.tensor([g(t3)]), rtol=0, atol=1e-9)


def test_crank_nicolson_not_exact_on_cubics():
    """A cubic is NOT reproduced exactly (C3 = 1/12 != 0): the local defect shrinks like h^3 under
    step-halving (order-2 local truncation), confirming the expected sign/scale rather than zero."""

    def g(t):
        return t**3

    def gp(t):
        return 3 * t**2

    def defect(h):
        t0 = 1.0  # offset away from the origin so the cubic curvature is generic
        t1, t2, t3 = t0 + h, t0 + 2 * h, t0 + 3 * h
        live = _step([gp(t3)], [0.0])
        out = CrankNicolson().build(
            SchemeInputs(
                torch.tensor([g(t2)]),
                live,
                dlogx=h,
                g_prev=torch.tensor([g(t1)]),
                dlogx_prev=h,
                g_prev2=torch.tensor([g(t0)]),
                dlogx_prev2=h,
            )
        )
        return float(out.g_target[0] - g(t3))

    d1, d2 = defect(0.1), defect(0.05)
    assert abs(d1) > 1e-8  # a real, non-vanishing defect
    ratio = d1 / d2
    assert 6.0 < ratio < 10.0  # ~2^3 = 8 for an order-3 local truncation (order-2 method)


@pytest.mark.parametrize("scheme", [BDF2(), CrankNicolson()])
def test_err_std_is_the_damped_noise_scale(scheme):
    """`err` rides on the Patankar-damped g_target, so err_std must be the plain collision noise
    divided by exactly that 1/(1+coef*kappa) -- otherwise the accuracy gate's noise term overstates
    err's noise by orders of magnitude wherever the damping is strong."""
    torch.set_default_dtype(torch.float64)
    Ns, h = 6, 0.05
    g = torch.linspace(1.0, 2.0, Ns)
    kappa = torch.full((Ns,), 1e4)  # deep in the stiff regime, where the two scales diverge most
    live = Step(
        step_term=torch.full((Ns,), 0.3),
        std=torch.full((Ns,), 0.02),
        c_over_h=torch.full((Ns,), 0.3),
    )
    kw = dict(g_prev=0.9 * g, dlogx_prev=h, g_prev2=0.8 * g, dlogx_prev2=h)

    plain = scheme.build(SchemeInputs(g, live, dlogx=h, **kw))
    damped = scheme.build(SchemeInputs(g, live, dlogx=h, kappa=kappa, g_live=g, **kw))

    ratio = (plain.err_std / damped.err_std).reshape(-1)
    assert (ratio > 100).all()  # h*kappa = 500 here, so the damping is a large factor
    torch.testing.assert_close(ratio, ratio[0].expand_as(ratio))  # one common denominator
