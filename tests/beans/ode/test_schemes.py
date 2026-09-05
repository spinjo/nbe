"""Integrator schemes: target assembly and embedded error for BDF2 and CrankNicolson."""

import pytest
import torch

from beans.ode import BDF2, CrankNicolson, ImplicitEuler, SchemeInputs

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
    """No g_{n-1} yet -> an implicit-Euler step, no error estimate."""
    g_minus = torch.tensor([0.5, 1.0])
    live = _step([0.1, -0.2], [0.01, 0.02])
    out = BDF2().build(SchemeInputs(g_minus, live, dlogx=0.2))
    torch.testing.assert_close(out.g_target, g_minus + 0.2 * live.step_term)
    torch.testing.assert_close(out.err_std, 0.2 * live.std)
    assert out.err is None


def test_bdf2_target_noise_and_error():
    """Hand-derived target at w = h/h_prev: a+b == 1, c = (1+w)/(1+2w), noise from the live term
    only, err against the noise-free extrapolation predictor."""
    g_minus = torch.tensor([0.5, 1.0])
    g_prev = torch.tensor([0.4, 0.9])
    live = _step([0.1, -0.2], [0.01, 0.02])
    for h, h_prev in [(0.3, 0.3), (0.3, 0.2)]:
        w = h / h_prev
        a = (1 + w) ** 2 / (1 + 2 * w)
        b = -(w**2) / (1 + 2 * w)
        c = (1 + w) / (1 + 2 * w)
        assert abs((a + b) - 1.0) < 1e-12
        out = BDF2().build(SchemeInputs(g_minus, live, dlogx=h, g_prev=g_prev, dlogx_prev=h_prev))
        torch.testing.assert_close(out.g_target, a * g_minus + b * g_prev + c * h * live.step_term)
        torch.testing.assert_close(out.err_std, c * h * live.std)
        torch.testing.assert_close(out.err, out.g_target - (g_minus + w * (g_minus - g_prev)))
    scheme = BDF2()
    assert scheme.n_prev_solutions == 1 and scheme.has_embedded_error


def test_crank_nicolson_self_starts_as_euler():
    g_minus = torch.tensor([0.5])
    live = _step([0.1], [0.01])
    out = CrankNicolson().build(SchemeInputs(g_minus, live, dlogx=0.2))
    torch.testing.assert_close(out.g_target, g_minus + 0.2 * live.step_term)
    assert out.err is None


def test_crank_nicolson_second_rung_matches_bdf2():
    """With only one snapshot CN routes through the same BDF2 rung, bit for bit."""
    g_minus = torch.tensor([0.5, 1.0])
    g_prev = torch.tensor([0.4, 0.9])
    live = _step([0.1, -0.2], [0.01, 0.02])
    inp = SchemeInputs(g_minus, live, dlogx=0.3, g_prev=g_prev, dlogx_prev=0.2)
    cn, bdf2 = CrankNicolson().build(inp), BDF2().build(inp)
    torch.testing.assert_close(cn.g_target, bdf2.g_target, rtol=0, atol=0)
    torch.testing.assert_close(cn.err, bdf2.err, rtol=0, atol=0)
    torch.testing.assert_close(cn.err_std, bdf2.err_std, rtol=0, atol=0)


def test_crank_nicolson_constant_step_coefficients():
    """Constant step: the hand-derived (cA, cB, cC) = (1.5, -2, 0.5) target, noise scale and err."""
    g_minus = torch.tensor([0.5, 1.0])
    g_prev = torch.tensor([0.45, 0.95])
    g_prev2 = torch.tensor([0.4, 0.9])
    live = _step([0.1, -0.2], [0.01, 0.02])
    h = 0.3
    cA, cB, cC = _coeffs(1.0, 1.0)
    torch.testing.assert_close(torch.tensor([cA, cB, cC]), torch.tensor([1.5, -2.0, 0.5]))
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
    torch.testing.assert_close(out.err, out.g_target - (g_minus + (g_minus - g_prev)))
    cn = CrankNicolson()
    assert cn.n_prev_solutions == 2 and cn.has_embedded_error


def test_crank_nicolson_exact_on_quadratics():
    """A quadratic g has a linear derivative, which the 3-point history fit and the trapezoidal
    rule both reproduce exactly, at any step ratios."""
    a, b, c = 0.3, -0.7, 1.1

    def g(t):
        return a + b * t + c * t * t

    def gp(t):
        return b + 2 * c * t

    for r1, r2 in [(1.0, 1.0), (1.3, 0.8), (0.75, 1.35), (1.4, 0.7)]:
        h2, h1 = 0.1, 0.1 * r2
        h = h1 * r1
        t0, t1, t2, t3 = 0.0, h2, h2 + h1, h2 + h1 + h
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
    """A cubic leaves a real defect that shrinks like h^3 under step-halving: order-2 local
    truncation, the expected sign and scale rather than zero."""

    def g(t):
        return t**3

    def gp(t):
        return 3 * t**2

    def defect(h):
        t0 = 1.0  # offset from the origin so the curvature is generic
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
    assert abs(d1) > 1e-8
    assert 6.0 < d1 / d2 < 10.0  # ~2^3 = 8


@pytest.mark.parametrize("scheme", [BDF2(), CrankNicolson()])
def test_err_std_is_the_damped_noise_scale(scheme):
    """err rides on the Patankar-damped g_target, so err_std must carry exactly the same
    1/(1+coef*kappa) -- otherwise the accuracy gate overstates its noise wherever damping bites."""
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
    assert (ratio > 100).all()
    torch.testing.assert_close(ratio, ratio[0].expand_as(ratio))  # one common denominator
