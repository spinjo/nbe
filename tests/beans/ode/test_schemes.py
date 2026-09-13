"""Integrator schemes: target assembly, history weights and embedded error for BDF2 and CN."""

import pytest
import torch

from beans.ode import IntegratorScheme, SchemeInputs

from .conftest import Step


def _step(step_term, std):
    t = torch.tensor(step_term)
    return Step(step_term=t, std=torch.tensor(std), c_over_h=t)


def _coeffs(r1, r2):
    cA = r1 * (2 * r2 + 1) / (r2 + 1)
    cB = -r1 * (r2 + 1)
    cC = r1 * r2**2 / (r2 + 1)
    return cA, cB, cC


def _step_t(step_term, std, kappa=None):
    return Step(step_term=step_term, std=std, c_over_h=step_term, kappa=kappa)


def test_implicit_euler_target_exact():
    """Implicit Euler builds g_minus + h*s_live with the live term's own noise and no err."""
    g_minus = torch.tensor([0.5, 1.0, 2.0])
    live = _step([0.1, -0.2, 0.3], [0.01, 0.02, 0.03])
    out = IntegratorScheme("implicit_euler").build(SchemeInputs(g_minus, live, dlogx=0.25))
    torch.testing.assert_close(out.g_target, g_minus + 0.25 * live.step_term, rtol=0, atol=0)
    torch.testing.assert_close(out.err_std, 0.25 * live.std, rtol=0, atol=0)
    assert out.err is None


@pytest.mark.parametrize("scheme", [IntegratorScheme("bdf2"), IntegratorScheme("crank_nicolson")])
def test_self_starts_as_euler(scheme):
    """With no previous solution the higher schemes take an implicit-Euler step and no err."""
    g_minus = torch.tensor([0.5, 1.0])
    live = _step([0.1, -0.2], [0.01, 0.02])
    out = scheme.build(SchemeInputs(g_minus, live, dlogx=0.2))
    torch.testing.assert_close(out.g_target, g_minus + 0.2 * live.step_term)
    torch.testing.assert_close(out.err_std, 0.2 * live.std)
    assert out.err is None


def test_bdf2_err_is_the_extrapolation_defect():
    """BDF2 differences its target against the linear extrapolation, and scales the live noise."""
    g_minus = torch.tensor([0.5, 1.0])
    g_prev = torch.tensor([0.4, 0.9])
    live = _step([0.1, -0.2], [0.01, 0.02])
    for h, h_prev in [(0.3, 0.3), (0.3, 0.2)]:
        w = h / h_prev
        out = IntegratorScheme("bdf2").build(
            SchemeInputs(g_minus, live, dlogx=h, g_prev=g_prev, dlogx_prev=h_prev)
        )
        torch.testing.assert_close(out.err, out.g_target - (g_minus + w * (g_minus - g_prev)))
        coef = IntegratorScheme("bdf2").history_weights(h, h_prev, None)[3]
        torch.testing.assert_close(out.err_std, coef * live.std)


def test_crank_nicolson_second_rung_matches_bdf2():
    """With only one snapshot CN routes through the same BDF2 rung, bit for bit."""
    g_minus = torch.tensor([0.5, 1.0])
    g_prev = torch.tensor([0.4, 0.9])
    live = _step([0.1, -0.2], [0.01, 0.02])
    inp = SchemeInputs(g_minus, live, dlogx=0.3, g_prev=g_prev, dlogx_prev=0.2)
    cn, bdf2 = IntegratorScheme("crank_nicolson").build(inp), IntegratorScheme("bdf2").build(inp)
    torch.testing.assert_close(cn.g_target, bdf2.g_target, rtol=0, atol=0)
    torch.testing.assert_close(cn.err, bdf2.err, rtol=0, atol=0)
    torch.testing.assert_close(cn.err_std, bdf2.err_std, rtol=0, atol=0)


def test_crank_nicolson_constant_step_coefficients():
    """Constant step: the hand-derived history coefficients, noise scale and err."""
    g_minus = torch.tensor([0.5, 1.0])
    g_prev = torch.tensor([0.45, 0.95])
    g_prev2 = torch.tensor([0.4, 0.9])
    live = _step([0.1, -0.2], [0.01, 0.02])
    h = 0.3
    cA, cB, cC = _coeffs(1.0, 1.0)
    out = IntegratorScheme("crank_nicolson").build(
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
        g_prev2, g_prev, g_minus = (
            torch.tensor([g(t0)]),
            torch.tensor([g(t1)]),
            torch.tensor([g(t2)]),
        )
        live = _step([gp(t3)], [0.0])  # exact derivative, zero noise
        out = IntegratorScheme("crank_nicolson").build(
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
    """A cubic leaves a defect that shrinks like h^3 under step-halving, as order 2 requires."""

    def g(t):
        return t**3

    def gp(t):
        return 3 * t**2

    def defect(h):
        t0 = 1.0  # offset from the origin so the curvature is generic
        t1, t2, t3 = t0 + h, t0 + 2 * h, t0 + 3 * h
        live = _step([gp(t3)], [0.0])
        out = IntegratorScheme("crank_nicolson").build(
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


@pytest.mark.parametrize(
    "scheme",
    [
        IntegratorScheme("implicit_euler"),
        IntegratorScheme("bdf2"),
        IntegratorScheme("crank_nicolson"),
    ],
)
def test_history_weights_reproduce_the_target_the_scheme_builds(scheme):
    """The weights reconstruct build's target on every rung, self-starts included, and sum to 1."""
    torch.manual_seed(0)
    n = 6
    g_minus, g_prev, g_prev2 = (torch.randn(n) for _ in range(3))
    step = torch.randn(n)
    live = type("L", (), {"step_term": step, "std": torch.zeros(n), "kappa": None})()
    for prev, prev2 in ((None, None), (g_prev, None), (g_prev, g_prev2)):
        inp = SchemeInputs(
            g_minus,
            live,
            0.1,
            g_prev=prev,
            dlogx_prev=None if prev is None else 0.08,
            g_prev2=prev2,
            dlogx_prev2=None if prev2 is None else 0.07,
        )
        w_m, w_p, w_p2, coef = scheme.history_weights(inp.dlogx, inp.dlogx_prev, inp.dlogx_prev2)
        history = w_m * g_minus
        if prev is not None:
            history = history + w_p * g_prev
        if prev2 is not None:
            history = history + w_p2 * g_prev2
        assert torch.allclose(scheme.build(inp).g_target, history + coef * step, atol=1e-12)
        # a consistent scheme reproduces a constant solution exactly
        assert w_m + (w_p if prev is not None else 0.0) + (
            w_p2 if prev2 is not None else 0.0
        ) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("scheme", [IntegratorScheme("bdf2"), IntegratorScheme("crank_nicolson")])
def test_err_std_is_the_damped_noise_scale(scheme):
    """err_std carries the same Patankar damping denominator as the target err rides on."""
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


# --- the Patankar rearrangement -----------------------------------------------------------------


def test_scheme_kappa_none_is_plain():
    """kappa=None gives the exact plain-Picard target for every implicit scheme."""
    N, h = 4, 0.1
    g_minus = torch.linspace(1.0, 2.0, N)
    live = _step_t(torch.full((N,), 0.3), torch.full((N,), 0.05))
    for sch, kw in [
        (IntegratorScheme("implicit_euler"), {}),
        (
            IntegratorScheme("crank_nicolson"),
            dict(g_prev=g_minus - 0.1, dlogx_prev=h, g_prev2=g_minus - 0.2, dlogx_prev2=h),
        ),
        (IntegratorScheme("bdf2"), dict(g_prev=g_minus - 0.1, dlogx_prev=h)),
    ]:
        plain = sch.build(SchemeInputs(g_minus, live, dlogx=h, **kw))
        also = sch.build(SchemeInputs(g_minus, live, dlogx=h, kappa=None, g_live=g_minus, **kw))
        torch.testing.assert_close(plain.g_target, also.g_target)


def test_scheme_patankar_same_fixed_point():
    """Evaluated at the converged g_live, the Patankar target equals the plain one, so the
    rearrangement leaves the fixed point unchanged."""
    N, h = 5, 0.2
    g_minus = torch.linspace(0.5, 1.5, N)
    s = torch.full((N,), 0.4)
    kappa = torch.full((N,), 3.0e3)  # deep-coupling h*kappa >> 1
    live = _step_t(s, torch.full((N,), 0.05), kappa=kappa)
    plain_target = g_minus + h * s  # implicit-Euler fixed point for a g-independent mock s
    pat = IntegratorScheme("implicit_euler").build(
        SchemeInputs(g_minus, live, dlogx=h, kappa=kappa, g_live=plain_target)
    )
    torch.testing.assert_close(pat.g_target, plain_target)


def test_scheme_patankar_drift_and_noise_are_damped_alike():
    """At g_live == g_minus the committed drift and err_std carry the same Patankar denominator,
    so the stepper's gates measure the residual against the target's own noise."""
    N, h = 3, 0.2
    g_minus = torch.linspace(0.5, 1.5, N)
    s = torch.full((N,), 0.4)
    kappa = torch.full((N,), 1.0e4)
    live = _step_t(s, torch.full((N,), 1.0), kappa=kappa)
    out = IntegratorScheme("implicit_euler").build(
        SchemeInputs(g_minus, live, dlogx=h, kappa=kappa, g_live=g_minus)
    )
    torch.testing.assert_close(out.g_target - g_minus, h * s / (1.0 + h * kappa))
    torch.testing.assert_close(out.err_std, h * live.std / (1.0 + h * kappa))
