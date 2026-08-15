"""T2b-d of NEFF_MIXING_PLAN.md: the matrix-relaxation branch of the semi-implicit schemes.

The decisive test is the stiff rotation toy (T2b): with h*omega ~ 1e4 the L-stable BDF2 must land
on the quasi-static attractor while Crank-Nicolson rings undamped -- the reason a coupled sector
pins the scheme to BDF2 (§4.1). A separate test pins the sign convention K = -d(s)/dg through the
Picard contraction, which is where the sign is actually visible.
"""

import math
from dataclasses import dataclass

import pytest
import torch

from beans.ode.schemes import (
    BDF2,
    CrankNicolson,
    ImplicitEuler,
    SchemeInputs,
    _relax_apply,
    _relax_noise,
    _relax_solve,
)


@dataclass
class _Live:
    step_term: torch.Tensor
    std: torch.Tensor


@pytest.fixture(autouse=True)
def dtype64():
    torch.set_default_dtype(torch.float64)
    yield


def _rotation_K(omega, damping, batch=1):
    """K for the 2-vector (R, I) of one pair: rotation at `omega` plus isotropic damping `damping`.
    Matches Omega + D of §4.1 restricted to a single off-diagonal pair."""
    K = torch.tensor([[damping, -omega], [omega, damping]]).expand(batch, 2, 2).clone()
    return K


def _attractor(K, source):
    # the quasi-static state K g = s
    return torch.linalg.solve(K, source.unsqueeze(-1)).squeeze(-1)


def test_relax_helpers_agree_with_the_scalar_branch():
    g = torch.tensor([[2.0, -3.0]])
    kappa_scalar = torch.tensor([5.0, 5.0]).reshape(1, 2)
    K = torch.diag(torch.tensor([5.0, 5.0])).expand(1, 2, 2)
    assert torch.allclose(_relax_apply(K, g), _relax_apply(kappa_scalar, g))
    rhs = torch.tensor([[1.0, 7.0]])
    assert torch.allclose(_relax_solve(K, rhs, 0.3), _relax_solve(kappa_scalar, rhs, 0.3))
    std = torch.tensor([[0.4, 0.9]])
    assert torch.allclose(_relax_noise(K, std, 0.3), _relax_noise(kappa_scalar, std, 0.3))
    # a std is a norm: a rotating K must not turn it negative (_relax_solve would)
    assert bool((_relax_noise(_rotation_K(60.0, 1.0), std, 0.4) > 0).all())


def test_matrix_branch_reduces_to_the_scalar_branch_at_zero_rotation():
    # osc_scale=0 -> Omega = 0 -> K diagonal: the matrix code path must reproduce the scalar one
    torch.manual_seed(0)
    g_minus = torch.randn(4, 2)
    g_live = torch.randn(4, 2)
    d = torch.rand(4, 2) * 30.0
    live = _Live(torch.randn(4, 2), torch.rand(4, 2))
    for scheme in (ImplicitEuler(), BDF2()):
        scalar = scheme.build(
            SchemeInputs(
                g_minus,
                live,
                dlogx=0.3,
                g_prev=g_minus * 0.9,
                dlogx_prev=0.25,
                kappa=d,
                g_live=g_live,
            )
        )
        matrix = scheme.build(
            SchemeInputs(
                g_minus,
                live,
                dlogx=0.3,
                g_prev=g_minus * 0.9,
                dlogx_prev=0.25,
                kappa=torch.diag_embed(d),
                g_live=g_live,
            )
        )
        assert torch.allclose(scalar.g_target, matrix.g_target, rtol=1e-13)
        assert torch.allclose(scalar.err_std, matrix.err_std, rtol=1e-13)
        if scalar.err is None:  # implicit Euler self-starts without an embedded error
            assert matrix.err is None
        else:
            assert torch.allclose(scalar.err, matrix.err, rtol=1e-13)


def test_fixed_point_is_unchanged_by_the_matrix_rearrangement():
    # at Picard convergence (g_live == g_target) the K terms cancel: g_t = hist + c*h*s_live
    torch.manual_seed(1)
    K = _rotation_K(1e3, 40.0)
    g_minus, g_prev = torch.randn(1, 2), torch.randn(1, 2)
    s = torch.randn(1, 2)
    live = _Live(s, torch.zeros(1, 2))
    h, h_prev = 0.2, 0.2
    w = h / h_prev
    a = (1 + w) ** 2 / (1 + 2 * w)
    b = -(w**2) / (1 + 2 * w)
    c = (1 + w) / (1 + 2 * w)
    plain = a * g_minus + b * g_prev + c * h * s
    # feed g_live = the plain target: the rearranged form must return it unchanged
    got = BDF2().build(
        SchemeInputs(
            g_minus, live, dlogx=h, g_prev=g_prev, dlogx_prev=h_prev, kappa=K, g_live=plain
        )
    )
    assert torch.allclose(got.g_target, plain, atol=1e-10 * float(plain.abs().max()))


def _march(scheme, K, source, steps, h, g0, n_picard=3):
    """Fixed-step march of dg/dt = source - K g under the semi-implicit rearrangement, warm-started
    at the previous solution (the stepper's own pattern). Carries the two committed snapshots the
    multistep schemes need, so CrankNicolson actually reaches its full 3-snapshot form."""
    g, hist_prev, out = g0.clone(), [], [g0.clone()]
    for _ in range(steps):
        g_live = g.clone()
        for _ in range(n_picard):
            live = _Live(source - _relax_apply(K, g_live), torch.zeros_like(source))
            g_live = scheme.build(
                SchemeInputs(
                    g,
                    live,
                    dlogx=h,
                    g_prev=hist_prev[0] if len(hist_prev) > 0 else None,
                    dlogx_prev=h if len(hist_prev) > 0 else None,
                    g_prev2=hist_prev[1] if len(hist_prev) > 1 else None,
                    dlogx_prev2=h if len(hist_prev) > 1 else None,
                    kappa=K,
                    g_live=g_live,
                )
            ).g_target
        hist_prev = [g, *hist_prev][:2]
        g = g_live
        out.append(g.clone())
    return torch.stack(out)


def _trapezoid_march(K, source, steps, h, g0):
    """The textbook Crank-Nicolson update for dg/dt = source - K g, solved exactly:
    (1 + hK/2) g_{n+1} = (1 - hK/2) g_n + h*source. Written here rather than through the production
    scheme, which REFUSES a matrix kappa -- this is the reference that shows why."""
    m = K.shape[-1]
    eye = torch.eye(m, dtype=K.dtype, device=K.device)
    lhs, rhs_op = eye + 0.5 * h * K, eye - 0.5 * h * K
    g, out = g0.clone(), [g0.clone()]
    for _ in range(steps):
        rhs = (rhs_op @ g.unsqueeze(-1)).squeeze(-1) + h * source
        g = torch.linalg.solve(lhs, rhs.unsqueeze(-1)).squeeze(-1)
        out.append(g.clone())
    return torch.stack(out)


def test_stiff_rotation_toy_bdf2_damps_where_crank_nicolson_rings():
    omega, damping, h = 1e4, 50.0, 1.0  # h*omega = 1e4: deep in the unresolved-rotation regime
    K = _rotation_K(omega, damping)
    source = torch.tensor([[1.0, 0.0]])
    attractor = _attractor(K, source)
    g0 = attractor + torch.tensor([[0.5, -0.5]])  # start off the attractor

    bdf2 = _march(BDF2(), K, source, steps=60, h=h, g0=g0)
    cn = _trapezoid_march(K, source, steps=60, h=h, g0=g0)

    off_b = (bdf2 - attractor).norm(dim=-1).reshape(-1)
    off_c = (cn - attractor).norm(dim=-1).reshape(-1)
    start = float(off_b[0])
    # BDF2 projects onto the quasi-static attractor essentially in one step and stays there
    assert float(off_b[1]) < 1e-3 * start
    assert float(off_b[-1]) < 1e-3 * start
    # CN keeps the transient alive: |R(i w)| -> 1 as h*omega -> inf, so the tail is still O(the
    # initial offset) after 60 steps -- exactly the undamped ringing the sector cannot tolerate
    assert float(off_c[-1]) > 0.3 * start
    assert float(off_c[-1]) > 1e3 * float(off_b[-1])


def test_crank_nicolson_amplification_is_unit_on_the_imaginary_axis():
    # the analytic statement behind the veto: |(1 - z/2)/(1 + z/2)| == 1 for z = i*theta, while
    # BDF2's |1/(1 + 2z/3 ... )| -> 0. Measured on the rotation matrix itself.
    for h_omega in (1e2, 1e4, 1e6):
        K = _rotation_K(h_omega, 0.0)[0]
        eye = torch.eye(2, dtype=K.dtype)
        R_cn = torch.linalg.solve(eye + 0.5 * K, eye - 0.5 * K)
        assert float(torch.linalg.matrix_norm(R_cn, 2)) == pytest.approx(1.0, rel=1e-10)
        R_ie = torch.linalg.solve(eye + K, eye)  # L-stable rung: |R| ~ 1/(h*omega)
        assert float(torch.linalg.matrix_norm(R_ie, 2)) < 2.0 / h_omega


def test_wrong_K_sign_destroys_the_picard_contraction():
    """K = -d(s)/dg is what makes the Picard map contractive at h*omega >> 1 (§4.3).

    For an exactly linear RHS the rearrangement cancels K identically, so the sign is invisible
    there -- it shows up on the ITERATION PATH. With a nonlinear piece the correct sign damps the
    residual by ~1/(1+h*|K|), the flipped one amplifies it by ~h*|K|.
    """
    omega, damping, h = 1e4, 50.0, 1.0
    K = _rotation_K(omega, damping)
    source = torch.tensor([[1.0, 0.0]])
    beta = 0.3

    def contraction(K_used):
        g_minus = torch.tensor([[0.10, -0.05]])
        g_live = g_minus + torch.tensor([[1e-3, 1e-3]])
        ratios = []
        for _ in range(4):
            s_live = (
                source
                - _relax_apply(K, g_live)
                - beta * g_live * (g_live * g_live).sum(-1, keepdim=True)
            )
            live = _Live(s_live, torch.zeros_like(source))
            g_new = (
                ImplicitEuler()
                .build(SchemeInputs(g_minus, live, dlogx=h, kappa=K_used, g_live=g_live))
                .g_target
            )
            ratios.append(float((g_new - g_live).norm()))
            g_live = g_new
        return ratios

    good, bad = contraction(K), contraction(-K)
    assert good[-1] < 1e-3 * good[0], f"correct sign must contract, got {good}"
    # the flipped sign's asymptotic per-iterate amplification is exactly 2 at |hK| >> 1
    assert bad[-1] > 4.0 * bad[0], f"flipped sign must be non-contractive, got {bad}"


def test_crank_nicolson_refuses_a_matrix_kappa_outright():
    K = _rotation_K(1.0, 1.0)
    g = torch.zeros(1, 2)
    live = _Live(torch.zeros(1, 2), torch.zeros(1, 2))
    with pytest.raises(AssertionError, match="L-stable"):
        CrankNicolson().build(
            SchemeInputs(
                g,
                live,
                dlogx=0.1,
                g_prev=g,
                dlogx_prev=0.1,
                g_prev2=g,
                dlogx_prev2=0.1,
                kappa=K,
                g_live=g,
            )
        )


def test_scheme_l_stability_flags():
    assert ImplicitEuler().l_stable and BDF2().l_stable
    assert not CrankNicolson().l_stable


def test_one_plus_hK_is_well_conditioned_at_extreme_stiffness():
    # §4.2: Omega is antisymmetric in the trace basis, so the field of values of K has Re >= 0 and
    # the eigenvalues of 1 + c*h*K have Re >= 1 -- invertible at any h*omega.
    for h_omega in (1e0, 1e3, 1e5, 1e8):
        K = _rotation_K(h_omega, 0.0)[0]
        M = torch.eye(2) + K
        assert float(torch.linalg.cond(M)) < 3.0 * math.sqrt(1.0 + h_omega**2)
        assert float(torch.linalg.eigvals(M).real.min()) >= 1.0 - 1e-12
