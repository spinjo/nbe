"""Integrator schemes for the x-evolution ODE dg/dlogx = s (g = y^2*f, s = y^2*(C/H)).

build(g_minus, live, *, dlogx, ...) -> (g_target, std, err | None), each (Ns,).
live = CollisionStepTerm at the live iterate (s_{n+1}). Multistep schemes (BDF2, CrankNicolson) take
the previous COMMITTED solution snapshots g_minus2 = g_n, g_minus3 = g_{n-1} -- frozen fitted
networks, evaluated at the live step's freshly resampled y (no old-time collision evaluation, no
interpolation) -- plus the step sizes dlogx_prev, dlogx_prev2 that produced them. Missing history
(start of the march, or a species with too few committed steps) self-starts one rung lower.

Semi-implicit (Patankar): if `kappa` (relaxation rate -d(s)/d(g) >= 0) and `g_live` are given,
the implicit target becomes g_target = [history + c*h*(s_live + kappa*g_live)] / (1 + c*h*kappa);
same fixed point as the plain scheme. `kappa=None` = plain. A COUPLED SECTOR passes kappa as a
(Ns, m, m) relaxation MATRIX K over its m stacked species (g is then (Ns, m)); the division becomes
one batched linear solve and nothing else changes. Only the L-stable schemes carry that branch.

No production path currently passes a matrix kappa -- the neutrino-mixing sector that motivated it
is parked (see experiments/neff/mixing_march.py). The branch is kept because it is inert for a
scalar kappa (byte-identical fast path), independently tested, and the entry point the full mixing
approach needs back. Its `l_stable` companion below is what refuses CrankNicolson for a sector.

std is always the PLAIN scheme std (never divided by the Patankar denominator): downstream gates
(chi2, solve-loss, PI) are calibrated against the plain noise scale, the noise damping lives in
g_target only. err (the embedded local-error estimate) is g_target minus a noise-free predictor, so
it inherits the Patankar damping through g_target -- intentional, keeps err/std comparable across
schemes."""

import torch


def _relax_apply(kappa, g):
    # kappa*g for a scalar rate (Ns,), K @ g for a coupled sector's relaxation MATRIX (Ns, m, m)
    if kappa.ndim < 3:
        return kappa * g
    return (kappa @ g.unsqueeze(-1)).squeeze(-1)


def _relax_solve(kappa, rhs, coef):
    # (1 + coef*kappa)^-1 rhs. The matrix branch is one batched linear solve; K's field of values
    # has Re >= 0 (the rotational part is antisymmetric in the trace basis), so 1 + coef*K is
    # uniformly invertible.
    if kappa.ndim < 3:
        return rhs / (1.0 + coef * kappa)
    eye = torch.eye(kappa.shape[-1], dtype=kappa.dtype, device=kappa.device)
    return torch.linalg.solve(eye + coef * kappa, rhs.unsqueeze(-1)).squeeze(-1)


def _implicit_euler_target(g_minus, live, dlogx, kappa, g_live):
    """g_{n+1} = g_n + h*s_{n+1}, with the optional Patankar rearrangement (see module docstring).
    Shared by ImplicitEuler and the first self-start rung of BDF2/CrankNicolson."""
    if kappa is not None and g_live is not None:
        rhs = g_minus + dlogx * (live.step_term + _relax_apply(kappa, g_live))
        return _relax_solve(kappa, rhs, dlogx), dlogx * live.std, None
    return g_minus + dlogx * live.step_term, dlogx * live.std, None


def _bdf2_target(g_minus, g_minus2, live, dlogx, dlogx_prev, kappa, g_live):
    """2nd-order backward differentiation formula target (variable step w = h_{n+1}/h_n):
    g_{n+1} = a*g_n + b*g_{n-1} + c*h*s_{n+1}, a=(1+w)^2/(1+2w), b=-w^2/(1+2w), c=(1+w)/(1+2w).
    Shared by BDF2.build and the second self-start rung of CrankNicolson."""
    w = dlogx / dlogx_prev
    a = (1.0 + w) ** 2 / (1.0 + 2.0 * w)
    b = -(w**2) / (1.0 + 2.0 * w)
    c = (1.0 + w) / (1.0 + 2.0 * w)
    g_pred = g_minus + w * (g_minus - g_minus2)  # noise-free linear extrapolation
    std = (
        c * dlogx * live.std
    )  # only the live collision term is noisy; PLAIN (see module docstring)
    if kappa is not None and g_live is not None:
        rhs = (
            a * g_minus + b * g_minus2 + c * dlogx * (live.step_term + _relax_apply(kappa, g_live))
        )
        g_target = _relax_solve(kappa, rhs, c * dlogx)
        return g_target, std, g_target - g_pred
    g_target = a * g_minus + b * g_minus2 + c * dlogx * live.step_term
    err = g_target - g_pred  # Milne local-error estimate; std == target std
    return g_target, std, err


class IntegratorScheme:
    # L-stable: |R(z)| -> 0 as Re(z) -> -inf, AND |R(i w)| < 1 on the imaginary axis. A coupled
    # sector whose relaxation matrix ROTATES needs this -- see CrankNicolson's docstring.
    l_stable = True
    needs_prev_solution = False  # whether the stepper must supply the previous solution g_{n-1}
    n_prev_solutions = 0  # how many committed snapshots (g_{n-1}, g_{n-2}, ...) the scheme consumes
    has_embedded_error = False  # whether build() returns a non-None embedded error (enables pi)
    order = 1

    def build(
        self,
        g_minus,
        live,
        *,
        dlogx,
        g_minus2=None,
        dlogx_prev=None,
        g_minus3=None,
        dlogx_prev2=None,
        kappa=None,
        g_live=None,
    ):
        raise NotImplementedError


class ImplicitEuler(IntegratorScheme):
    """g_{n+1} = g_n + h*s_{n+1}; first-order, L-stable. The live term is the only collision."""

    order = 1

    def build(
        self,
        g_minus,
        live,
        *,
        dlogx,
        g_minus2=None,
        dlogx_prev=None,
        g_minus3=None,
        dlogx_prev2=None,
        kappa=None,
        g_live=None,
    ):
        return _implicit_euler_target(g_minus, live, dlogx, kappa, g_live)


class CrankNicolson(IntegratorScheme):
    """Solution-history Crank-Nicolson: g_{n+1} = g_n + (h/2)*(s_{n+1} + stilde_n), where stilde_n is
    the derivative at t_n of the quadratic through the three committed snapshots g_n, g_{n-1}, g_{n-2}
    -- i.e. the BDF2 differentiation formula applied at the OLD node. No old-time collision
    evaluation, no interpolation: g_n/g_{n-1}/g_{n-2} are frozen fitted networks evaluated at the
    fresh y. Order 2, A(79deg)-stable with damping -> 0 at stiff infinity. Zero-stable only for step
    ratios <= 1.5 -- PI's rho_grow must respect this bound.

    Variable-step coefficients (r1 = h_{n+1}/h_n, r2 = h_n/h_{n-1}):
    h*stilde_n = cA*g_n + cB*g_{n-1} + cC*g_{n-2}, with
    cA = r1*(2*r2+1)/(r2+1), cB = -r1*(r2+1), cC = r1*r2^2/(r2+1) (cA+cB+cC == 0 exactly).

    Self-starts one rung per missing snapshot: no g_{n-1} -> implicit Euler; g_{n-1} but no g_{n-2}
    -> BDF2 (via _bdf2_target, bit-for-bit identical to BDF2.build on the same inputs).

    NOT L-stable: the trapezoidal amplification is |R(i w)| = 1, so a purely rotational mode is
    neither resolved nor damped -- it rings at the aliased frequency and every MC kick into it
    accumulates as a random walk. Fine for the scalar (real, decaying) kappa, disqualifying for a
    coupled sector's rotating K."""

    l_stable = False
    needs_prev_solution = True
    n_prev_solutions = 2
    has_embedded_error = True
    order = 2

    def build(
        self,
        g_minus,
        live,
        *,
        dlogx,
        g_minus2=None,
        dlogx_prev=None,
        g_minus3=None,
        dlogx_prev2=None,
        kappa=None,
        g_live=None,
    ):
        if g_minus2 is None or dlogx_prev is None:  # rung 1: no g_{n-1} yet -> implicit Euler
            return _implicit_euler_target(g_minus, live, dlogx, kappa, g_live)
        if g_minus3 is None or dlogx_prev2 is None:  # rung 2: no g_{n-2} yet -> BDF2
            return _bdf2_target(g_minus, g_minus2, live, dlogx, dlogx_prev, kappa, g_live)
        r1 = dlogx / dlogx_prev
        r2 = dlogx_prev / dlogx_prev2
        cA = r1 * (2.0 * r2 + 1.0) / (r2 + 1.0)
        cB = -r1 * (r2 + 1.0)
        cC = r1 * r2**2 / (r2 + 1.0)
        half = 0.5 * dlogx
        # cA/cB/cC are dimensionless (already carry the h*stilde normalization) -- 0.5*, not half*
        hist = g_minus + 0.5 * (cA * g_minus + cB * g_minus2 + cC * g_minus3)
        std = half * live.std  # only the live collision term is noisy; PLAIN (see module docstring)
        g_pred = g_minus + r1 * (g_minus - g_minus2)  # noise-free linear predictor, as BDF2
        if kappa is not None and g_live is not None:
            assert kappa.ndim < 3, (
                "CrankNicolson has no matrix-relaxation branch: |R(i w)| = 1 leaves a rotating "
                "sector's committed states ringing undamped, so a coupled sector pins the scheme "
                "to the L-stable BDF2 (NEFF_MIXING_PLAN.md §4.1)"
            )
            denom = 1.0 + half * kappa  # own-f term is (h/2)*s_{n+1}; rearrange only that stage's f
            g_target = (hist + half * (live.step_term + kappa * g_live)) / denom
            return g_target, std, g_target - g_pred
        g_target = hist + half * live.step_term
        err = g_target - g_pred
        return g_target, std, err


class BDF2(IntegratorScheme):
    """2nd-order backward differentiation formula; A- and L-stable. History is the two previous
    solutions g_n, g_{n-1} (frozen networks evaluated at the resampled y), not an FSAL old node.

    Variable step (w = h_{n+1}/h_n): g_{n+1} = a*g_n + b*g_{n-1} + c*h*s_{n+1}, with
    a=(1+w)^2/(1+2w), b=-w^2/(1+2w), c=(1+w)/(1+2w); target std = c*h*live.std.

    Embedded error vs the noise-free predictor g_pred = g_n + w*(g_n - g_{n-1}): err = g_target - g_pred,
    std == target std exactly. Zero-stability needs w < 1+sqrt(2); PI's rho_grow<=1.5 guarantees it."""

    needs_prev_solution = True
    n_prev_solutions = 1
    has_embedded_error = True
    order = 2

    def build(
        self,
        g_minus,
        live,
        *,
        dlogx,
        g_minus2=None,
        dlogx_prev=None,
        g_minus3=None,
        dlogx_prev2=None,
        kappa=None,
        g_live=None,
    ):
        if g_minus2 is None or dlogx_prev is None:  # self-start: no g_{n-1} yet -> implicit Euler
            return _implicit_euler_target(g_minus, live, dlogx, kappa, g_live)
        return _bdf2_target(g_minus, g_minus2, live, dlogx, dlogx_prev, kappa, g_live)
