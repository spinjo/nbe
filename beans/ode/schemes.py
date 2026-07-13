"""Integrator schemes for the x-evolution ODE dg/dlogx = s (g = y^2*f, s = y^2*(C/H)).

A scheme assembles the per-Picard-iteration target (g_target, std) from the frozen previous solution
g_minus, the live collision step term (re-evaluated at the current iterate -- the implicit part), and
the frozen old-node step term s_n (FSAL cache, see nodes.py). At convergence it also exposes the
per-sample O(h^2) embedded local-error estimate (None for 1st-order schemes).

Explicit schemes (is_explicit=True) never re-evaluate the collision at the live iterate: the stepper
computes the stage s(g_n, x_n) once at the previous solution and passes it as `live`, then does a
single natural-gradient fit to the resulting frozen target (one collision + one GN step per x-step,
see stepper._run_step_explicit). So for an explicit scheme `live` is that frozen stage, not the live
iterate; the build algebra is identical (it only sees step terms + stds).

build(g_minus, live, old, *, dlogx) -> (g_target (Ns,), std (Ns,), err (Ns,) | None):
  - live: CollisionStepTerm at the live iterate (s_{n+1}); has .step_term, .std
  - old:  OldStep at the old node (s_n) queried from the FSAL cache; has .step_term, .std (or None)
  - std:  the step term's MC error propagated to the target, for the stepper's inverse-std weighting
  - err:  (h/2)(s_{n+1}-s_n) local-error estimate; its std equals the returned target std."""

import collections

# Coefficients of the integrated 1-D energy-balance the neff EM sector solves each step (scheme-
# consistent with the neutrino integrator). The balance assembled by the bath is
#   rho_EM(T_new) = c_n*rho_EM_n + c_nm1*rho_EM_{n-1}
#                   + h*( w_old*(src_old - coupling_old) + w_new*(src_new - coupling_new) )
# One-endpoint (theta) schemes set c_n=1, c_nm1=0; BDF2 uses the two-solution history (c_n=a, c_nm1=b,
# w_new=c) and evaluates the source only at the live endpoint (w_old=0).
EMBalance = collections.namedtuple("EMBalance", ["c_n", "c_nm1", "w_old", "w_new"])


class IntegratorScheme:
    needs_old_node = False  # whether the stepper must supply the FSAL old node s_n
    needs_prev_solution = False  # whether the stepper must supply the previous solution g_{n-1}
    has_embedded_error = False  # whether build() returns a non-None embedded error (enables pi)
    is_explicit = (
        False  # explicit: stage evaluated at g_n only -> one collision + one GN step / x-step
    )
    order = 1

    def build(self, g_minus, live, old=None, *, dlogx, g_minus2=None, dlogx_prev=None):
        raise NotImplementedError

    def em_balance(self, *, has_old, has_prev, dlogx, dlogx_prev):
        # EMBalance coefficients for the neff EM energy-balance solve (scheme-consistent quadrature of
        # the smooth 1st-order source over the step). Implemented for implicit_euler / crank_nicolson /
        # bdf2 / explicit_euler; the AB2 multistep form is not needed for neff and deliberately raises.
        raise NotImplementedError(
            f"em_balance not supported for {type(self).__name__}; use bdf2 / crank_nicolson / "
            "implicit_euler / explicit_euler"
        )


class ImplicitEuler(IntegratorScheme):
    """g_{n+1} = g_n + h*s_{n+1}; first-order, L-stable. The live term is the only collision."""

    needs_old_node = False
    order = 1

    def build(self, g_minus, live, old=None, *, dlogx, g_minus2=None, dlogx_prev=None):
        return g_minus + dlogx * live.step_term, dlogx * live.std, None

    def em_balance(self, *, has_old, has_prev, dlogx, dlogx_prev):
        return EMBalance(c_n=1.0, c_nm1=0.0, w_old=0.0, w_new=1.0)


class CrankNicolson(IntegratorScheme):
    """g_{n+1} = g_n + (h/2)(s_n + s_{n+1}); implicit trapezoidal, 2nd-order, A-stable.

    s_n is the frozen old node (FSAL), s_{n+1} the live iterate. The embedded error (h/2)(s_{n+1}-s_n)
    is the free RK2(1) local-error estimate, with std equal to the target std (same propagation)."""

    needs_old_node = True
    has_embedded_error = True
    order = 2

    def build(self, g_minus, live, old=None, *, dlogx, g_minus2=None, dlogx_prev=None):
        if old is None:  # self-start: no predecessor yet -> one implicit-Euler step
            return g_minus + dlogx * live.step_term, dlogx * live.std, None
        half = 0.5 * dlogx
        g_target = g_minus + half * (old.step_term + live.step_term)
        std = half * (old.std**2 + live.std**2).sqrt()  # independent-stage MC variance
        err = half * (live.step_term - old.step_term)  # O(h^2); std == target std
        return g_target, std, err

    def em_balance(self, *, has_old, has_prev, dlogx, dlogx_prev):
        # trapezoid on both endpoints; the coupling gets the SAME (0.5, 0.5) split as the analytic
        # source, so the EM transfer channel is quadrature-consistent with the neutrino step.
        if has_old:
            return EMBalance(c_n=1.0, c_nm1=0.0, w_old=0.5, w_new=0.5)
        return EMBalance(c_n=1.0, c_nm1=0.0, w_old=0.0, w_new=1.0)  # self-start -> implicit Euler


class BDF2(IntegratorScheme):
    """2nd-order backward differentiation formula; A- AND L-stable (damps stiff transients that CN
    rings). Its history is the two previous SOLUTIONS g_n, g_{n-1} -- frozen networks evaluated
    exactly at the resampled y (no interpolated old collision field, unlike CN's FSAL s_n).

    Variable step (w = h_{n+1}/h_n): g_{n+1} = a*g_n + b*g_{n-1} + c*h*s_{n+1} with
    a=(1+w)^2/(1+2w), b=-w^2/(1+2w), c=(1+w)/(1+2w) (a+b=1 preserves constants). Only the live
    collision term carries MC noise -> target std = c*h*live.std.

    Embedded error: the Milne estimate vs a noise-free linear-extrapolation predictor
    g_pred = g_n + w*(g_n - g_{n-1}); err = g_target - g_pred has std == target std exactly (the
    predictor is frozen-net, zero MC noise), so it slots into err like CN's estimate.

    Zero-stability needs w < 1+sqrt(2) ~ 2.414; the PI growth cap rho_grow (<= 1.5) guarantees it
    (asserted once in make_controller)."""

    needs_old_node = False
    needs_prev_solution = True
    has_embedded_error = True
    order = 2

    def build(self, g_minus, live, old=None, *, dlogx, g_minus2=None, dlogx_prev=None):
        if g_minus2 is None or dlogx_prev is None:  # self-start: no g_{n-1} yet -> implicit Euler
            return g_minus + dlogx * live.step_term, dlogx * live.std, None
        w = dlogx / dlogx_prev
        a = (1.0 + w) ** 2 / (1.0 + 2.0 * w)
        b = -(w**2) / (1.0 + 2.0 * w)
        c = (1.0 + w) / (1.0 + 2.0 * w)
        g_target = a * g_minus + b * g_minus2 + c * dlogx * live.step_term
        std = c * dlogx * live.std  # only the live collision term is noisy
        g_pred = g_minus + w * (g_minus - g_minus2)  # noise-free linear extrapolation
        err = g_target - g_pred  # Milne local-error estimate; std == target std
        return g_target, std, err

    def em_balance(self, *, has_old, has_prev, dlogx, dlogx_prev):
        # rho_EM(T_new) = a*rho_EM_n + b*rho_EM_{n-1} + c*h*(src_new - coupling_new); the source is
        # evaluated ONLY at the live endpoint, so the weight-1-on-live coupling is scheme-consistent.
        if not has_prev or dlogx_prev is None:  # self-start -> implicit Euler (matches build())
            return EMBalance(c_n=1.0, c_nm1=0.0, w_old=0.0, w_new=1.0)
        w = dlogx / dlogx_prev
        a = (1.0 + w) ** 2 / (1.0 + 2.0 * w)
        b = -(w**2) / (1.0 + 2.0 * w)
        c = (1.0 + w) / (1.0 + 2.0 * w)
        return EMBalance(c_n=a, c_nm1=b, w_old=0.0, w_new=c)


class ExplicitEuler(IntegratorScheme):
    """g_{n+1} = g_n + h*s_n; first-order, explicit. `live` is the frozen stage s(g_n, x_n) the stepper
    evaluates once at the previous solution -- same algebra as implicit Euler, but no live re-evaluation.

    Explicit: no implicit fixed point, so stability (not accuracy) limits the step -- the stability
    interval is [-2, 0] on the linear model, small on this stiff freeze-out problem."""

    is_explicit = True
    needs_old_node = False
    order = 1

    def build(self, g_minus, live, old=None, *, dlogx, g_minus2=None, dlogx_prev=None):
        return g_minus + dlogx * live.step_term, dlogx * live.std, None

    def em_balance(self, *, has_old, has_prev, dlogx, dlogx_prev):
        return EMBalance(
            c_n=1.0, c_nm1=0.0, w_old=1.0, w_new=0.0
        )  # source at the old endpoint only


class AdamsBashforth2(IntegratorScheme):
    """g_{n+1} = g_n + h*(b1*s_n + b2*s_{n-1}); 2nd-order explicit multistep (Adams-Bashforth). `live`
    is the fresh stage s_n = s(g_n, x_n); `old` is the previous stage s_{n-1}, carried between steps as
    a NodeCollision through the SAME FSAL old-node mechanism CN uses (interpolated onto the resampled y).

    Variable step (w = h_{n+1}/h_n): b1 = 1 + w/2, b2 = -w/2 (w=1 -> 3/2, -1/2). Both stages carry MC
    noise -> target std = h*sqrt(b1^2*sigma_n^2 + b2^2*sigma_o^2). Self-start (no s_{n-1} yet) is one
    explicit-Euler step.

    Embedded error vs the explicit-Euler predictor g_pred = g_n + h*s_n: err = h*(w/2)*(s_n - s_{n-1}).
    Its TRUE MC std is (w/2)*h*sqrt(sigma_n^2 + sigma_o^2), SMALLER than the returned target std used as
    the c_mc noise scale in _error_norm -> the noise interlock is conservative here (CN/BDF2 have exact
    equality). Explicit stability interval [-1, 0] (tighter than explicit Euler's): with pi the error
    signal does not see the stability boundary, so near stiffness pi leans on the divergence/cfl reject
    + retry path rather than the accuracy estimate."""

    is_explicit = True
    needs_old_node = True
    has_embedded_error = True
    order = 2

    def build(self, g_minus, live, old=None, *, dlogx, g_minus2=None, dlogx_prev=None):
        if old is None or dlogx_prev is None:  # self-start: no s_{n-1} yet -> explicit Euler
            return g_minus + dlogx * live.step_term, dlogx * live.std, None
        w = dlogx / dlogx_prev
        b1, b2 = 1.0 + 0.5 * w, -0.5 * w  # variable-step AB2 (w=1 -> 3/2, -1/2)
        g_target = g_minus + dlogx * (b1 * live.step_term + b2 * old.step_term)
        std = dlogx * (b1**2 * live.std**2 + b2**2 * old.std**2).sqrt()  # both stages noisy
        err = dlogx * 0.5 * w * (live.step_term - old.step_term)  # vs the explicit-Euler predictor
        return g_target, std, err
