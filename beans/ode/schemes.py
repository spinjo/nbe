"""Integrator schemes for the x-evolution ODE dg/dlogx = s (g = y^2*f, s = y^2*(C/H)).

build(g_minus, live, old, *, dlogx, kappa, g_live) -> (g_target, std, err | None), each (Ns,).
live = CollisionStepTerm at the live iterate (s_{n+1}); old = OldStep at s_n from the FSAL cache.
Explicit schemes (is_explicit=True) pass `live` as a frozen stage s(g_n, x_n) instead.

Semi-implicit (Patankar): if `kappa` (relaxation rate -d(s)/d(g) >= 0) and `g_live` are given,
the implicit target becomes g_target = [history + c*h*(s_live + kappa*g_live)] / (1 + c*h*kappa),
with std/err divided by the same factor; same fixed point as the plain scheme. `kappa=None` = plain."""


def _implicit_euler_target(g_minus, live, dlogx, kappa, g_live):
    """g_{n+1} = g_n + h*s_{n+1}, with the optional Patankar rearrangement (see module docstring).
    Shared by ImplicitEuler and the CN/BDF2 self-start branch.

    std is the PLAIN scheme std, not divided by the Patankar denom: downstream gates (chi2, solve-loss,
    PI) are calibrated against the plain noise scale; the noise damping lives in g_target, not std."""
    if kappa is not None and g_live is not None:
        denom = 1.0 + dlogx * kappa
        g_target = (g_minus + dlogx * (live.step_term + kappa * g_live)) / denom
        return g_target, dlogx * live.std, None
    return g_minus + dlogx * live.step_term, dlogx * live.std, None


class IntegratorScheme:
    needs_old_node = False  # whether the stepper must supply the FSAL old node s_n
    needs_prev_solution = False  # whether the stepper must supply the previous solution g_{n-1}
    has_embedded_error = False  # whether build() returns a non-None embedded error (enables pi)
    is_explicit = (
        False  # explicit: stage evaluated at g_n only -> one collision + one GN step / x-step
    )
    order = 1

    def build(
        self,
        g_minus,
        live,
        old=None,
        *,
        dlogx,
        g_minus2=None,
        dlogx_prev=None,
        kappa=None,
        g_live=None,
    ):
        raise NotImplementedError


class ImplicitEuler(IntegratorScheme):
    """g_{n+1} = g_n + h*s_{n+1}; first-order, L-stable. The live term is the only collision."""

    needs_old_node = False
    order = 1

    def build(
        self,
        g_minus,
        live,
        old=None,
        *,
        dlogx,
        g_minus2=None,
        dlogx_prev=None,
        kappa=None,
        g_live=None,
    ):
        return _implicit_euler_target(g_minus, live, dlogx, kappa, g_live)


class CrankNicolson(IntegratorScheme):
    """g_{n+1} = g_n + (h/2)(s_n + s_{n+1}); implicit trapezoidal, 2nd-order, A-stable.

    s_n is the frozen old node (FSAL), s_{n+1} the live iterate. The embedded error (h/2)(s_{n+1}-s_n)
    is the free RK2(1) local-error estimate, with std equal to the target std (same propagation)."""

    needs_old_node = True
    has_embedded_error = True
    order = 2

    def build(
        self,
        g_minus,
        live,
        old=None,
        *,
        dlogx,
        g_minus2=None,
        dlogx_prev=None,
        kappa=None,
        g_live=None,
    ):
        if old is None:  # self-start: no predecessor yet -> one implicit-Euler step
            return _implicit_euler_target(g_minus, live, dlogx, kappa, g_live)
        half = 0.5 * dlogx
        std = half * (old.std**2 + live.std**2).sqrt()  # independent-stage MC variance
        err = half * (live.step_term - old.step_term)  # O(h^2); std == target std
        if kappa is not None and g_live is not None:
            denom = 1.0 + half * kappa  # own-f term is (h/2)*s_{n+1}; rearrange only that stage's f
            g_target = (
                g_minus + half * old.step_term + half * (live.step_term + kappa * g_live)
            ) / denom
            return g_target, std, err  # std/err PLAIN -- see _implicit_euler_target
        g_target = g_minus + half * (old.step_term + live.step_term)
        return g_target, std, err


class BDF2(IntegratorScheme):
    """2nd-order backward differentiation formula; A- and L-stable. History is the two previous
    solutions g_n, g_{n-1} (frozen networks evaluated at the resampled y), not an FSAL old node.

    Variable step (w = h_{n+1}/h_n): g_{n+1} = a*g_n + b*g_{n-1} + c*h*s_{n+1}, with
    a=(1+w)^2/(1+2w), b=-w^2/(1+2w), c=(1+w)/(1+2w); target std = c*h*live.std.

    Embedded error vs the noise-free predictor g_pred = g_n + w*(g_n - g_{n-1}): err = g_target - g_pred,
    std == target std exactly. Zero-stability needs w < 1+sqrt(2); PI's rho_grow<=1.5 guarantees it."""

    needs_old_node = False
    needs_prev_solution = True
    has_embedded_error = True
    order = 2

    def build(
        self,
        g_minus,
        live,
        old=None,
        *,
        dlogx,
        g_minus2=None,
        dlogx_prev=None,
        kappa=None,
        g_live=None,
    ):
        if g_minus2 is None or dlogx_prev is None:  # self-start: no g_{n-1} yet -> implicit Euler
            return _implicit_euler_target(g_minus, live, dlogx, kappa, g_live)
        w = dlogx / dlogx_prev
        a = (1.0 + w) ** 2 / (1.0 + 2.0 * w)
        b = -(w**2) / (1.0 + 2.0 * w)
        c = (1.0 + w) / (1.0 + 2.0 * w)
        g_pred = g_minus + w * (g_minus - g_minus2)  # noise-free linear extrapolation
        std = c * dlogx * live.std  # only the live collision term is noisy; PLAIN (see IE target)
        if kappa is not None and g_live is not None:
            denom = 1.0 + c * dlogx * kappa
            g_target = (
                a * g_minus + b * g_minus2 + c * dlogx * (live.step_term + kappa * g_live)
            ) / denom
            return g_target, std, g_target - g_pred
        g_target = a * g_minus + b * g_minus2 + c * dlogx * live.step_term
        err = g_target - g_pred  # Milne local-error estimate; std == target std
        return g_target, std, err


class ExplicitEuler(IntegratorScheme):
    """g_{n+1} = g_n + h*s_n; first-order, explicit. `live` is the frozen stage s(g_n, x_n), evaluated
    once at the previous solution (no live re-evaluation). No implicit fixed point: stability (not
    accuracy) limits the step, interval [-2, 0] on the linear model."""

    is_explicit = True
    needs_old_node = False
    order = 1

    def build(
        self,
        g_minus,
        live,
        old=None,
        *,
        dlogx,
        g_minus2=None,
        dlogx_prev=None,
        kappa=None,
        g_live=None,
    ):
        return g_minus + dlogx * live.step_term, dlogx * live.std, None  # explicit: no fixed point


class AdamsBashforth2(IntegratorScheme):
    """g_{n+1} = g_n + h*(b1*s_n + b2*s_{n-1}); 2nd-order explicit multistep (Adams-Bashforth). `live`
    is s_n = s(g_n, x_n); `old` is s_{n-1}, carried via the same FSAL old-node mechanism CN uses.

    Variable step (w = h_{n+1}/h_n): b1 = 1 + w/2, b2 = -w/2. Both stages are noisy ->
    target std = h*sqrt(b1^2*sigma_n^2 + b2^2*sigma_o^2). Self-start = one explicit-Euler step.

    Embedded error vs predictor g_pred = g_n + h*s_n: err = h*(w/2)*(s_n - s_{n-1}); its true MC std
    is smaller than target std (conservative, unlike CN/BDF2's exact equality). Stability interval
    [-1, 0]."""

    is_explicit = True
    needs_old_node = True
    has_embedded_error = True
    order = 2

    def build(
        self,
        g_minus,
        live,
        old=None,
        *,
        dlogx,
        g_minus2=None,
        dlogx_prev=None,
        kappa=None,
        g_live=None,
    ):
        if old is None or dlogx_prev is None:  # self-start: no s_{n-1} yet -> explicit Euler
            return g_minus + dlogx * live.step_term, dlogx * live.std, None
        w = dlogx / dlogx_prev
        b1, b2 = 1.0 + 0.5 * w, -0.5 * w  # variable-step AB2 (w=1 -> 3/2, -1/2)
        g_target = g_minus + dlogx * (b1 * live.step_term + b2 * old.step_term)
        std = dlogx * (b1**2 * live.std**2 + b2**2 * old.std**2).sqrt()  # both stages noisy
        err = dlogx * 0.5 * w * (live.step_term - old.step_term)  # vs the explicit-Euler predictor
        return g_target, std, err
