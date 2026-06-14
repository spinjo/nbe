"""Integrator schemes for the x-evolution ODE dg/dlogx = s (g = y^2*f, s = y^2*(C/H)).

A scheme assembles the per-Picard-iteration target (g_target, std) from the frozen previous solution
g_minus, the live collision step term (re-evaluated at the current iterate -- the implicit part), and
the frozen old-node step term s_n (FSAL cache, see nodes.py). At convergence it also exposes the
per-sample O(h^2) embedded local-error estimate (None for 1st-order schemes).

build(g_minus, live, old, *, dlogx) -> (g_target (Ns,), std (Ns,), err (Ns,) | None):
  - live: CollisionStepTerm at the live iterate (s_{n+1}); has .step_term, .std
  - old:  OldStep at the old node (s_n) queried from the FSAL cache; has .step_term, .std (or None)
  - std:  the step term's MC error propagated to the target, for the stepper's inverse-std weighting
  - err:  (h/2)(s_{n+1}-s_n) local-error estimate; its std equals the returned target std."""


class IntegratorScheme:
    needs_old_node = False  # whether the stepper must supply the FSAL old node s_n
    order = 1

    def build(self, g_minus, live, old=None, *, dlogx):
        raise NotImplementedError


class ImplicitEuler(IntegratorScheme):
    """g_{n+1} = g_n + h*s_{n+1}; first-order, L-stable. The live term is the only collision."""

    needs_old_node = False
    order = 1

    def build(self, g_minus, live, old=None, *, dlogx):
        return g_minus + dlogx * live.step_term, dlogx * live.std, None


class CrankNicolson(IntegratorScheme):
    """g_{n+1} = g_n + (h/2)(s_n + s_{n+1}); implicit trapezoidal, 2nd-order, A-stable.

    s_n is the frozen old node (FSAL), s_{n+1} the live iterate. The embedded error (h/2)(s_{n+1}-s_n)
    is the free RK2(1) local-error estimate, with std equal to the target std (same propagation)."""

    needs_old_node = True
    order = 2

    def build(self, g_minus, live, old=None, *, dlogx):
        if old is None:  # self-start: no predecessor yet -> one implicit-Euler step
            return g_minus + dlogx * live.step_term, dlogx * live.std, None
        half = 0.5 * dlogx
        g_target = g_minus + half * (old.step_term + live.step_term)
        std = half * (old.std**2 + live.std**2).sqrt()  # independent-stage MC variance
        err = half * (live.step_term - old.step_term)  # O(h^2); std == target std
        return g_target, std, err
