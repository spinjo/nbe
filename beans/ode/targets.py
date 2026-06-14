"""Integrator-order targets for the x-evolution ODE, in y^2*f units (step_term = y^2*(C/H)).

A TargetBuilder encodes only the integrator ORDER; explicit-vs-implicit lives in the stepper's Picard loop.
Higher-order integrators (RK2/RK4) subclass and change only the increment formula."""


class TargetBuilder:
    def build(self, g_minus, step, dlogx):
        """(g_minus, CollisionStepTerm, dlogx) -> (g_target (Ns,), std (Ns,)); std is the step term's MC
        error scaled to the target for the stepper's inverse-std (BLUE) weighting."""
        raise NotImplementedError


class EulerTarget(TargetBuilder):
    """g_target = g_minus + dlogx * y^2*(C/H); first-order Euler increment in logx."""

    def build(self, g_minus, step, dlogx):
        g_target = g_minus + dlogx * step.step_term
        std = dlogx * step.std
        return g_target, std
