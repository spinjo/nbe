"""Integrator schemes for the x-evolution ODE dg/dlogx = s (g = y^2*f, s = y^2*(C/H)).

build(SchemeInputs) -> SchemeTarget, every field (Ns,). The committed snapshots g_minus = g_n,
g_prev = g_{n-1}, g_prev2 = g_{n-2} are frozen fitted networks evaluated at the live step's freshly
resampled y -- no old-time collision evaluation, no interpolation -- carried alongside the step
sizes dlogx_prev, dlogx_prev2 that produced them. A missing snapshot self-starts one rung lower.
"""

from collections import namedtuple
from dataclasses import dataclass

import torch

# One species' frozen previous solution, the multistep history carry.
# params: theta-dependent; consts: theta-independent.
FrozenSolution = namedtuple("FrozenSolution", ["params", "consts"])


@dataclass(frozen=True)
class SchemeInputs:
    """One step's inputs for IntegratorScheme.build; every scheme reads the subset it needs."""

    g_minus: torch.Tensor
    live: object  # CollisionStepTerm at the live iterate
    dlogx: float
    g_prev: torch.Tensor | None = None
    dlogx_prev: float | None = None
    g_prev2: torch.Tensor | None = None
    dlogx_prev2: float | None = None
    kappa: torch.Tensor | None = None
    g_live: torch.Tensor | None = None


@dataclass(frozen=True)
class SchemeTarget:
    """One step's Picard target, its embedded error (None on a 1st-order rung) and the noise scale
    both are measured against."""

    g_target: torch.Tensor
    err: torch.Tensor | None
    err_std: torch.Tensor


# A rung maps one step's inputs to ((w_minus, w_prev, w_prev2), coef) with
# g_target = w_minus*g_minus + w_prev*g_prev + w_prev2*g_prev2 + coef*s_live; the weights sum to 1.


def _euler(inp):
    return (1.0, 0.0, 0.0), inp.dlogx


def _bdf2(inp):
    # g_{n+1} = a*g_n + b*g_{n-1} + c*h*s_{n+1} at w = h_{n+1}/h_n, with a + b == 1 exactly
    w = inp.dlogx / inp.dlogx_prev
    a = (1.0 + w) ** 2 / (1.0 + 2.0 * w)
    b = -(w**2) / (1.0 + 2.0 * w)
    c = (1.0 + w) / (1.0 + 2.0 * w)
    return (a, b, 0.0), c * inp.dlogx


def _crank_nicolson(inp):
    # h*stilde_n = cA*g_n + cB*g_{n-1} + cC*g_{n-2} at r1 = h_{n+1}/h_n, r2 = h_n/h_{n-1}. The
    # coefficients are dimensionless and cA+cB+cC == 0 exactly.
    r1 = inp.dlogx / inp.dlogx_prev
    r2 = inp.dlogx_prev / inp.dlogx_prev2
    cA = r1 * (2.0 * r2 + 1.0) / (r2 + 1.0)
    cB = -r1 * (r2 + 1.0)
    cC = r1 * r2**2 / (r2 + 1.0)
    return (1.0 + 0.5 * cA, 0.5 * cB, 0.5 * cC), 0.5 * inp.dlogx


def _rung(inp, n_prev):
    """The highest rung this step's history supports, self-starting downward."""
    if n_prev < 1 or inp.g_prev is None or inp.dlogx_prev is None:
        return _euler
    if n_prev < 2 or inp.g_prev2 is None or inp.dlogx_prev2 is None:
        return _bdf2
    return _crank_nicolson


class IntegratorScheme:
    """The rung ladder is shared; a scheme is its n_prev_solutions. The base is the implicit-Euler
    rung."""

    n_prev_solutions = 0  # committed snapshots (g_{n-1}, g_{n-2}, ...) the scheme consumes
    # order of the embedded error (err ~ h^(error_order+1)), the PI controller's exponent, not the
    # advancing scheme's own order
    error_order = 1

    @property
    def has_embedded_error(self):
        """Whether build returns a non-None err once the history rungs are filled; the self-start
        rungs return None and run_step skips the accuracy gate for those opening steps."""
        return self.n_prev_solutions > 0

    def build(self, inp: SchemeInputs) -> SchemeTarget:
        """g_target = history + coef*s_live, rearranged if the Patankar inputs are armed: with kappa
        (relaxation rate -d(s)/d(g) >= 0) and g_live it becomes
        [history + coef*(s_live + kappa*g_live)] / (1 + coef*kappa), the same fixed point.

        Only the live collision term is noisy, so err_std is coef*live.std through that same
        denominator -- every gate comparing a residual against g_target reads it. err differences
        the target against the noise-free linear extrapolation of the two newest snapshots."""
        rung = _rung(inp, self.n_prev_solutions)
        (w_minus, w_prev, w_prev2), coef = rung(inp)
        history = w_minus * inp.g_minus
        # a zero weight means the rung does not read that snapshot, which may then be None
        if w_prev:
            history = history + w_prev * inp.g_prev
        if w_prev2:
            history = history + w_prev2 * inp.g_prev2

        std = coef * inp.live.std
        if inp.kappa is None or inp.g_live is None:
            g_target, err_std = history + coef * inp.live.step_term, std
        else:
            denom = 1.0 + coef * inp.kappa
            g_target = (history + coef * (inp.live.step_term + inp.kappa * inp.g_live)) / denom
            err_std = std / denom

        err = None
        if rung is not _euler:
            predictor = inp.g_minus + (inp.dlogx / inp.dlogx_prev) * (inp.g_minus - inp.g_prev)
            err = g_target - predictor
        return SchemeTarget(g_target, err, err_std)

    def history_weights(self, inp: SchemeInputs):
        """(w_minus, w_prev, w_prev2, coef) of the same rung build takes, before any Patankar
        rearrangement. Every moment is linear in g, so a bath coupled through this species reads the
        committed flux off the fit change -- [moment(fit) - moment(history)]/coef -- with no MC
        ratio and no discretization of the condition."""
        (w_minus, w_prev, w_prev2), coef = _rung(inp, self.n_prev_solutions)(inp)
        return w_minus, w_prev, w_prev2, coef


class ImplicitEuler(IntegratorScheme):
    """g_{n+1} = g_n + h*s_{n+1}; first-order, L-stable."""


class CrankNicolson(IntegratorScheme):
    """Solution-history Crank-Nicolson: g_{n+1} = g_n + (h/2)*(s_{n+1} + stilde_n), where
    stilde_n is the derivative at t_n of the quadratic through the three snapshots. Order 2,
    A(79deg)-stable with damping -> 0 at stiff infinity, zero-stable only for step ratios <= 1.5,
    which pi's rho_grow must respect."""

    n_prev_solutions = 2


class BDF2(IntegratorScheme):
    """2nd-order backward differentiation formula over the two previous solutions; A- and
    L-stable. Zero-stability needs w < 1+sqrt(2), which pi's rho_grow <= 1.5 guarantees."""

    n_prev_solutions = 1
