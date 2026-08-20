"""Integrator schemes for the x-evolution ODE dg/dlogx = s (g = y^2*f, s = y^2*(C/H)).

build(SchemeInputs) -> SchemeTarget, every field (Ns,). The committed snapshots g_minus = g_n,
g_prev = g_{n-1}, g_prev2 = g_{n-2} are frozen fitted networks evaluated at the live step's freshly
resampled y -- no old-time collision evaluation, no interpolation -- carried alongside the step sizes
dlogx_prev, dlogx_prev2 that produced them. BDF2 differences g_prev, CrankNicolson also g_prev2;
missing history self-starts one rung lower.

Semi-implicit (Patankar): given `kappa` (relaxation rate -d(s)/d(g) >= 0) and `g_live`, the target
becomes [history + coef*(s_live + kappa*g_live)] / (1 + coef*kappa), the same fixed point as the
plain scheme.

`err_std` is the target's own MC fluctuation, i.e. after the Patankar denominator. Every gate that
compares a residual against g_target -- the accuracy norm, the chi2 accept, the fres signal -- uses it.
"""

from collections import namedtuple
from dataclasses import dataclass

import torch

# One species' frozen previous solution, the multistep history carry (BDF2, CrankNicolson).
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
    """One step's Picard target, its embedded error (None on a 1st-order rung) and their noise scale."""

    g_target: torch.Tensor
    err: torch.Tensor | None
    err_std: torch.Tensor


def _assemble(inp, history, coef, predictor=None):
    """g_target = history + coef*s_live, rearranged if the Patankar inputs are armed. Only the live
    collision term is noisy, so the target's plain noise scale is coef*live.std."""
    std = coef * inp.live.std
    if inp.kappa is None or inp.g_live is None:
        g_target, err_std = history + coef * inp.live.step_term, std
    else:
        denom = 1.0 + coef * inp.kappa
        g_target = (history + coef * (inp.live.step_term + inp.kappa * inp.g_live)) / denom
        err_std = std / denom
    return SchemeTarget(g_target, None if predictor is None else g_target - predictor, err_std)


def _euler_terms(inp):
    return inp.g_minus, inp.dlogx, None


def _euler_weights(inp):
    return (1.0, 0.0, 0.0), inp.dlogx


def _bdf2_coefficients(inp):
    # w = h_{n+1}/h_n; a=(1+w)^2/(1+2w), b=-w^2/(1+2w), c=(1+w)/(1+2w), and a+b == 1 exactly
    w = inp.dlogx / inp.dlogx_prev
    return (1.0 + w) ** 2 / (1.0 + 2.0 * w), -(w**2) / (1.0 + 2.0 * w), (1.0 + w) / (1.0 + 2.0 * w)


def _bdf2_terms(inp):
    """(history, coef, predictor) of the variable-step BDF2 target, w = h_{n+1}/h_n:
    g_{n+1} = a*g_n + b*g_{n-1} + c*h*s_{n+1}.
    The predictor is the noise-free linear extrapolation of the two snapshots."""
    a, b, c = _bdf2_coefficients(inp)
    history = a * inp.g_minus + b * inp.g_prev
    predictor = inp.g_minus + (inp.dlogx / inp.dlogx_prev) * (inp.g_minus - inp.g_prev)
    return history, c * inp.dlogx, predictor


def _bdf2_weights(inp):
    a, b, c = _bdf2_coefficients(inp)
    return (a, b, 0.0), c * inp.dlogx


def _crank_nicolson_coefficients(inp):
    # r1 = h_{n+1}/h_n, r2 = h_n/h_{n-1}; h*stilde_n = cA*g_n + cB*g_{n-1} + cC*g_{n-2}. The
    # coefficients are dimensionless and cA+cB+cC == 0 exactly, so the history weight sums to 1.
    r1 = inp.dlogx / inp.dlogx_prev
    r2 = inp.dlogx_prev / inp.dlogx_prev2
    return r1 * (2.0 * r2 + 1.0) / (r2 + 1.0), -r1 * (r2 + 1.0), r1 * r2**2 / (r2 + 1.0)


def _crank_nicolson_terms(inp):
    """(history, coef, predictor) of the solution-history Crank-Nicolson target; the predictor is
    BDF2's."""
    cA, cB, cC = _crank_nicolson_coefficients(inp)
    history = inp.g_minus + 0.5 * (cA * inp.g_minus + cB * inp.g_prev + cC * inp.g_prev2)
    predictor = inp.g_minus + (inp.dlogx / inp.dlogx_prev) * (inp.g_minus - inp.g_prev)
    return history, 0.5 * inp.dlogx, predictor


def _crank_nicolson_weights(inp):
    cA, cB, cC = _crank_nicolson_coefficients(inp)
    return (1.0 + 0.5 * cA, 0.5 * cB, 0.5 * cC), 0.5 * inp.dlogx


def _rung(inp, n_prev):
    """(terms, weights) of the highest rung this step's history supports, self-starting downward."""
    if n_prev < 1 or inp.g_prev is None or inp.dlogx_prev is None:
        return _euler_terms, _euler_weights
    if n_prev < 2 or inp.g_prev2 is None or inp.dlogx_prev2 is None:
        return _bdf2_terms, _bdf2_weights
    return _crank_nicolson_terms, _crank_nicolson_weights


class IntegratorScheme:
    """The rung ladder is shared; a scheme is its `n_prev_solutions` and its error advertisement.
    The base itself is the implicit-Euler rung."""

    n_prev_solutions = 0  # committed snapshots (g_{n-1}, g_{n-2}, ...) the scheme consumes
    # whether build() returns a non-None err (enables pi) ONCE the history rungs are filled: the
    # self-start rungs return None, and run_step skips the accuracy gate for those opening steps
    has_embedded_error = False
    # order of the EMBEDDED ERROR (err ~ h^(error_order+1)), the PI controller's exponent -- NOT the
    # advancing scheme's own order
    error_order = 1

    def build(self, inp: SchemeInputs) -> SchemeTarget:
        terms, _ = _rung(inp, self.n_prev_solutions)
        return _assemble(inp, *terms(inp))

    def history_weights(self, inp: SchemeInputs):
        """(w_minus, w_prev, w_prev2, coef) of the same rung build() takes:
        g_target = w_minus*g_minus + w_prev*g_prev + w_prev2*g_prev2 + coef*s, before any Patankar
        rearrangement. Every moment is linear in g, so a bath coupled through this species reads the
        committed flux off the fit change -- [moment(fit) - moment(history)]/coef -- with no MC
        ratio and no discretization of the condition."""
        _, weights = _rung(inp, self.n_prev_solutions)
        (w_minus, w_prev, w_prev2), coef = weights(inp)
        return w_minus, w_prev, w_prev2, coef


class ImplicitEuler(IntegratorScheme):
    """g_{n+1} = g_n + h*s_{n+1}; first-order, L-stable. The live term is the only collision."""


class CrankNicolson(IntegratorScheme):
    """Solution-history Crank-Nicolson: g_{n+1} = g_n + (h/2)*(s_{n+1} + stilde_n), where stilde_n is
    the derivative at t_n of the quadratic through the three committed snapshots -- i.e. the BDF2
    differentiation formula applied at the OLD node, so no old-time collision evaluation is needed.
    Order 2, A(79deg)-stable with damping -> 0 at stiff infinity. Zero-stable only for step ratios
    <= 1.5, which PI's rho_grow must respect. Self-starts one rung per missing snapshot: implicit
    Euler, then BDF2."""

    n_prev_solutions = 2
    has_embedded_error = True


class BDF2(IntegratorScheme):
    """2nd-order backward differentiation formula; A- and L-stable. History is the two previous
    solutions g_n, g_{n-1}, not an FSAL old node; it self-starts as implicit Euler. Zero-stability
    needs w < 1+sqrt(2), which PI's rho_grow <= 1.5 guarantees."""

    n_prev_solutions = 1
    has_embedded_error = True
