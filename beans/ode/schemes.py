"""Integrator schemes for the x-evolution ODE dg/dlogx = s (g = y^2*f, s = y^2*(C/H)).

build(SchemeInputs) -> SchemeTarget, every field (Ns,). The committed snapshots g_minus = g_n,
g_prev = g_{n-1}, g_prev2 = g_{n-2} are frozen fitted networks evaluated at the live step's freshly
resampled y -- no old-time collision evaluation, no interpolation -- carried alongside the step
sizes dlogx_prev, dlogx_prev2 that produced them.
"""

import math
from dataclasses import dataclass

import torch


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
    g_live: torch.Tensor | None = None  # required with kappa


@dataclass(frozen=True)
class SchemeTarget:
    """One step's Picard target, its embedded error (None on a 1st-order rung) and the noise scale
    both are measured against."""

    g_target: torch.Tensor
    err: torch.Tensor | None
    err_std: torch.Tensor


# A rung maps one step's sizes to (w_minus, w_prev, w_prev2, coef) with
# g_target = w_minus*g_minus + w_prev*g_prev + w_prev2*g_prev2 + coef*s_live; the weights sum to 1.


def _implicit_euler(dlogx):
    """g_{n+1} = g_n + h*s_{n+1}; first-order, L-stable."""
    return 1.0, 0.0, 0.0, dlogx


def _bdf2(dlogx, dlogx_prev):
    """2nd-order backward differentiation formula over the two previous solutions; A- and
    L-stable."""
    # g_{n+1} = a*g_n + b*g_{n-1} + c*h*s_{n+1} at w = h_{n+1}/h_n, with a + b == 1 exactly
    w = dlogx / dlogx_prev
    a = (1.0 + w) ** 2 / (1.0 + 2.0 * w)
    b = -(w**2) / (1.0 + 2.0 * w)
    c = (1.0 + w) / (1.0 + 2.0 * w)
    return a, b, 0.0, c * dlogx


def _crank_nicolson(dlogx, dlogx_prev, dlogx_prev2):
    """Solution-history Crank-Nicolson: g_{n+1} = g_n + (h/2)*(s_{n+1} + stilde_n), where stilde_n
    is the derivative at t_n of the quadratic through the three snapshots. Order 2, A(79deg)-stable
    with damping -> 0 at stiff infinity."""
    # h*stilde_n = cA*g_n + cB*g_{n-1} + cC*g_{n-2} at r1 = h_{n+1}/h_n, r2 = h_n/h_{n-1}. The
    # coefficients are dimensionless and cA+cB+cC == 0 exactly.
    r1 = dlogx / dlogx_prev
    r2 = dlogx_prev / dlogx_prev2
    cA = r1 * (2.0 * r2 + 1.0) / (r2 + 1.0)
    cB = -r1 * (r2 + 1.0)
    cC = r1 * r2**2 / (r2 + 1.0)
    return 1.0 + 0.5 * cA, 0.5 * cB, 0.5 * cC, 0.5 * dlogx


# name -> (committed snapshots consumed, variable-step zero-stability bound on the step growth)
_SCHEMES = {
    "implicit_euler": (0, None),
    "bdf2": (1, 1.0 + math.sqrt(2.0)),
    "crank_nicolson": (2, 1.5),
}


class IntegratorScheme:
    """implicit_euler | bdf2 | crank_nicolson, climbing the shared rung ladder up to its own rung.
    Until n_prev_solutions committed snapshots have accumulated it self-starts a rung lower and
    build returns err = None."""

    # order of the embedded error (err ~ h^(error_order+1)), the PI controller's exponent, not the
    # advancing scheme's own order
    error_order = 1

    def __init__(self, name):
        if name not in _SCHEMES:
            raise NotImplementedError(f"integrator {name!r} not implemented")
        self.name = name
        self.n_prev_solutions, self.rho_grow_bound = _SCHEMES[name]

    def history_weights(self, dlogx, dlogx_prev, dlogx_prev2):
        """Weights of the highest rung this step's history supports, self-starting downward. Every
        moment is linear in g, so a bath coupled through this species reads the committed flux off
        the fit change, [moment(fit) - moment(history)]/coef."""
        if self.n_prev_solutions < 1 or dlogx_prev is None:
            return _implicit_euler(dlogx)
        if self.n_prev_solutions < 2 or dlogx_prev2 is None:
            return _bdf2(dlogx, dlogx_prev)
        return _crank_nicolson(dlogx, dlogx_prev, dlogx_prev2)

    def build(self, inp: SchemeInputs) -> SchemeTarget:
        """g_target = history + coef*s_live, rearranged where the live term carries kappa
        (relaxation rate -d(s)/d(g) >= 0): with g_live it becomes
        [history + coef*(s_live + kappa*g_live)] / (1 + coef*kappa), the same fixed point. Only the
        live collision term is noisy, so err_std is coef*live.std through that same denominator. err
        differences the target against the linear extrapolation of the two newest snapshots."""
        w_minus, w_prev, w_prev2, coef = self.history_weights(
            inp.dlogx, inp.dlogx_prev, inp.dlogx_prev2
        )
        history = w_minus * inp.g_minus
        # a zero weight means the rung does not read that snapshot, which may then be None
        if w_prev:
            history = history + w_prev * inp.g_prev
        if w_prev2:
            history = history + w_prev2 * inp.g_prev2

        std = coef * inp.live.std
        if inp.kappa is None:
            g_target, err_std = history + coef * inp.live.step_term, std
        else:
            denom = 1.0 + coef * inp.kappa
            g_target = (history + coef * (inp.live.step_term + inp.kappa * inp.g_live)) / denom
            err_std = std / denom

        err = None
        if w_prev:  # only the Euler rung has no g_prev to extrapolate from
            predictor = inp.g_minus + (inp.dlogx / inp.dlogx_prev) * (inp.g_minus - inp.g_prev)
            err = g_target - predictor
        return SchemeTarget(g_target, err, err_std)
