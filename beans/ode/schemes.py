"""Integrator schemes for the x-evolution ODE dg/dlogx = s (g = y^2*f, s = y^2*(C/H))."""

import itertools
import math
from dataclasses import dataclass
from typing import NamedTuple

import torch


@dataclass(frozen=True)
class SchemeTarget:
    """One step's Picard target, its error estimate (None while the history is too short), noise
    scale and the history it adds coef*s to (the weighted solutions, per row)."""

    g_target: torch.Tensor
    err: torch.Tensor | None
    err_std: torch.Tensor
    history: torch.Tensor


# A rung maps the steps (h_{n+1}, h_n, ...), newest first, to (coef, weights) with
# g_{n+1} = sum(weights * (g_n, g_{n-1}, ...)) + coef*s_{n+1}; the weights sum to 1.


def _offsets(steps):
    """t_{n+1} - t_{n+1-j} for j = 1, 2, ..., in units of h_{n+1}."""
    return [t / steps[0] for t in itertools.accumulate(steps)]


def _extrapolation(offsets):
    """Weights on the solutions at t_{n+1} - offsets of their polynomial's value at t_{n+1}."""
    return [
        math.prod(u / (u - t) for m, u in enumerate(offsets) if m != j)
        for j, t in enumerate(offsets)
    ]


def _bdf(*steps):
    """Variable-step BDF of order k = len(steps): the polynomial through g_{n+1} and the k previous
    solutions has the derivative s_{n+1} at t_{n+1}; k = 1 is implicit Euler. Damping -> 0 at stiff
    infinity; A-stable up to k = 2, A(86 deg) at k = 3, A(73 deg) at k = 4."""
    offsets = _offsets(steps)
    # h_{n+1} x that derivative = d0*g_{n+1} - sum_j (e_j/u_j)*g_{n+1-j}, e: extrapolation weights
    d0 = sum(1.0 / u for u in offsets)
    weights = (e / (u * d0) for e, u in zip(_extrapolation(offsets), offsets, strict=True))
    return steps[0] / d0, tuple(weights)


def _crank_nicolson(dlogx, dlogx_prev, dlogx_prev2):
    """Solution-history Crank-Nicolson: g_{n+1} = g_n + (h/2)*(s_{n+1} + stilde_n), where stilde_n
    is the derivative at t_n of the quadratic through the three snapshots. Order 2 on the three
    solutions that carry BDF3, A(79deg)-stable with damping -> 0 at stiff infinity."""
    # h*stilde_n = cA*g_n + cB*g_{n-1} + cC*g_{n-2} at r1 = h_{n+1}/h_n, r2 = h_n/h_{n-1}, with
    # dimensionless coefficients and cA + cB + cC = 0
    r1 = dlogx / dlogx_prev
    r2 = dlogx_prev / dlogx_prev2
    cA = r1 * (2.0 * r2 + 1.0) / (r2 + 1.0)
    cB = -r1 * (r2 + 1.0)
    cC = r1 * r2**2 / (r2 + 1.0)
    return 0.5 * dlogx, (1.0 + 0.5 * cA, 0.5 * cB, 0.5 * cC)


class _Scheme(NamedTuple):
    depth: int  # solutions read: g_n and depth - 1 before it
    # cap on the step growth h_{n+1}/h_n: the controller's 1.5 unless the multistep recursion needs
    # less. At s = 0 the worst step sequence is steady growth, stable up to a ratio of 2.41 (bdf2),
    # 1.77 (crank_nicolson), 1.62 (bdf3), 1.28 (bdf4); at the cap it still damps the parasitic
    # modes by > 12 % per step
    rho_grow: float


_SCHEMES = {
    "implicit_euler": _Scheme(1, 1.5),
    "bdf2": _Scheme(2, 1.5),
    "bdf3": _Scheme(3, 1.5),
    "bdf4": _Scheme(4, 1.2),
    "crank_nicolson": _Scheme(3, 1.5),
}
MAX_PREV_SOLUTIONS = max(s.depth - 1 for s in _SCHEMES.values())


class IntegratorScheme:
    """implicit_euler | bdf2 | bdf3 | bdf4 | crank_nicolson: one live collision term and the
    scheme's previous solutions. Until those have accumulated it self-starts on the BDF of the
    solutions it has. History arguments are tuples newest first, starting at g_{n-1}; None = absent.

    The step's error estimate, per row, steers the pi controller: the target's miss of the line
    through the two newest solutions, the solution's curvature over the step whatever the scheme
    (twice implicit Euler's local error); None until g_{n-1} exists."""

    # order of the error estimate (err ~ h^(error_order + 1)), the pi controller's exponent, not
    # the scheme's own order
    error_order = 1

    def __init__(self, name):
        if name not in _SCHEMES:
            raise NotImplementedError(f"integrator {name!r} not implemented")
        self.name = name
        self.depth, self.rho_grow = _SCHEMES[name]
        # snapshots before g_n the march keeps: the scheme's, and g_{n-1} for the error estimate
        self.n_prev_solutions = max(self.depth - 1, 1)

    def history_weights(self, dlogx, dlogx_prevs=()):
        """(coef, weights) of the rung this step's history supports; weights apply to
        (g_n, *g_prevs). Every moment is linear in g, so a bath coupled through this species reads
        the committed flux off the fit change, [moment(fit) - moment(history)]/coef."""
        known = itertools.takewhile(lambda h: h is not None, dlogx_prevs[: self.depth - 1])
        steps = (dlogx, *known)
        if self.name == "crank_nicolson" and len(steps) == self.depth:
            return _crank_nicolson(*steps)
        return _bdf(*steps)

    def _error(self, g_target, g_minus, dlogx, g_prevs, dlogx_prevs):
        """The step's error estimate per row."""
        if not g_prevs or g_prevs[0] is None:
            return None
        w_n, w_prev = _extrapolation(_offsets((dlogx, dlogx_prevs[0])))
        return g_target - (w_n * g_minus + w_prev * g_prevs[0])

    def build(
        self,
        g_minus,
        live,
        dlogx,
        *,
        g_prevs=(),
        dlogx_prevs=(),
        g_live=None,
    ) -> SchemeTarget:
        """g_target = history + coef*s_live, rearranged where the live CollisionStepTerm carries
        kappa (relaxation rate -d(s)/d(g) >= 0): with g_live, the fit the live term saw, it becomes
        [history + coef*(s_live + kappa*g_live)] / (1 + coef*kappa), the same fixed point. Only the
        live collision term is noisy, so err_std is coef*live.std through that same denominator."""
        coef, weights = self.history_weights(dlogx, dlogx_prevs)
        history = sum(w * g for w, g in zip(weights, (g_minus, *g_prevs), strict=False))

        std = coef * live.std
        if live.kappa is None:
            g_target, err_std = history + coef * live.step_term, std
        else:
            denom = 1.0 + coef * live.kappa
            g_target = (history + coef * (live.step_term + live.kappa * g_live)) / denom
            err_std = std / denom

        err = self._error(g_target, g_minus, dlogx, g_prevs, dlogx_prevs)
        return SchemeTarget(g_target, err, err_std, history)
