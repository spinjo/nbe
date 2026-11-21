"""Integrator schemes for the x-evolution ODE dg/dlogx = s (g = y^2*f, s = y^2*(C/H))."""

import itertools
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import NamedTuple

import torch


@dataclass(frozen=True)
class SchemeTarget:
    """One step's Picard target, its embedded error (None without a previous snapshot) and noise
    scale."""

    g_target: torch.Tensor
    err: torch.Tensor | None
    err_std: torch.Tensor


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
    is the derivative at t_n of the quadratic through the three snapshots. Order 2, A(79deg)-stable
    with damping -> 0 at stiff infinity."""
    # h*stilde_n = cA*g_n + cB*g_{n-1} + cC*g_{n-2} at r1 = h_{n+1}/h_n, r2 = h_n/h_{n-1}, with
    # dimensionless coefficients and cA + cB + cC = 0
    r1 = dlogx / dlogx_prev
    r2 = dlogx_prev / dlogx_prev2
    cA = r1 * (2.0 * r2 + 1.0) / (r2 + 1.0)
    cB = -r1 * (r2 + 1.0)
    cC = r1 * r2**2 / (r2 + 1.0)
    return 0.5 * dlogx, (1.0 + 0.5 * cA, 0.5 * cB, 0.5 * cC)


def log_balance_shift(n_hist, n_live, terms):
    """u solving the number balance n_live_i e^u_i = n_hist_i + sum (G e^(e_out.u) - L e^(e_in.u))
    over terms[i] = [(G, L, e_in, e_out)], as ln(loss side) = ln(gain side): one joint Newton
    step, for one species u = ln(W_gain/W_loss)/(mean e_loss - mean e_gain), exact without rates
    and in the stiff limit. Totals no process changes are kept to first order; zeros where
    undefined."""
    k = len(n_live)
    phi, jac = [], []
    for i in range(k):
        grouped = defaultdict(float)  # a reaction and its reverse share an exponent: net them
        for gain, loss, e_in, e_out in terms[i]:
            grouped[e_out] += gain
            grouped[e_in] -= loss
        own = tuple(int(j == i) for j in range(k))
        loss_side = [(n_live[i], own)] + [(-c, e) for e, c in grouped.items() if c < 0]
        gain_side = [(n_hist[i], (0,) * k)] + [(c, e) for e, c in grouped.items() if c > 0]
        w_loss, w_gain = sum(w for w, _ in loss_side), sum(w for w, _ in gain_side)
        if not (w_loss > 0 and w_gain > 0):
            return [0.0] * k
        phi.append(math.log(w_loss / w_gain))
        jac.append(
            [
                sum(w * e[j] for w, e in loss_side) / w_loss
                - sum(w * e[j] for w, e in gain_side) / w_gain
                for j in range(k)
            ]
        )
    f64 = {"dtype": torch.float64}
    jac, phi = torch.tensor(jac, **f64), torch.tensor(phi, **f64)
    live, hist = torch.tensor(n_live, **f64), torch.tensor(n_hist, **f64)
    # noisy rates break the conserved totals, amplified by the stiffness: impose them (KKT);
    # integer stoichiometry, so a relative cut finds the rank exactly
    stoich = [
        [o - n for n, o in zip(e_in, e_out, strict=True)] for t in terms for *_, e_in, e_out in t
    ]
    _, sv, vh = torch.linalg.svd(torch.tensor(stoich, **f64))
    conserved = vh[int((sv > 1e-9 * sv.max()).sum()) :]
    m = conserved.shape[0]
    kkt = torch.zeros(k + m, k + m, **f64)
    kkt[:k, :k] = jac.T @ jac
    kkt[:k, k:] = (conserved * live).T
    kkt[k:, :k] = conserved * live
    rhs = torch.cat([-jac.T @ phi, conserved @ (hist - live)])
    u = torch.linalg.lstsq(kkt, rhs.unsqueeze(-1)).solution.reshape(-1)[:k]
    return u.tolist() if bool(torch.isfinite(u).all()) else [0.0] * k


class _Scheme(NamedTuple):
    depth: int  # solutions read: g_n and depth - 1 before it
    # cap on the step growth h_{n+1}/h_n. At s = 0 the worst step sequence is steady growth, stable
    # up to a ratio of 2.41 (bdf2), 1.77 (crank_nicolson), 1.62 (bdf3), 1.28 (bdf4); at the cap the
    # parasitic modes still damp by > 12 % per step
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
    It keeps n_prev_solutions >= 1 snapshots, since the embedded error extrapolates from g_{n-1} for
    every scheme; build returns err = None until that one exists."""

    # order of the embedded error (err ~ h^(error_order+1)), the PI controller's exponent, not the
    # advancing scheme's own order
    error_order = 1

    def __init__(self, name):
        if name not in _SCHEMES:
            raise NotImplementedError(f"integrator {name!r} not implemented")
        self.name = name
        self.depth, self.rho_grow = _SCHEMES[name]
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

    def history(self, g_minus, dlogx, g_prevs=(), dlogx_prevs=()):
        """(coef, history): g_target = history + coef*s_live."""
        coef, weights = self.history_weights(dlogx, dlogx_prevs)
        return coef, sum(w * g for w, g in zip(weights, (g_minus, *g_prevs), strict=False))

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
        live collision term is noisy, so err_std is coef*live.std through that same denominator. err
        differences the target against the linear extrapolation of the two newest snapshots."""
        coef, history = self.history(g_minus, dlogx, g_prevs, dlogx_prevs)

        std = coef * live.std
        if live.kappa is None:
            g_target, err_std = history + coef * live.step_term, std
        else:
            denom = 1.0 + coef * live.kappa
            g_target = (history + coef * (live.step_term + live.kappa * g_live)) / denom
            err_std = std / denom

        err = None
        if g_prevs and g_prevs[0] is not None:  # absent only on the march's first step
            err = g_target - (g_minus + (dlogx / dlogx_prevs[0]) * (g_minus - g_prevs[0]))
        return SchemeTarget(g_target, err, err_std)
