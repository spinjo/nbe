"""Integrator schemes for the x-evolution ODE dg/dlogx = s (g = y^2*f, s = y^2*(C/H))."""

import math
from collections import defaultdict
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SchemeTarget:
    """One step's Picard target, its embedded error (None without a previous snapshot) and noise
    scale."""

    g_target: torch.Tensor
    err: torch.Tensor | None
    err_std: torch.Tensor


# A rung maps one step's sizes to (coef, weights) with
# g_target = sum(weights * (g_minus, g_prev, g_prev2)) + coef*s_live; the weights sum to 1.


def _implicit_euler(dlogx):
    """g_{n+1} = g_n + h*s_{n+1}; first-order, L-stable."""
    return dlogx, (1.0,)


def _bdf2(dlogx, dlogx_prev):
    """2nd-order backward differentiation formula over the two previous solutions; A- and
    L-stable."""
    # g_{n+1} = a*g_n + b*g_{n-1} + c*h*s_{n+1} at w = h_{n+1}/h_n, with a + b = 1
    w = dlogx / dlogx_prev
    a = (1.0 + w) ** 2 / (1.0 + 2.0 * w)
    b = -(w**2) / (1.0 + 2.0 * w)
    c = (1.0 + w) / (1.0 + 2.0 * w)
    return c * dlogx, (a, b)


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


# name -> (committed snapshots consumed, variable-step zero-stability bound on the step growth);
# one-step Euler is zero-stable for any step sequence
_SCHEMES = {
    "implicit_euler": (0, math.inf),
    "bdf2": (1, 1.0 + math.sqrt(2.0)),
    "crank_nicolson": (2, 1.5),
}


class IntegratorScheme:
    """implicit_euler | bdf2 | crank_nicolson, climbing the shared rung ladder up to its own rung.
    Until n_rungs committed snapshots have accumulated it self-starts a rung lower. It keeps
    n_prev_solutions >= 1 snapshots, since the embedded error extrapolates from g_{n-1} for every
    scheme; build returns err = None until that one exists."""

    # order of the embedded error (err ~ h^(error_order+1)), the PI controller's exponent, not the
    # advancing scheme's own order
    error_order = 1

    def __init__(self, name):
        if name not in _SCHEMES:
            raise NotImplementedError(f"integrator {name!r} not implemented")
        self.name = name
        self.n_rungs, self.rho_grow_bound = _SCHEMES[name]
        self.n_prev_solutions = max(self.n_rungs, 1)

    def history_weights(self, dlogx, dlogx_prev, dlogx_prev2):
        """(coef, weights) of the highest rung this step's history supports, self-starting
        downward. Every moment is linear in g, so a bath coupled through this species reads the
        committed flux off the fit change, [moment(fit) - moment(history)]/coef."""
        if self.n_rungs < 1 or dlogx_prev is None:
            return _implicit_euler(dlogx)
        if self.n_rungs < 2 or dlogx_prev2 is None:
            return _bdf2(dlogx, dlogx_prev)
        return _crank_nicolson(dlogx, dlogx_prev, dlogx_prev2)

    def history(self, g_minus, dlogx, g_prev=None, dlogx_prev=None, g_prev2=None, dlogx_prev2=None):
        """(coef, history): g_target = history + coef*s_live."""
        coef, weights = self.history_weights(dlogx, dlogx_prev, dlogx_prev2)
        return coef, sum(w * g for w, g in zip(weights, (g_minus, g_prev, g_prev2), strict=False))

    def build(
        self,
        g_minus,
        live,
        dlogx,
        *,
        g_prev=None,
        dlogx_prev=None,
        g_prev2=None,
        dlogx_prev2=None,
        g_live=None,
    ) -> SchemeTarget:
        """g_target = history + coef*s_live, rearranged where the live CollisionStepTerm carries
        kappa (relaxation rate -d(s)/d(g) >= 0): with g_live, the fit the live term saw, it becomes
        [history + coef*(s_live + kappa*g_live)] / (1 + coef*kappa), the same fixed point. Only the
        live collision term is noisy, so err_std is coef*live.std through that same denominator. err
        differences the target against the linear extrapolation of the two newest snapshots."""
        coef, history = self.history(g_minus, dlogx, g_prev, dlogx_prev, g_prev2, dlogx_prev2)

        std = coef * live.std
        if live.kappa is None:
            g_target, err_std = history + coef * live.step_term, std
        else:
            denom = 1.0 + coef * live.kappa
            g_target = (history + coef * (live.step_term + live.kappa * g_live)) / denom
            err_std = std / denom

        err = None
        if g_prev is not None:  # absent only on the march's first step
            err = g_target - (g_minus + (dlogx / dlogx_prev) * (g_minus - g_prev))
        return SchemeTarget(g_target, err, err_std)
