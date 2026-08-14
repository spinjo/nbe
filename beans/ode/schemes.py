"""Integrator schemes for the x-evolution ODE dg/dlogx = s (g = y^2*f, s = y^2*(C/H)).

build(g_minus, live, *, dlogx, ...) -> (g_target, std, err | None), each (Ns,).
live = CollisionStepTerm at the live iterate. The committed solution snapshots are g_minus = g_n,
g_minus2 = g_{n-1}, g_minus3 = g_{n-2} -- frozen fitted networks, evaluated at the live step's
freshly resampled y (no old-time collision evaluation, no interpolation) -- plus the step sizes
dlogx_prev, dlogx_prev2 that produced them. BDF2 consumes g_minus2; only CrankNicolson reaches
g_minus3. Missing history at the start of the march self-starts one rung lower.

Semi-implicit (Patankar): if `kappa` (relaxation rate -d(s)/d(g) >= 0) and `g_live` are given,
the implicit target becomes g_target = [history + c*h*(s_live + kappa*g_live)] / (1 + c*h*kappa);
same fixed point as the plain scheme. `kappa=None` = plain. A COUPLED SECTOR passes kappa as a
(Ns, m, m) relaxation MATRIX K over its m stacked species (g is then (Ns, m)); the division becomes
one batched linear solve and nothing else changes. Only the L-stable schemes carry that branch, and
no live caller uses it yet.

build returns (g_target, std, err, err_std). `std` is the PLAIN scheme std, the undamped collision
noise; `err_std` is the target's own MC fluctuation after the Patankar denominator, i.e.
std/(1+c*h*kappa) (equal to std on the plain path, propagated as a norm on the matrix branch --
see _relax_noise). Every gate that compares a residual against g_target -- the accuracy norm, the
chi2 accept, the fres/divergence signal -- uses err_std."""

from collections import namedtuple
from dataclasses import dataclass

import torch

# One species' frozen previous solution, the multistep history carry (BDF2, CrankNicolson).
# params: theta-dependent; consts: theta-independent.
FrozenSolution = namedtuple("FrozenSolution", ["params", "consts"])


@dataclass(frozen=True)
class SchemeInputs:
    """One step's inputs for IntegratorScheme.build; every scheme reads the subset it needs.

    g_minus/dlogx are the current step; g_minus2/g_minus3 (+ their step sizes) are the committed
    history a multistep scheme differences; kappa/g_live arm the semi-implicit (Patankar) rearrangement.
    """

    g_minus: torch.Tensor
    live: object  # CollisionStepTerm at the live iterate
    dlogx: float
    g_minus2: torch.Tensor | None = None
    dlogx_prev: float | None = None
    g_minus3: torch.Tensor | None = None
    dlogx_prev2: float | None = None
    kappa: torch.Tensor | None = None
    g_live: torch.Tensor | None = None


def _relax_apply(kappa, g):
    # kappa*g for a scalar rate (Ns,), K @ g for a coupled sector's relaxation MATRIX (Ns, m, m)
    if kappa.ndim < 3:
        return kappa * g
    return (kappa @ g.unsqueeze(-1)).squeeze(-1)


def _relax_noise(kappa, std, coef):
    # The TARGET's noise scale under the same rearrangement. A std is a norm, not a signed vector:
    # with A = (1 + coef*K)^-1 the target's variance is (A**2) @ std**2. Identical to _relax_solve
    # for a scalar (or diagonal, non-negative) kappa; a K with a rotational part would otherwise
    # hand back NEGATIVE entries, which _error_norm folds into its tolerance band.
    if kappa.ndim < 3:
        return std / (1.0 + coef * kappa)
    eye = torch.eye(kappa.shape[-1], dtype=kappa.dtype, device=kappa.device)
    a = torch.linalg.inv(eye + coef * kappa)
    return ((a**2) @ (std**2).unsqueeze(-1)).squeeze(-1).sqrt()


def _relax_solve(kappa, rhs, coef):
    # (1 + coef*kappa)^-1 rhs. The matrix branch is one batched linear solve; K's field of values
    # has Re >= 0 (the rotational part is antisymmetric in the trace basis), so 1 + coef*K is
    # uniformly invertible.
    if kappa.ndim < 3:
        return rhs / (1.0 + coef * kappa)
    eye = torch.eye(kappa.shape[-1], dtype=kappa.dtype, device=kappa.device)
    return torch.linalg.solve(eye + coef * kappa, rhs.unsqueeze(-1)).squeeze(-1)


def _implicit_euler_target(g_minus, live, dlogx, kappa, g_live):
    """g_{n+1} = g_n + h*s_{n+1}, with the optional Patankar rearrangement (see module docstring).
    Shared by ImplicitEuler and the first self-start rung of BDF2/CrankNicolson."""
    std = dlogx * live.std
    if kappa is not None and g_live is not None:
        rhs = g_minus + dlogx * (live.step_term + _relax_apply(kappa, g_live))
        return _relax_solve(kappa, rhs, dlogx), std, None, _relax_noise(kappa, std, dlogx)
    return g_minus + dlogx * live.step_term, std, None, std


def _bdf2_target(g_minus, g_minus2, live, dlogx, dlogx_prev, kappa, g_live):
    """2nd-order backward differentiation formula target (variable step w = h_{n+1}/h_n):
    g_{n+1} = a*g_n + b*g_{n-1} + c*h*s_{n+1}, a=(1+w)^2/(1+2w), b=-w^2/(1+2w), c=(1+w)/(1+2w).
    Shared by BDF2.build and the second self-start rung of CrankNicolson."""
    w = dlogx / dlogx_prev
    a = (1.0 + w) ** 2 / (1.0 + 2.0 * w)
    b = -(w**2) / (1.0 + 2.0 * w)
    c = (1.0 + w) / (1.0 + 2.0 * w)
    g_pred = g_minus + w * (g_minus - g_minus2)  # noise-free linear extrapolation
    std = c * dlogx * live.std  # only the live collision term is noisy
    if kappa is not None and g_live is not None:
        rhs = (
            a * g_minus + b * g_minus2 + c * dlogx * (live.step_term + _relax_apply(kappa, g_live))
        )
        g_target = _relax_solve(kappa, rhs, c * dlogx)
        # err rides on the damped g_target, so its noise is damped by the same denominator
        return g_target, std, g_target - g_pred, _relax_noise(kappa, std, c * dlogx)
    g_target = a * g_minus + b * g_minus2 + c * dlogx * live.step_term
    err = g_target - g_pred  # 2nd-order corrector differenced against a 1st-order extrapolation
    return g_target, std, err, std


class IntegratorScheme:
    # L-stable: |R(z)| -> 0 as Re(z) -> -inf, AND |R(i w)| < 1 on the imaginary axis. A coupled
    # sector whose relaxation matrix ROTATES needs this -- see CrankNicolson's docstring.
    l_stable = True
    n_prev_solutions = 0  # how many committed snapshots (g_{n-1}, g_{n-2}, ...) the scheme consumes

    @property
    def needs_prev_solution(self):
        return self.n_prev_solutions > 0

    # whether build() returns a non-None embedded error (enables pi) ONCE the history rungs are
    # filled: a multistep scheme self-starts on a lower rung whose err is None, and run_step
    # then skips the accuracy gate for those opening steps.
    has_embedded_error = False
    order = 1

    # order of the EMBEDDED ERROR estimate (err ~ h^(error_order+1)), which is what the PI
    # controller's exponent needs -- NOT `order`, the advancing scheme's own order.
    error_order = 1

    def build(self, inp: SchemeInputs):
        """(g_target, std, err | None, err_std) for one step, each (Ns,). err is None for 1st-order
        schemes; err_std is the noise scale of err (damped on the Patankar path, else == std)."""
        raise NotImplementedError


class ImplicitEuler(IntegratorScheme):
    """g_{n+1} = g_n + h*s_{n+1}; first-order, L-stable. The live term is the only collision."""

    def build(self, inp: SchemeInputs):
        return _implicit_euler_target(inp.g_minus, inp.live, inp.dlogx, inp.kappa, inp.g_live)


class CrankNicolson(IntegratorScheme):
    """Solution-history Crank-Nicolson: g_{n+1} = g_n + (h/2)*(s_{n+1} + stilde_n), where stilde_n is
    the derivative at t_n of the quadratic through the three committed snapshots g_n, g_{n-1}, g_{n-2}
    -- i.e. the BDF2 differentiation formula applied at the OLD node. No old-time collision
    evaluation, no interpolation: g_n/g_{n-1}/g_{n-2} are frozen fitted networks evaluated at the
    fresh y. Order 2, A(79deg)-stable with damping -> 0 at stiff infinity. Zero-stable only for step
    ratios <= 1.5 -- PI's rho_grow must respect this bound.

    Variable-step coefficients (r1 = h_{n+1}/h_n, r2 = h_n/h_{n-1}):
    h*stilde_n = cA*g_n + cB*g_{n-1} + cC*g_{n-2}, with
    cA = r1*(2*r2+1)/(r2+1), cB = -r1*(r2+1), cC = r1*r2^2/(r2+1) (cA+cB+cC == 0 exactly).

    Self-starts one rung per missing snapshot: no g_{n-1} -> implicit Euler; g_{n-1} but no g_{n-2}
    -> BDF2 (via _bdf2_target, bit-for-bit identical to BDF2.build on the same inputs).

    NOT L-stable: the trapezoidal amplification is |R(i w)| = 1, so a purely rotational mode is
    neither resolved nor damped -- it rings at the aliased frequency and every MC kick into it
    accumulates as a random walk. Fine for the scalar (real, decaying) kappa, disqualifying for a
    coupled sector's rotating K."""

    l_stable = False
    n_prev_solutions = 2
    has_embedded_error = True
    order = 2

    def build(self, inp: SchemeInputs):
        g_minus, live, dlogx = inp.g_minus, inp.live, inp.dlogx
        g_minus2, dlogx_prev = inp.g_minus2, inp.dlogx_prev
        g_minus3, dlogx_prev2 = inp.g_minus3, inp.dlogx_prev2
        kappa, g_live = inp.kappa, inp.g_live
        if g_minus2 is None or dlogx_prev is None:  # rung 1: no g_{n-1} yet -> implicit Euler
            return _implicit_euler_target(g_minus, live, dlogx, kappa, g_live)
        if g_minus3 is None or dlogx_prev2 is None:  # rung 2: no g_{n-2} yet -> BDF2
            return _bdf2_target(g_minus, g_minus2, live, dlogx, dlogx_prev, kappa, g_live)
        r1 = dlogx / dlogx_prev
        r2 = dlogx_prev / dlogx_prev2
        cA = r1 * (2.0 * r2 + 1.0) / (r2 + 1.0)
        cB = -r1 * (r2 + 1.0)
        cC = r1 * r2**2 / (r2 + 1.0)
        half = 0.5 * dlogx
        # cA/cB/cC are dimensionless: they already carry the h*stilde normalization
        hist = g_minus + 0.5 * (cA * g_minus + cB * g_minus2 + cC * g_minus3)
        std = half * live.std  # only the live collision term is noisy
        g_pred = g_minus + r1 * (g_minus - g_minus2)  # noise-free linear predictor, as BDF2
        if kappa is not None and g_live is not None:
            assert kappa.ndim < 3, (
                "CrankNicolson has no matrix-relaxation branch: |R(i w)| = 1 leaves a rotating "
                "sector's committed states ringing undamped, so a coupled sector pins the scheme "
                "to the L-stable BDF2"
            )
            # own-f term is (h/2)*s_{n+1}, so only that stage's f is rearranged
            rhs = hist + half * (live.step_term + _relax_apply(kappa, g_live))
            g_target = _relax_solve(kappa, rhs, half)
            return g_target, std, g_target - g_pred, _relax_noise(kappa, std, half)
        g_target = hist + half * live.step_term
        err = g_target - g_pred
        return g_target, std, err, std


class BDF2(IntegratorScheme):
    """2nd-order backward differentiation formula; A- and L-stable. History is the two previous
    solutions g_n, g_{n-1} (frozen networks evaluated at the resampled y), not an FSAL old node.

    Variable step (w = h_{n+1}/h_n): g_{n+1} = a*g_n + b*g_{n-1} + c*h*s_{n+1}, with
    a=(1+w)^2/(1+2w), b=-w^2/(1+2w), c=(1+w)/(1+2w); target std = c*h*live.std.

    Embedded error vs the noise-free predictor g_pred = g_n + w*(g_n - g_{n-1}): err = g_target - g_pred,
    std == target std exactly. Zero-stability needs w < 1+sqrt(2); PI's rho_grow<=1.5 guarantees it."""

    n_prev_solutions = 1
    has_embedded_error = True
    order = 2

    def build(self, inp: SchemeInputs):
        if (
            inp.g_minus2 is None or inp.dlogx_prev is None
        ):  # self-start: no g_{n-1} -> implicit Euler
            return _implicit_euler_target(inp.g_minus, inp.live, inp.dlogx, inp.kappa, inp.g_live)
        return _bdf2_target(
            inp.g_minus, inp.g_minus2, inp.live, inp.dlogx, inp.dlogx_prev, inp.kappa, inp.g_live
        )
