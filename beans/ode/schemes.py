"""Integrator schemes for the x-evolution ODE dg/dlogx = s (g = y^2*f, s = y^2*(C/H)).

build(SchemeInputs) -> SchemeTarget, every field (Ns,). The committed snapshots g_minus = g_n,
g_prev = g_{n-1}, g_prev2 = g_{n-2} are frozen fitted networks evaluated at the live step's freshly
resampled y -- no old-time collision evaluation, no interpolation -- carried alongside the step sizes
dlogx_prev, dlogx_prev2 that produced them. BDF2 differences g_prev, CrankNicolson also g_prev2;
missing history self-starts one rung lower.

Semi-implicit (Patankar): given `kappa` (relaxation rate -d(s)/d(g) >= 0) and `g_live`, the target
becomes [history + coef*(s_live + kappa*g_live)] / (1 + coef*kappa), the same fixed point as the
plain scheme. A COUPLED SECTOR passes kappa as a (Ns, m, m) relaxation MATRIX over its m stacked
species (g is then (Ns, m)) and the division becomes one batched linear solve; only the L-stable
schemes carry that branch.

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


def _relax_apply(kappa, g):
    # kappa*g for a scalar rate (Ns,), K @ g for a coupled sector's relaxation MATRIX (Ns, m, m)
    if kappa.ndim < 3:
        return kappa * g
    return (kappa @ g.unsqueeze(-1)).squeeze(-1)


def _relax_solve(kappa, rhs, coef):
    # (1 + coef*kappa)^-1 rhs; K's field of values has Re >= 0, so 1 + coef*K is uniformly invertible
    if kappa.ndim < 3:
        return rhs / (1.0 + coef * kappa)
    eye = torch.eye(kappa.shape[-1], dtype=kappa.dtype, device=kappa.device)
    return torch.linalg.solve(eye + coef * kappa, rhs.unsqueeze(-1)).squeeze(-1)


def _relax_noise(kappa, std, coef):
    # A std is a norm, not a signed vector: with A = (1 + coef*K)^-1 the target's variance is
    # (A**2) @ std**2, where _relax_solve would hand back NEGATIVE entries for a rotating K.
    if kappa.ndim < 3:
        return std / (1.0 + coef * kappa)
    eye = torch.eye(kappa.shape[-1], dtype=kappa.dtype, device=kappa.device)
    a = torch.linalg.inv(eye + coef * kappa)
    return ((a**2) @ (std**2).unsqueeze(-1)).squeeze(-1).sqrt()


def _assemble(inp, history, coef, predictor=None):
    """g_target = history + coef*s_live, rearranged if the Patankar inputs are armed. Only the live
    collision term is noisy, so the target's plain noise scale is coef*live.std."""
    std = coef * inp.live.std
    if inp.kappa is None or inp.g_live is None:
        g_target, err_std = history + coef * inp.live.step_term, std
    else:
        rhs = history + coef * (inp.live.step_term + _relax_apply(inp.kappa, inp.g_live))
        g_target = _relax_solve(inp.kappa, rhs, coef)
        err_std = _relax_noise(inp.kappa, std, coef)
    return SchemeTarget(g_target, None if predictor is None else g_target - predictor, err_std)


def _bdf2_terms(inp):
    """(history, coef, predictor) of the variable-step BDF2 target, w = h_{n+1}/h_n:
    g_{n+1} = a*g_n + b*g_{n-1} + c*h*s_{n+1}, a=(1+w)^2/(1+2w), b=-w^2/(1+2w), c=(1+w)/(1+2w).
    The predictor is the noise-free linear extrapolation of the two snapshots."""
    w = inp.dlogx / inp.dlogx_prev
    a = (1.0 + w) ** 2 / (1.0 + 2.0 * w)
    b = -(w**2) / (1.0 + 2.0 * w)
    c = (1.0 + w) / (1.0 + 2.0 * w)
    history = a * inp.g_minus + b * inp.g_prev
    predictor = inp.g_minus + w * (inp.g_minus - inp.g_prev)
    return history, c * inp.dlogx, predictor


def _crank_nicolson_terms(inp):
    """(history, coef, predictor) of the solution-history Crank-Nicolson target, r1 = h_{n+1}/h_n,
    r2 = h_n/h_{n-1}: h*stilde_n = cA*g_n + cB*g_{n-1} + cC*g_{n-2}, with cA = r1*(2*r2+1)/(r2+1),
    cB = -r1*(r2+1), cC = r1*r2^2/(r2+1). The coefficients are dimensionless (cA+cB+cC == 0 exactly,
    so the history weight sums to 1) and the predictor is BDF2's."""
    r1 = inp.dlogx / inp.dlogx_prev
    r2 = inp.dlogx_prev / inp.dlogx_prev2
    cA = r1 * (2.0 * r2 + 1.0) / (r2 + 1.0)
    cB = -r1 * (r2 + 1.0)
    cC = r1 * r2**2 / (r2 + 1.0)
    history = inp.g_minus + 0.5 * (cA * inp.g_minus + cB * inp.g_prev + cC * inp.g_prev2)
    predictor = inp.g_minus + r1 * (inp.g_minus - inp.g_prev)
    return history, 0.5 * inp.dlogx, predictor


class IntegratorScheme:
    # L-stable: |R(z)| -> 0 as Re(z) -> -inf, AND |R(i w)| < 1 on the imaginary axis. A coupled
    # sector whose relaxation matrix ROTATES needs this -- see CrankNicolson's docstring.
    l_stable = True
    n_prev_solutions = 0  # committed snapshots (g_{n-1}, g_{n-2}, ...) the scheme consumes
    # whether build() returns a non-None err (enables pi) ONCE the history rungs are filled: the
    # self-start rungs return None, and run_step skips the accuracy gate for those opening steps
    has_embedded_error = False
    # order of the EMBEDDED ERROR (err ~ h^(error_order+1)), the PI controller's exponent -- NOT the
    # advancing scheme's own order
    error_order = 1

    def build(self, inp: SchemeInputs) -> SchemeTarget:
        raise NotImplementedError


class ImplicitEuler(IntegratorScheme):
    """g_{n+1} = g_n + h*s_{n+1}; first-order, L-stable. The live term is the only collision."""

    def build(self, inp):
        return _assemble(inp, inp.g_minus, inp.dlogx)


class CrankNicolson(IntegratorScheme):
    """Solution-history Crank-Nicolson: g_{n+1} = g_n + (h/2)*(s_{n+1} + stilde_n), where stilde_n is
    the derivative at t_n of the quadratic through the three committed snapshots -- i.e. the BDF2
    differentiation formula applied at the OLD node, so no old-time collision evaluation is needed.
    Order 2, A(79deg)-stable with damping -> 0 at stiff infinity. Zero-stable only for step ratios
    <= 1.5, which PI's rho_grow must respect. Self-starts one rung per missing snapshot: implicit
    Euler, then BDF2.

    NOT L-stable: the trapezoidal amplification is |R(i w)| = 1, so a purely rotational mode is
    neither resolved nor damped -- it rings at the aliased frequency and every MC kick into it
    accumulates as a random walk. Fine for the scalar (real, decaying) kappa, disqualifying for a
    coupled sector's rotating K."""

    l_stable = False
    n_prev_solutions = 2
    has_embedded_error = True

    def build(self, inp):
        if inp.g_prev is None or inp.dlogx_prev is None:
            return _assemble(inp, inp.g_minus, inp.dlogx)
        if inp.g_prev2 is None or inp.dlogx_prev2 is None:
            return _assemble(inp, *_bdf2_terms(inp))
        assert inp.kappa is None or inp.kappa.ndim < 3, (
            "CrankNicolson has no matrix-relaxation branch: |R(i w)| = 1 leaves a rotating "
            "sector's committed states ringing undamped, so a coupled sector pins the scheme "
            "to the L-stable BDF2"
        )
        return _assemble(inp, *_crank_nicolson_terms(inp))


class BDF2(IntegratorScheme):
    """2nd-order backward differentiation formula; A- and L-stable. History is the two previous
    solutions g_n, g_{n-1}, not an FSAL old node; it self-starts as implicit Euler. Zero-stability
    needs w < 1+sqrt(2), which PI's rho_grow <= 1.5 guarantees."""

    n_prev_solutions = 1
    has_embedded_error = True

    def build(self, inp):
        if inp.g_prev is None or inp.dlogx_prev is None:
            return _assemble(inp, inp.g_minus, inp.dlogx)
        return _assemble(inp, *_bdf2_terms(inp))
