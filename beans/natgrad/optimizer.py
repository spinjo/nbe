from __future__ import annotations

import math
from functools import partial

import torch
import torch.func

from .jacobian import PerSampleJacobian
from .solvers import GramEighSolver


class NaturalGradientOptimizer(torch.optim.Optimizer):
    """Natural-gradient (Gauss-Newton) optimizer differentiating directly through the particles.

    Each particle exposes a pure per-sample ``forward(rho_s, y_s, *consts_s)`` plus
    ``natgrad_constants(rho)``; theta is its requires_grad ``named_parameters()``. Each step builds a
    ``PerSampleJacobian``, forms the update direction, and applies it to the live parameters.

    The update direction is the ``solver``'s (Gauss-Newton for the spectral solvers, plain gradient
    for ``GradientSolver``); step_control "none"|"line_search"|"norm_constraint" (caps
    ||J.dtheta||^2 at norm_constraint_C).
    """

    # diagnostics surfaced per step; experiments build their metric set from these.
    _SOLVER_DIAG_KEYS = ("sigma_min", "rank", "n_truncated", "sigma_max")
    _STEP_CONTROL_KEYS = ("metric_norm_sq", "scale", "cap_active")
    DIAGNOSTIC_KEYS = _SOLVER_DIAG_KEYS + _STEP_CONTROL_KEYS

    def __init__(
        self,
        particles,
        *,
        solver=None,
        lr=1.0,
        chunk_size=None,
        max_backtracks=30,
        step_control="none",
        norm_constraint_C=1.0e-3,
    ):
        self._particles = list(particles)
        # live theta views; requires_grad filtering is the freezing mechanism
        self._params = [
            {n: p for n, p in part.named_parameters() if p.requires_grad}
            for part in self._particles
        ]
        all_params = [p for d in self._params for p in d.values()]
        super().__init__(all_params, defaults=dict(lr=lr))
        self._names = [list(p.keys()) for p in self._params]
        self._shapes = [
            [p[n].shape for n in names] for p, names in zip(self._params, self._names, strict=True)
        ]
        self._numel = [
            sum(sh.numel() for sh in shapes) for shapes in self._shapes
        ]  # Np per particle
        self.chunk_size = chunk_size
        self.max_backtracks = max_backtracks
        self.solver = solver or GramEighSolver()

        if step_control not in ("line_search", "norm_constraint", "none"):
            raise ValueError(f"unknown step_control {step_control!r}")
        self.step_control = step_control
        self.norm_constraint_C = norm_constraint_C

    @property
    def lr(self):
        return self.param_groups[0]["lr"]

    def flatten(self, i, tree):
        return torch.cat([tree[n].reshape(-1) for n in self._names[i]])

    def unflatten(self, i, vec):
        out, off = {}, 0
        for n, sh in zip(self._names[i], self._shapes[i], strict=True):
            ne = sh.numel()
            out[n] = vec[off : off + ne].reshape(sh)
            off += ne
        return out

    @torch.no_grad()
    def snapshot(self, i):
        """Clone of particle i's trainable theta, for restore() after a rejected trial move."""
        return {n: self._params[i][n].detach().clone() for n in self._names[i]}

    @torch.no_grad()
    def restore(self, i, snap):
        for n in self._names[i]:
            self._params[i][n].copy_(snap[n])

    @torch.no_grad()
    def add_flat(self, i, delta_flat, alpha=1.0):
        """theta += alpha*delta in place, from a FLAT vector. alpha is a plain scale, not lr: this is
        for constraint solves (see natgrad.moments), which are not learning steps."""
        for name, upd in self.unflatten(i, delta_flat).items():
            self._params[i][name].add_(upd, alpha=alpha)

    @torch.no_grad()
    def _apply(self, i, dtheta):
        """theta_i <- theta_i + lr * dtheta."""
        for n in self._names[i]:
            self._params[i][n].add_(dtheta[n], alpha=self.lr)

    @staticmethod
    def _half_weighted_sq(r, weights):
        wr = r if weights is None else weights * r
        return 0.5 * (wr * r).sum()

    def _build_op(self, i, rho, y):
        particle = self._particles[i]
        args = (rho, y, *particle.natgrad_constants(rho))

        def fn(theta, *args_s):  # pure per-sample scalar; theta enters via functional_call
            return torch.func.functional_call(particle, theta, args_s)

        return PerSampleJacobian(
            fn,
            self._params[i],
            args,
            partial(self.flatten, i),
            partial(self.unflatten, i),
        )

    @torch.no_grad()
    def _direction(self, i, op, r, weights, moments=None):
        """Update direction (theta-pytree) plus step-control diagnostics. moments: a MomentChannel
        bound here, while this particle's factorization is the cached one; the returned step is
        exactly moment-free, leaving those coordinates to the channel's own solve."""
        extra = dict.fromkeys(self._STEP_CONTROL_KEYS)
        self.solver.factorize(op, r, weights=weights, chunk_size=self.chunk_size)
        delta_flat = self.solver.apply_pinv(self.solver.rhs)
        if moments is not None:
            delta_flat = moments.bind(self.solver).neutralize(delta_flat)

        if self.step_control == "norm_constraint":
            metric_norm_sq = float((self.solver.jvp(delta_flat) ** 2).sum())
            scale = min(1.0, math.sqrt(self.norm_constraint_C / max(metric_norm_sq, 1e-12)))
            delta_flat = delta_flat * scale
            extra.update(metric_norm_sq=metric_norm_sq, scale=scale, cap_active=scale < 1.0)

        return self.solver.unflatten(delta_flat), extra

    @torch.no_grad()
    def relinearize(self, i, rho, y, weights):
        """Factorize a fresh Jacobian at the LIVE theta and return the solver, for a constraint solve
        that has walked away from the shape step's linearization (see natgrad.moments). Overwrites
        the shared solver's cached factorization, so bind what you need before calling it again."""
        self.solver.factorize(
            self._build_op(i, rho, y),
            torch.zeros_like(weights),  # rhs unused: the caller supplies its own right-hand sides
            weights=weights,
            chunk_size=self.chunk_size,
        )
        return self.solver

    @torch.no_grad()
    def step(self, closure, apply=True, frozen=None):
        """One optimization step over all particles.

        closure: zero-arg, returns per-particle ``(rho, y, target, weights[, moments, w_fn])``
        (see optional-item comments below). Called once; the line search only re-evaluates the loss.
        apply=False reports diagnostics without moving theta (step_scale is None).
        frozen: optional per-particle bool list; a frozen particle is left untouched and reports None
        diagnostics, keeping the returned lists index-aligned with the batch.
        Returns dict keyed by "loss", "step_scale", DIAGNOSTIC_KEYS.
        """
        batch = closure()
        info = {k: [] for k in ("loss", "step_scale", *self.DIAGNOSTIC_KEYS)}
        for i, item in enumerate(batch):
            if frozen is not None and frozen[i]:  # held species: leave theta, emit None diagnostics
                info["loss"].append(None)
                info["step_scale"].append(None)
                for k in self.DIAGNOSTIC_KEYS:
                    info[k].append(None)
                continue
            rho, y, target, weights = item[:4]
            moments = item[4] if len(item) > 4 else None
            w_obj = weights
            # optional 6th element: fresh-weight closure w_fn(values) -> weights, re-evaluated by the
            # line search at each candidate; None -> line search compares under the frozen w_obj.
            w_fn = item[5] if len(item) > 5 else None
            op = self._build_op(i, rho, y)
            p_hat = op.value_and_jac(self.chunk_size)[0]
            r = p_hat - target
            pre = self._half_weighted_sq(r, w_obj if w_fn is None else w_fn(p_hat)).item()
            dtheta, extra = self._direction(i, op, r, weights, moments)
            if not apply:  # diagnostics-only: leave theta as-is
                step_scale = None
            elif self.step_control == "line_search":
                step_scale = self._line_search(i, op, target, w_obj, dtheta, pre, w_fn=w_fn)
            else:
                self._apply(i, dtheta)
                step_scale = self.lr
            info["loss"].append(pre)
            info["step_scale"].append(step_scale)
            diag = {**self.solver.diagnostics(), **extra}
            for k in self.DIAGNOSTIC_KEYS:
                info[k].append(diag[k])
        return info

    @torch.no_grad()
    def _line_search(self, i, op, target, weights, dtheta, pre, w_fn=None):
        """Halve the step until the weighted loss does not increase; return that scale, or 0.0.
        Writes theta in place (not via _apply, which would double-scale with lr). w_fn, when given,
        re-evaluates the objective weighting at each candidate's own values() instead of the frozen
        `weights`."""
        snap = self.snapshot(i)
        scale = self.lr
        for _ in range(self.max_backtracks):
            for n in self._names[i]:
                self._params[i][n].copy_(snap[n]).add_(dtheta[n], alpha=scale)
            vals = op.values()
            w = weights if w_fn is None else w_fn(vals)
            post = self._half_weighted_sq(vals - target, w).item()
            if math.isfinite(post) and post <= pre:
                return scale
            scale *= 0.5
        self.restore(i, snap)  # no acceptable step
        return 0.0
