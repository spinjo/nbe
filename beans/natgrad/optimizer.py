from __future__ import annotations

import math
from functools import partial

import torch
import torch.func

from beans.logger import LOGGER

from .jacobian import PerSampleJacobian
from .solvers import NaiveEighSolver


class NaturalGradientOptimizer(torch.optim.Optimizer):
    """Natural-gradient (Gauss-Newton) optimizer differentiating directly through the particles.

    Each particle exposes a pure per-sample ``forward(condition_s, y_s, *consts_s)`` plus
    ``natgrad_constants(condition)``; theta is its requires_grad ``named_parameters()``. Each step
    builds a ``PerSampleJacobian``, asks the ``solver`` for an update direction, and applies it to
    the live parameters under ``step_control`` "none" | "line_search" | "norm_constraint" (which
    caps the Fisher metric norm ||W^0.5.J.dtheta||^2 at ``norm_constraint_C``).
    """

    _SOLVER_DIAG_KEYS = ("sigma_min", "rank", "n_truncated", "sigma_max", "dof")
    # cap_scale is the norm-constraint cap, None under line_search where "step_scale" (the
    # backtracking scale) is the live quantity instead
    _STEP_CONTROL_KEYS = ("metric_norm_sq", "cap_scale", "cap_active")
    DIAGNOSTIC_KEYS = _SOLVER_DIAG_KEYS + _STEP_CONTROL_KEYS

    def __init__(
        self,
        particles,
        *,
        solver=None,
        lr=1.0,
        chunk_size=None,
        max_backtracks=30,
        step_control="line_search",
        norm_constraint_C=1.0e-3,
    ):
        if step_control not in ("line_search", "norm_constraint", "none"):
            raise ValueError(f"unknown step_control {step_control!r}")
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
        self.chunk_size = chunk_size
        self.max_backtracks = max_backtracks
        self.solver = solver or NaiveEighSolver()  # the production default
        self.step_control = step_control
        self.norm_constraint_C = norm_constraint_C
        self._zero_scale_hits = 0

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
        """theta += alpha*delta in place, from a FLAT vector. alpha is a plain scale, not lr: pin
        solves are not learning steps."""
        for name, upd in self.unflatten(i, delta_flat).items():
            self._params[i][name].add_(upd, alpha=alpha)

    @torch.no_grad()
    def _apply(self, i, dtheta, alpha):
        """theta_i <- theta_i + alpha * dtheta. alpha already carries lr (see _direction)."""
        for n in self._names[i]:
            self._params[i][n].add_(dtheta[n], alpha=alpha)

    @staticmethod
    def _half_weighted_sq(r, weights):
        wr = r if weights is None else weights * r
        return 0.5 * (wr * r).sum()

    def _damp_for(self, i):
        """Re-damp the fresh factorization at THIS particle's own shift, if it declares one.

        Must follow EVERY factorize, not just the shape step's: a pin solve that relinearizes would
        otherwise silently drop the override and finish its Newton iterations in the configured
        damping instead. `_inv` is deliberately left at the particle's value while `diag_shift` is
        restored -- whatever binds against this factorization next (the pin channel) has to see the
        metric the direction was solved in, while the NEXT particle's factorize must not inherit it.
        """
        ds = getattr(self._particles[i], "solver_diag_shift", None)
        ds_cfg = self.solver.diag_shift
        if ds is not None and ds != ds_cfg:
            self.solver.refilter(ds)
            self.solver.diag_shift = ds_cfg

    def _build_op(self, i, condition, y):
        particle = self._particles[i]
        args = (condition, y, *particle.natgrad_constants(condition))

        def fn(theta, *args_s):  # pure per-sample scalar; theta enters via functional_call
            return torch.func.functional_call(particle, theta, args_s)

        return PerSampleJacobian(fn, self._params[i], args, partial(self.unflatten, i))

    @torch.no_grad()
    def _direction(self, i, op, r, weights, pins=None):
        """(direction pytree, alpha to apply it with, step-control diagnostics).

        `alpha` already carries lr: under norm_constraint the cap and lr fold into a single scale,
        because capping the direction and then multiplying by lr again would realize a trust region
        of lr^2*C. `pins` is a PinChannel bound here, while this particle's factorization is the
        cached one, so the returned step is exactly free of the pinned moments."""
        extra = dict.fromkeys(self._STEP_CONTROL_KEYS)
        self.solver.factorize(op, r, weights=weights, chunk_size=self.chunk_size)
        self._damp_for(i)
        delta_flat = self.solver.apply_pinv(self.solver.rhs)
        if pins is not None:
            delta_flat = pins.bind(self.solver).neutralize(delta_flat)

        alpha = self.lr
        if not torch.isfinite(delta_flat).all():
            # a non-finite Jacobian must not be written into theta; report it as a refused step
            alpha = 0.0
        elif self.step_control == "norm_constraint":
            raw = float((self.solver.jvp(delta_flat) ** 2).sum())
            if math.isfinite(raw):
                alpha = min(self.lr, math.sqrt(self.norm_constraint_C / max(raw, 1e-12)))
            else:
                alpha = 0.0  # NaN would silently pass min(...) as "not capped"
            extra.update(
                # the norm of the step actually applied; a refused step has norm 0, not 0*inf
                metric_norm_sq=alpha * alpha * raw if alpha else 0.0,
                cap_scale=alpha,
                cap_active=alpha < self.lr,
            )
        return self.solver.unflatten(delta_flat), alpha, extra

    @torch.no_grad()
    def relinearize(self, i, condition, y, weights):
        """Factorize a fresh Jacobian at the LIVE theta and return the solver, for a pin solve that
        has walked away from the shape step's linearization. Overwrites the shared solver's cached
        factorization, so bind what you need before calling it again. `weights` must not be None
        here (it sets the rhs dtype/shape), unlike step_batch/_direction."""
        self.solver.factorize(
            self._build_op(i, condition, y),
            torch.zeros_like(weights),  # rhs unused: the caller supplies its own right-hand sides
            weights=weights,
            chunk_size=self.chunk_size,
        )
        self._damp_for(i)
        return self.solver

    @torch.no_grad()
    def step_batch(self, batch, apply=True):
        """One optimization step over all particles, keyed "loss", "step_scale", DIAGNOSTIC_KEYS.

        batch: one per-particle ``(condition, y, target, weights[, pins, w_fn])`` in
        self._particles order. apply=False reports diagnostics without moving theta (step_scale is
        None) but still binds each item's PinChannel, which Pins.solve then reuses."""
        if len(batch) != len(self._particles):
            raise ValueError(
                f"step_batch got {len(batch)} items for {len(self._particles)} particles"
            )
        info = {k: [] for k in ("loss", "step_scale", *self.DIAGNOSTIC_KEYS)}
        pres = []  # kept on device; one fetch for every species at the end
        for i, item in enumerate(batch):
            condition, y, target, weights = item[:4]
            pins = item[4] if len(item) > 4 else None
            # optional w_fn(values) -> weights, re-evaluated at each line-search candidate
            w_of = (item[5] if len(item) > 5 else None) or (lambda _vals, w=weights: w)
            op = self._build_op(i, condition, y)
            p_hat = op.value_and_jac(self.chunk_size)[0]
            r = p_hat - target
            pre = self._half_weighted_sq(r, w_of(p_hat))
            dtheta, alpha, extra = self._direction(i, op, r, weights, pins)
            if not apply:  # diagnostics-only: leave theta as-is
                step_scale = None
            elif alpha == 0.0:
                # refused: theta stays put. Not routed through _apply, since add_(nan, alpha=0) is
                # nan rather than a no-op.
                step_scale = 0.0
            elif self.step_control == "line_search":
                step_scale = self._line_search(i, op, target, w_of, dtheta, pre)
            else:
                self._apply(i, dtheta, alpha)
                step_scale = alpha
            if step_scale == 0.0:
                self._warn_refused(i)
            pres.append(pre)
            info["step_scale"].append(step_scale)
            diag = {**self.solver.diagnostics(), **extra}
            for k in self.DIAGNOSTIC_KEYS:
                info[k].append(diag[k])
        info["loss"] = torch.stack(pres).tolist() if pres else []
        self._opt_called = True  # what step() would set; a scheduler warns without it
        return info

    def _warn_refused(self, i):
        # a refused step leaves the species frozen at its previous shape; rate-limited
        self._zero_scale_hits += 1
        if self._zero_scale_hits == 1 or self._zero_scale_hits % 50 == 0:
            LOGGER.warning(
                f"[event] natgrad step refused (scale=0) species={i} hit={self._zero_scale_hits}"
            )

    @torch.no_grad()
    def _line_search(self, i, op, target, w_of, dtheta, pre):
        """Halve the step until the weighted loss does not increase; return that scale, or 0.0.

        The accept test weights `post` with w_of(candidate) while `_direction` solved for the frozen
        `weights`, so even a descent direction of the frozen-weight objective can be rejected."""
        snap = self.snapshot(i)
        scale = self.lr
        for _ in range(self.max_backtracks):
            for n in self._names[i]:
                self._params[i][n].copy_(snap[n]).add_(dtheta[n], alpha=scale)
            vals = op.values(chunk_size=self.chunk_size)
            post = self._half_weighted_sq(vals - target, w_of(vals))
            # one fused host read per backtrack instead of one per scalar; `pre` stays on device
            if bool(torch.isfinite(post) & (post <= pre)):
                return scale
            scale *= 0.5
        self.restore(i, snap)  # no acceptable step
        return 0.0
