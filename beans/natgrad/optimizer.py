from __future__ import annotations

import torch
import torch.func

from .jacobian import PerSampleJacobian
from .solvers import NaiveEighSolver


class NaturalGradientOptimizer(torch.optim.Optimizer):
    """Natural-gradient (Gauss-Newton) optimizer differentiating directly through the particles.

    Each particle exposes a pure per-sample forward(condition_s, y_s, *consts_s) plus
    natgrad_constants(condition); theta is its requires_grad named_parameters().
    """

    DIAGNOSTIC_KEYS = ("sigma_min", "rank", "n_truncated", "sigma_max", "dof")
    _BACKTRACKS = 30

    def __init__(self, particles, *, solver=None, lr=1.0, chunk_size=None):
        self._particles = list(particles)
        # live theta views; requires_grad filtering is the freezing mechanism
        self._params = [
            {n: p for n, p in part.named_parameters() if p.requires_grad}
            for part in self._particles
        ]
        super().__init__([p for d in self._params for p in d.values()], defaults=dict(lr=lr))
        self.chunk_size = chunk_size
        self.solver = solver or NaiveEighSolver()

    @property
    def lr(self):
        return self.param_groups[0]["lr"]

    def unflatten(self, i, vec):
        out, off = {}, 0
        for name, param in self._params[i].items():
            ne = param.numel()
            out[name] = vec[off : off + ne].reshape(param.shape)
            off += ne
        return out

    @torch.no_grad()
    def snapshot(self, i):
        return {n: p.detach().clone() for n, p in self._params[i].items()}

    @torch.no_grad()
    def restore(self, i, snap):
        for name, param in self._params[i].items():
            param.copy_(snap[name])

    @torch.no_grad()
    def add_flat(self, i, delta_flat, alpha=1.0):
        """theta += alpha*delta in place; alpha is a plain scale, not lr."""
        for name, upd in self.unflatten(i, delta_flat).items():
            self._params[i][name].add_(upd, alpha=alpha)

    @staticmethod
    def _half_weighted_sq(r, weights):
        wr = r if weights is None else weights * r
        return 0.5 * (wr * r).sum()

    def _build_op(self, i, condition, y):
        particle = self._particles[i]
        args = (condition, y, *particle.natgrad_constants(condition))

        def fn(theta, *args_s):
            return torch.func.functional_call(particle, theta, args_s)

        return PerSampleJacobian(fn, self._params[i], args, self.chunk_size)

    def _factorize(self, i, op, rhs, weights):
        """Factorize into the shared solver, replacing its cache, at this particle's own damping
        when it declares one; the configured damping is restored for the next particle."""
        self.solver.factorize(op, rhs, weights=weights)
        shift = self._particles[i].solver_diag_shift
        configured = self.solver.diag_shift
        if shift is not None and shift != configured:
            self.solver.refilter(shift)
            self.solver.diag_shift = configured
        return self.solver

    @torch.no_grad()
    def _direction(self, i, op, r, weights, channel=None):
        """Flat Gauss-Newton direction, free of the moments `channel` binds against this
        factorization."""
        self._factorize(i, op, r, weights)
        delta_flat = self.solver.apply_pinv(self.solver.rhs)
        if channel is not None:
            delta_flat = channel.bind(self.solver).neutralize(delta_flat)
        return delta_flat

    @torch.no_grad()
    def relinearize(self, i, condition, y, weights):
        """Factorize a fresh Jacobian at the live theta and return the solver; its cache is shared,
        so bind what you need before the next call. `weights` sets the rhs dtype and shape."""
        return self._factorize(
            i, self._build_op(i, condition, y), torch.zeros_like(weights), weights
        )

    @torch.no_grad()
    def step_batch(self, batch, apply=True):
        """One line-searched step over all particles, keyed "loss", "step_scale", DIAGNOSTIC_KEYS.

        batch: one per-particle (condition, y, target, weights[, channel, w_fn]) in self._particles
        order. apply=False reports diagnostics without moving theta (step_scale is None) but still
        binds each item's PinChannel, which Pins.solve then reuses."""
        if len(batch) != len(self._particles):
            raise ValueError(
                f"step_batch got {len(batch)} items for {len(self._particles)} particles"
            )
        info = {k: [] for k in ("loss", "step_scale", *self.DIAGNOSTIC_KEYS)}
        losses = []  # kept on device; one fetch for every species at the end
        for i, item in enumerate(batch):
            condition, y, target, weights, channel, w_fn = (*item, None, None)[:6]
            weight_fn = w_fn or (lambda _values, w=weights: w)
            op = self._build_op(i, condition, y)
            p_hat = op.values
            r = p_hat - target
            pre = self._half_weighted_sq(r, weight_fn(p_hat))
            delta_flat = self._direction(i, op, r, weights, channel)
            if not apply:
                step_scale = None
            elif not torch.isfinite(delta_flat).all():
                step_scale = 0.0  # add_(nan, alpha=0) is nan, not a no-op: never write it
            else:
                step_scale = self._line_search(i, op, target, weight_fn, delta_flat, pre)
            losses.append(pre)
            info["step_scale"].append(step_scale)
            for k in self.DIAGNOSTIC_KEYS:
                info[k].append(getattr(self.solver, k))
        info["loss"] = torch.stack(losses).tolist()
        self._opt_called = True  # what step() would set; a scheduler warns without it
        return info

    @torch.no_grad()
    def _line_search(self, i, op, target, weight_fn, delta_flat, pre):
        """Halve the step from lr until the weighted loss does not increase; return that scale, or
        0.0 with theta restored."""
        snap = self.snapshot(i)
        scale = self.lr
        for _ in range(self._BACKTRACKS):
            self.restore(i, snap)
            self.add_flat(i, delta_flat, alpha=scale)
            values = op.evaluate()
            post = self._half_weighted_sq(values - target, weight_fn(values))
            if bool(torch.isfinite(post) & (post <= pre)):  # one fused host read per backtrack
                return scale
            scale *= 0.5
        self.restore(i, snap)
        return 0.0
