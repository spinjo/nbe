from __future__ import annotations

import torch
import torch.func

from .jacobian import PerSampleJacobian
from .solvers import NaiveEighSolver, spectrum_diagnostics


class NaturalGradientOptimizer(torch.optim.Optimizer):
    """Gauss-Newton optimizer over each particle's requires_grad named_parameters, differentiating
    its pure forward(condition_s, y_s, *natgrad_constants(condition))."""

    DIAGNOSTIC_KEYS = ("sigma_max", "sigma_min", "rank", "n_truncated", "dof")
    _BACKTRACKS = 30

    def __init__(self, particles, *, solver=None, lr=1.0, chunk_size=None, diag_shifts=None):
        self._particles = list(particles)
        # live theta views; requires_grad filtering is the freezing mechanism
        self._params = [
            {n: p for n, p in part.named_parameters() if p.requires_grad}
            for part in self._particles
        ]
        super().__init__([p for d in self._params for p in d.values()], defaults=dict(lr=lr))
        self.chunk_size = chunk_size
        self.solver = solver or NaiveEighSolver()
        # per-particle damping in place of solver.diag_shift; a None entry keeps solver.diag_shift
        self._diag_shifts = list(diag_shifts or [None] * len(self._particles))

    @property
    def lr(self):
        return self.param_groups[0]["lr"]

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
        off = 0
        for param in self._params[i].values():
            ne = param.numel()
            param.add_(delta_flat[off : off + ne].reshape(param.shape), alpha=alpha)
            off += ne

    @staticmethod
    def _loss(values, target, weight_fn):
        r = values - target
        weights = weight_fn(values)
        wr = r if weights is None else weights * r
        return 0.5 * (wr * r).sum()

    def _build_op(self, i, condition, y):
        particle = self._particles[i]
        args = (condition, y, *particle.natgrad_constants(condition))

        def fn(theta, *args_s):
            return torch.func.functional_call(particle, theta, args_s)

        return PerSampleJacobian(fn, self._params[i], args, self.chunk_size)

    def _factorize(self, i, J, rhs, weights):
        """Factorize into the shared solver at this particle's own damping, restoring the
        configured damping for the next particle."""
        self.solver.factorize(J, rhs, weights=weights)
        shift = self._diag_shifts[i]
        configured = self.solver.diag_shift
        if shift is not None and shift != configured:
            self.solver.refilter(shift)
            self.solver.diag_shift = configured
        return self.solver

    @torch.no_grad()
    def _direction(self, i, op, r, weights, channel):
        """Flat Gauss-Newton direction, with any moments channel binds projected out."""
        solver = self._factorize(i, op.J, r, weights)
        delta_flat = solver.apply_pinv(solver.rhs)
        return delta_flat if channel is None else channel.bind(solver).neutralize(delta_flat)

    @torch.no_grad()
    def relinearize(self, i, condition, y, weights):
        """Factorize a fresh Jacobian at the live theta; the solver cache is shared, so bind what
        you need before the next call."""
        J = self._build_op(i, condition, y).J
        return self._factorize(i, J, torch.zeros_like(weights), weights)

    @torch.no_grad()
    def step_batch(self, batch, apply=True):
        """One line-searched step per particle over items (condition, y, target, weights[, channel,
        w_fn]); apply=False reports diagnostics and binds each channel without moving theta."""
        if len(batch) != len(self._particles):
            raise ValueError(f"step_batch got {len(batch)} items, {len(self._particles)} particles")
        info = {k: [] for k in ("step_scale", *self.DIAGNOSTIC_KEYS)}
        # kept on device; every species' loss and solver spectrum come back in one fetch at the end
        losses, spectra, min_dims = [], [], []
        for i, item in enumerate(batch):
            condition, y, target, weights, channel, w_fn = (*item, None, None)[:6]
            weight_fn = w_fn or (lambda _values, w=weights: w)
            op = self._build_op(i, condition, y)
            values = op.values
            pre = self._loss(values, target, weight_fn)
            delta_flat = self._direction(i, op, values - target, weights, channel)
            step_scale = (
                self._line_search(i, op, target, weight_fn, delta_flat, pre) if apply else None
            )
            losses.append(pre)
            spectra.append(self.solver.spectrum)
            min_dims.append(self.solver.min_dim)
            info["step_scale"].append(step_scale)
        n = len(losses)
        fetched = torch.cat([torch.stack(losses), *spectra]).tolist()
        info["loss"] = fetched[:n]
        for i, min_dim in enumerate(min_dims):
            diagnostics = spectrum_diagnostics(fetched[n + 4 * i : n + 4 * i + 4], min_dim)
            for k in self.DIAGNOSTIC_KEYS:
                info[k].append(diagnostics[k])
        self._opt_called = True  # what step() would set; a scheduler warns without it
        return info

    @torch.no_grad()
    def _line_search(self, i, op, target, weight_fn, delta_flat, pre):
        """Halve the step from lr until the weighted loss does not increase; return that scale, or
        0.0 leaving theta where it started."""
        if not torch.isfinite(delta_flat).all():
            return 0.0  # add_ writes nan even at alpha=0: never let one reach theta
        snap = self.snapshot(i)
        scale = self.lr
        for _ in range(self._BACKTRACKS):
            self.restore(i, snap)
            self.add_flat(i, delta_flat, alpha=scale)
            post = self._loss(op.evaluate(), target, weight_fn)
            if bool(torch.isfinite(post) & (post <= pre)):  # one fused host read per backtrack
                return scale
            scale *= 0.5
        self.restore(i, snap)
        return 0.0
