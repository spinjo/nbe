from __future__ import annotations

import math

import torch

from .jacobian import PerSampleJacobian
from .solvers import NaiveEighSolver, spectrum_diagnostics


class NaturalGradientOptimizer(torch.optim.Optimizer):
    """Gauss-Newton optimizer over each particle's requires_grad named_parameters, differentiating
    its pure forward(condition_s, y_s, *natgrad_constants(condition)).

    Per particle and batch the step is d = -(G + lam e_max I)^-1 g under the solver's filter, lam
    the particle's diag_shift; the trial along d is halved from lr until the batch loss does not
    increase (a line search). A step that fails throughout leaves theta where it was."""

    STEP_KEYS = ("step_scale", "rejects")
    DIAGNOSTIC_KEYS = ("sigma_max", "sigma_min", "rank", "n_truncated", "dof")
    _TRIES = 30  # loss tests per step
    # a predicted decrease below this many ulps of the loss's terms is round-off, not a gain
    _RESOLUTION = 16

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

    def rebuild(self, particles, diag_shifts=None):
        """These settings over other particles (the parameters are captured at construction)."""
        return type(self)(
            particles,
            solver=self.solver,
            lr=self.lr,
            chunk_size=self.chunk_size,
            diag_shifts=diag_shifts,
        )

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

    def flat(self, i):
        """Particle i's live theta as one vector, in add_flat's order."""
        return torch.cat([p.detach().reshape(-1) for p in self._params[i].values()])

    def unflatten(self, i, flat):
        """{name: tensor} of a flat theta in add_flat's order: a functional_call's params."""
        out, off = {}, 0
        for name, param in self._params[i].items():
            out[name] = flat[off : off + param.numel()].reshape(param.shape)
            off += param.numel()
        return out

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
        self.solver.factorize(J, rhs, weights=weights, diag_shift=self._diag_shifts[i])
        return self.solver

    @torch.no_grad()
    def step_batch(self, batch, apply=True):
        """One step per particle over items (condition, y, target, weights[, channel, w_fn, read]);
        apply=False reports diagnostics and binds each channel without moving theta. read (Ns,):
        info["influence"] holds the rows' weights a of the applied step along it, read . (J dtheta)
        = a . (target - values) to first order, and info["fit_residual"] the residual the step's
        linear model leaves, target - values - J delta at the full direction delta (None without a
        read)."""
        if len(batch) != len(self._particles):
            raise ValueError(f"step_batch got {len(batch)} items, {len(self._particles)} particles")
        info = {
            k: [] for k in (*self.STEP_KEYS, *self.DIAGNOSTIC_KEYS, "influence", "fit_residual")
        }
        # kept on device; every species' loss and solver spectrum come back in one fetch at the end
        losses, spectra = [], []
        for i, item in enumerate(batch):
            condition, y, target, weights, channel, w_fn, read = (*item, None, None, None)[:7]
            weight_fn = w_fn or (lambda _values, w=weights: w)
            op = self._build_op(i, condition, y)
            pre = self._loss(op.values, target, weight_fn)
            solver = self._factorize(i, op.J, op.values - target, weights)
            spectra.append(solver.spectrum)
            if channel is not None:  # the step is projected off the moments the channel binds
                channel.bind(solver)
            out = self._step(i, op, target, weights, weight_fn, channel, pre) if apply else {}
            losses.append(pre)
            for k in self.STEP_KEYS:
                info[k].append(out.get(k))
            influence = residual = None
            if apply and read is not None:
                influence = self._influence(op, weights, channel, read, out["step_scale"])
                residual = out["fit_residual"]
            info["influence"].append(influence)
            info["fit_residual"].append(residual)
        rows = torch.cat([torch.stack(losses)[:, None], torch.stack(spectra)], dim=1).tolist()
        info["loss"] = [loss for loss, *_ in rows]
        for _, *spectrum in rows:
            diagnostics = spectrum_diagnostics(spectrum)
            for k in self.DIAGNOSTIC_KEYS:
                info[k].append(diagnostics[k])
        self._opt_called = True  # what step() would set; a scheduler warns without it
        return info

    def _direction(self, op, r, weights, channel):
        """The step under the solver's filter, projected by the channel, J d, and its linear model's
        (g.d, |J d|^2_W, finite), fetched in one read."""
        delta = self.solver.apply_pinv(self.solver.rhs)
        if channel is not None:
            delta = channel.neutralize(delta)
        Jd = op.J @ delta
        wJd = Jd if weights is None else weights * Jd
        finite = torch.isfinite(delta).all().to(Jd.dtype)
        terms = torch.stack([(wJd * r).sum(), (wJd * Jd).sum(), finite])
        return delta, Jd, *terms.tolist()

    def _influence(self, op, weights, channel, read, scale):
        """The applied step's first-order row weights along read: the transpose of r -> read . J
        scale neutralize(pinv(sqrt(w) r)), on the factorization the step used."""
        if not scale:  # refused or not tried: theta did not move
            return torch.zeros_like(read)
        vec = op.J.T @ read
        if channel is not None:
            vec = channel.neutralize_adjoint(vec)
        a = self.solver.apply_pinv_adjoint(vec)
        return scale * (a if weights is None else weights.sqrt() * a)

    @torch.no_grad()
    def _step(self, i, op, target, weights, weight_fn, channel, pre):
        """Move particle i by its first passing trial, or leave it if none passes. Returns the
        STEP_KEYS: step_scale the alpha applied (0.0 when refused, None when the step promised
        no decrease above round-off and was not tried: pins that fix every degree of freedom),
        rejects the failed loss tests."""
        r = op.values - target
        wr = r if weights is None else weights * r
        # the loss's own resolution: round-off of its terms through values and residuals alike
        pre, res = torch.stack([pre, (wr.abs() * (op.values.abs() + r.abs())).sum()]).tolist()
        tol = self._RESOLUTION * torch.finfo(r.dtype).eps * res
        delta, Jd, ga, gb, ok = self._direction(op, r, weights, channel)
        snap = self.snapshot(i)
        scale, rejects, passed, no_gain = self.lr, 0, False, False
        for _ in range(self._TRIES):
            pred = -(scale * ga + 0.5 * scale * scale * gb)  # the linear model's decrease
            if not (ok and pred > tol):  # nothing measurable left to gain, or a non-finite step
                no_gain = bool(ok) and not rejects
                break
            self.restore(i, snap)
            self.add_flat(i, delta, alpha=scale)
            post = float(self._loss(op.evaluate(), target, weight_fn))
            if math.isfinite(post) and post <= pre:
                passed = True
                break
            rejects += 1
            scale *= 0.5
        if not passed:
            self.restore(i, snap)
            scale = None if no_gain else 0.0
        return dict(step_scale=scale, rejects=rejects, fit_residual=-r - Jd)
