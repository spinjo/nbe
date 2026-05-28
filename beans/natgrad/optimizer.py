from __future__ import annotations

import math
from functools import partial

import torch

from .jacobian import FunctionSpaceJacobian
from .solvers import GramEighSolver


class NaturalGradientOptimizer(torch.optim.Optimizer):
    def __init__(self, models, heads, *, method="factored", solver=None, lr=1.0,
                 chunk_size=None, line_search=None, max_backtracks=30, track_sigma_alpha=False):
        self._models = list(models)
        self._heads = list(heads)
        all_params = [p for m in self._models for p in m.parameters()]
        super().__init__(all_params, defaults=dict(lr=lr))
        self._params = [dict(m.named_parameters()) for m in self._models]  # live theta views
        self._names = [list(p.keys()) for p in self._params]
        self._shapes = [[p[n].shape for n in names]
                        for p, names in zip(self._params, self._names)]
        self.method = method
        self.chunk_size = chunk_size
        self.line_search = line_search          # None -> full step; "backtracking" -> _line_search
        self.max_backtracks = max_backtracks
        self.solver = solver or GramEighSolver()
        self.track_sigma_alpha = track_sigma_alpha

    @property
    def lr(self):
        return self.param_groups[0]["lr"]

    def flatten(self, i, tree):
        return torch.cat([tree[n].reshape(-1) for n in self._names[i]])

    def unflatten(self, i, vec):
        out, off = {}, 0
        for n, sh in zip(self._names[i], self._shapes[i]):
            ne = sh.numel()
            out[n] = vec[off:off + ne].reshape(sh)
            off += ne
        return out

    @torch.no_grad()
    def _apply(self, i, dtheta):                         # theta_i <- theta_i + lr*dtheta
        for n in self._names[i]:
            self._params[i][n].add_(dtheta[n], alpha=self.lr)

    def _forward(self, i, rho, y):
        with torch.no_grad():
            params = self._models[i](rho)                # (Ns, Na); values only
        p_hat, J_alpha = self._heads[i].prob_and_jac_alpha(params, y)
        return params, p_hat, J_alpha

    @staticmethod
    def _half_weighted_sq(r, weights):
        wr = r if weights is None else weights * r
        return 0.5 * (wr * r).sum()

    @torch.no_grad()
    def loss(self, i, rho, y, target, weights=None):
        r = self._heads[i].prob(self._models[i](rho), y) - target
        return self._half_weighted_sq(r, weights).item()

    def _build_op(self, i, rho, J_alpha):
        return FunctionSpaceJacobian(self._models[i], self._params[i], rho, J_alpha,
                                     partial(self.flatten, i), partial(self.unflatten, i))

    @torch.no_grad()
    def step(self, closure):
        # closure() called once; line search re-runs only loss() (Jacobian/solve happen once)
        batch = closure()
        keys = ("loss", "step_scale", "sigma_min", "sigma_alpha_min", "rank",
                "n_truncated", "sigma_max")
        info = {k: [] for k in keys}
        for i, (rho, y, target, weights) in enumerate(batch):
            _, p_hat, J_alpha = self._forward(i, rho, y)
            r = p_hat - target
            op = self._build_op(i, rho, J_alpha)
            dtheta = self._pullback(op, r, weights)
            pre = self._half_weighted_sq(r, weights).item()   # pre-update loss
            if self.line_search is None:
                self._apply(i, dtheta)
                step_scale = self.lr
            else:
                step_scale = self._line_search(i, rho, y, target, weights, dtheta, pre)
            info["loss"].append(pre)
            info["step_scale"].append(step_scale)
            # solver diagnostics are None in gd mode (no solve); sigma_alpha_min is gated off by default
            info["sigma_min"].append(getattr(self.solver, "sigma_min", None))
            info["sigma_alpha_min"].append(
                self._sigma_alpha_min(J_alpha) if self.track_sigma_alpha else None
            )
            info["rank"].append(getattr(self.solver, "rank", None))
            info["n_truncated"].append(getattr(self.solver, "n_truncated", None))
            info["sigma_max"].append(getattr(self.solver, "sigma_max", None))
        return info

    @torch.no_grad()
    def _line_search(self, i, rho, y, target, weights, dtheta, pre):
        # writes theta in place (not via _apply, which would double-scale with lr)
        snap = {n: self._params[i][n].detach().clone() for n in self._names[i]}
        scale = self.lr
        for _ in range(self.max_backtracks):
            for n in self._names[i]:
                self._params[i][n].copy_(snap[n]).add_(dtheta[n], alpha=scale)
            post = self.loss(i, rho, y, target, weights)
            if math.isfinite(post) and post <= pre:
                return scale
            scale *= 0.5
        for n in self._names[i]:                         # no acceptable step: restore theta
            self._params[i][n].copy_(snap[n])
        return 0.0

    @staticmethod
    def _sigma_alpha_min(J_alpha):
        """Smallest singular value of J_alpha -- a cheap conditioning probe."""
        return float(torch.linalg.svdvals(J_alpha).min())

    def _pullback(self, op, r, weights):
        if self.method == "gd":                          # plain GD (= summed .grad; baseline)
            wr = r if weights is None else weights * r
            return op.rmatvec(-wr)
        if self.method == "factored":
            return self.solver.solve(op, r, weights=weights, chunk_size=self.chunk_size)
        raise ValueError(f"unknown method {self.method!r}; expected 'gd' or 'factored'")
