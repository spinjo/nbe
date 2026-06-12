from __future__ import annotations

import math
from functools import partial

import torch

from .jacobian import FunctionSpaceJacobian
from .solvers import GramEighSolver


class _PrimeSR:
    """Tuning-free adaptive SPRING momentum (an add-on that only *sets* mu, not a new scheme).

    Per step it derives mu_k from the spectrum of the small Ns x Ns kernel T = J Jᵀ; the optimizer
    then runs the same SPRING update with mu = mu_k. Per-particle state (leading kernel eigenvectors
    U_prev and participation-ratio size m_prev of the previous step) is carried across steps and
    checkpointed. Options: eps_r_factor sets the numerical-rank tolerance
    (eps_r = eps_r_factor * Ns * machine_eps); mu_max caps mu_k (< 1; mu=1 diverges along ker S).
    """

    def __init__(self, n_particles, eps_r_factor=1.0, mu_max=0.999):
        if mu_max >= 1.0:
            raise ValueError(f"prime_sr_mu_max must be < 1, got {mu_max}")
        self.eps_r_factor = eps_r_factor
        self.mu_max = mu_max
        self._U_prev = [None] * n_particles  # leading kernel eigenvectors (Ns, m_prev)
        self._m_prev = [0] * n_particles  # ceil(alpha) of the previous step

    def mu(self, i, solver):
        s2, U = solver.kernel_eigh()  # eigenvalues descending, eigenvectors as columns
        ns = s2.shape[0]
        tiny = torch.finfo(s2.dtype).tiny
        smax = s2[0].clamp_min(tiny)
        eps_r = self.eps_r_factor * ns * torch.finfo(s2.dtype).eps
        rank = int((s2 > eps_r * smax).sum().clamp_min(1))
        alpha = float(
            s2.sum() ** 2 / (s2 * s2).sum().clamp_min(tiny)
        )  # participation ratio (<= rank)
        m = max(1, min(ns, math.ceil(alpha)))
        U_lead = U[:, :m]

        U_prev, m_prev = self._U_prev[i], self._m_prev[i]
        # U lives in sample space (R^Ns); it is incomparable across a changed batch size (e.g. the
        # partial last batch), so reset to mu=0 there, as on the first step.
        if U_prev is None or U_prev.shape[0] != ns:
            mu, beta = 0.0, None
        else:
            mm = min(m, m_prev)
            beta = float(torch.linalg.norm(U_lead[:, :mm].T @ U_prev[:, :mm]))  # Frobenius overlap
            mu = 1.0 - (1.0 - beta / math.sqrt(mm)) * (1.0 - (alpha / rank) ** 0.25)
            mu = float(min(max(mu, 0.0), self.mu_max))

        self._U_prev[i] = U_lead.detach()
        self._m_prev[i] = m
        return mu, {"alpha": alpha, "rank": rank, "beta": beta}

    def state_dict(self):
        return {
            "U_prev": [None if u is None else u.detach().cpu() for u in self._U_prev],
            "m_prev": list(self._m_prev),
        }

    def load_state_dict(self, sd, device):
        self._U_prev = [
            None if u is None else u.to(device=device, dtype=torch.float64) for u in sd["U_prev"]
        ]
        self._m_prev = list(sd["m_prev"])


class NaturalGradientOptimizer(torch.optim.Optimizer):
    """Factored natural-gradient (Gauss-Newton) optimizer.

    Solves the per-step least-squares update via a pluggable spectral `solver` and applies it to the
    live model parameters. Options:
      method            "factored" (Gauss-Newton via solver) or "gd" (plain summed-grad baseline).
      solver            _SpectralSolver instance (gram/naive/assembled); carries the regularization.
      lr                step size multiplier; the Gauss-Newton step is full at lr=1.0.
      chunk_size        caps the vmap tape when assembling the Jacobian; None = no chunking.
      track_sigma_alpha log the smallest singular value of J_alpha each step (cheap conditioning probe).
      step_control      "norm_constraint" caps the metric norm ||J.dtheta||^2 at norm_constraint_C;
                        "line_search" backtracks on the loss; "none" takes the raw lr*dtheta step.
      norm_constraint_C trust-region budget on ||J.dtheta||^2 (used when step_control=norm_constraint).
      use_momentum      enable SPRING momentum (history reuse); mu=0 reproduces the memoryless update.
                        Requires step_control norm_constraint or none -- SPRING assumes a fixed step,
                        so it is incompatible with line_search backtracking.
      momentum_mode     "fixed" (constant momentum_mu) or "prime_sr" (tuning-free adaptive mu_k).
      momentum_mu       SPRING momentum in [0, 1) for fixed mode; must be < 1 (mu=1 diverges on ker S).
      prime_sr_eps_r_factor  PRIME-SR numerical-rank tolerance factor (eps_r = factor*Ns*machine_eps).
      prime_sr_mu_max        PRIME-SR hard cap on mu_k (< 1).
    """

    def __init__(
        self,
        models,
        heads,
        *,
        method="factored",
        solver=None,
        lr=1.0,
        chunk_size=None,
        max_backtracks=30,
        track_sigma_alpha=False,
        step_control="none",
        norm_constraint_C=1.0e-3,
        use_momentum=False,
        momentum_mode="fixed",
        momentum_mu=0.9,
        prime_sr_eps_r_factor=1.0,
        prime_sr_mu_max=0.999,
    ):
        self._models = list(models)
        self._heads = list(heads)
        all_params = [p for m in self._models for p in m.parameters()]
        super().__init__(all_params, defaults=dict(lr=lr))
        self._params = [dict(m.named_parameters()) for m in self._models]  # live theta views
        self._names = [list(p.keys()) for p in self._params]
        self._shapes = [
            [p[n].shape for n in names] for p, names in zip(self._params, self._names, strict=True)
        ]
        self._numel = [
            sum(sh.numel() for sh in shapes) for shapes in self._shapes
        ]  # Np per particle
        self.method = method
        self.chunk_size = chunk_size
        self.max_backtracks = max_backtracks
        self.solver = solver or GramEighSolver()
        self.track_sigma_alpha = track_sigma_alpha

        if step_control not in ("line_search", "norm_constraint", "none"):
            raise ValueError(f"unknown step_control {step_control!r}")
        self.step_control = step_control
        self.norm_constraint_C = norm_constraint_C

        self.use_momentum = bool(use_momentum)
        self.momentum_mode = momentum_mode
        self.mu = float(momentum_mu)
        self._prime_sr = None
        if self.use_momentum:
            if (
                self.step_control == "line_search"
            ):  # SPRING assumes a fixed step; backtracking breaks it
                raise ValueError("momentum is not supported with step_control='line_search'")
            if self.momentum_mode == "prime_sr":
                self._prime_sr = _PrimeSR(len(self._models), prime_sr_eps_r_factor, prime_sr_mu_max)
            elif self.momentum_mode == "fixed":
                if self.mu >= 1.0:  # mu=1 diverges along the kernel of S
                    raise ValueError(f"momentum_mu must be < 1, got {self.mu}")
            else:
                raise ValueError(f"unknown momentum_mode {self.momentum_mode!r}")
        self._phi = [None] * len(self._models)  # SPRING state per particle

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
    def _apply(self, i, dtheta):  # theta_i <- theta_i + lr*dtheta
        for n in self._names[i]:
            self._params[i][n].add_(dtheta[n], alpha=self.lr)

    def _forward(self, i, rho, y):
        with torch.no_grad():
            params = self._models[i](rho)  # (Ns, Na); values only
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
        return FunctionSpaceJacobian(
            self._models[i],
            self._params[i],
            rho,
            J_alpha,
            partial(self.flatten, i),
            partial(self.unflatten, i),
        )

    def _zeros_phi(self, i):
        dev = next(iter(self._params[i].values())).device
        return torch.zeros(self._numel[i], dtype=torch.float64, device=dev)

    @torch.no_grad()
    def _direction(self, i, op, r, weights):
        """Update direction (theta-pytree) plus step-control diagnostics."""
        extra = {
            k: None
            for k in (
                "metric_norm_sq",
                "scale",
                "cap_active",
                "mu",
                "prime_alpha",
                "prime_rank",
                "prime_beta",
            )
        }
        if self.method == "gd":
            wr = r if weights is None else weights * r
            return op.rmatvec(-wr), extra
        if self.method != "factored":
            raise ValueError(f"unknown method {self.method!r}")

        self.solver.factorize(op, r, weights=weights, chunk_size=self.chunk_size)
        eps_bar = self.solver.rhs

        if self.use_momentum:  # SPRING: phi <- mu*phi + pinv(eps_bar - mu*(J @ phi))
            if self._prime_sr is not None:  # adaptive mu_k from the kernel spectrum
                mu, pdiag = self._prime_sr.mu(i, self.solver)
                extra.update(
                    prime_alpha=pdiag["alpha"], prime_rank=pdiag["rank"], prime_beta=pdiag["beta"]
                )
            else:
                mu = self.mu
            extra["mu"] = mu
            phi = self._phi[i] if self._phi[i] is not None else self._zeros_phi(i)
            delta_flat = mu * phi + self.solver.apply_pinv(eps_bar - mu * self.solver.jvp(phi))
        else:
            delta_flat = self.solver.apply_pinv(eps_bar)

        if self.step_control == "norm_constraint":
            metric_norm_sq = float((self.solver.jvp(delta_flat) ** 2).sum())
            scale = min(1.0, math.sqrt(self.norm_constraint_C / max(metric_norm_sq, 1e-12)))
            delta_flat = delta_flat * scale
            extra.update(metric_norm_sq=metric_norm_sq, scale=scale, cap_active=scale < 1.0)

        if self.use_momentum:  # store the applied increment so SPRING reuse matches the trajectory
            self._phi[i] = delta_flat

        return self.solver.unflatten(delta_flat), extra

    @torch.no_grad()
    def step(self, closure):
        # closure() called once; line search re-runs only loss()
        batch = closure()
        keys = (
            "loss",
            "step_scale",
            "sigma_min",
            "sigma_alpha_min",
            "rank",
            "n_truncated",
            "sigma_max",
            "metric_norm_sq",
            "scale",
            "cap_active",
            "mu",
            "prime_alpha",
            "prime_rank",
            "prime_beta",
        )
        info = {k: [] for k in keys}
        for i, (rho, y, target, weights) in enumerate(batch):
            _, p_hat, J_alpha = self._forward(i, rho, y)
            r = p_hat - target
            op = self._build_op(i, rho, J_alpha)
            pre = self._half_weighted_sq(r, weights).item()  # pre-update loss
            dtheta, extra = self._direction(i, op, r, weights)
            if self.step_control == "line_search":
                step_scale = self._line_search(i, rho, y, target, weights, dtheta, pre)
            else:  # norm_constraint / none: take the (already-constrained) step scaled by lr
                self._apply(i, dtheta)
                step_scale = self.lr
            info["loss"].append(pre)
            info["step_scale"].append(step_scale)
            info["sigma_min"].append(getattr(self.solver, "sigma_min", None))
            info["sigma_alpha_min"].append(
                self._sigma_alpha_min(J_alpha) if self.track_sigma_alpha else None
            )
            info["rank"].append(getattr(self.solver, "rank", None))
            info["n_truncated"].append(getattr(self.solver, "n_truncated", None))
            info["sigma_max"].append(getattr(self.solver, "sigma_max", None))
            for k in (
                "metric_norm_sq",
                "scale",
                "cap_active",
                "mu",
                "prime_alpha",
                "prime_rank",
                "prime_beta",
            ):
                info[k].append(extra[k])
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
        for n in self._names[i]:  # no acceptable step: restore theta
            self._params[i][n].copy_(snap[n])
        return 0.0

    @staticmethod
    def _sigma_alpha_min(J_alpha):
        """Smallest singular value of J_alpha -- a cheap conditioning probe."""
        return float(torch.linalg.svdvals(J_alpha).min())

    def state_dict(self):
        sd = super().state_dict()
        sd["natgrad_phi"] = [None if p is None else p.detach().cpu() for p in self._phi]
        if self._prime_sr is not None:
            sd["natgrad_prime_sr"] = self._prime_sr.state_dict()
        return sd

    def load_state_dict(self, state_dict):
        state_dict = dict(state_dict)  # don't mutate the caller's dict
        phi = state_dict.pop("natgrad_phi", None)
        prime_sr = state_dict.pop("natgrad_prime_sr", None)
        super().load_state_dict(state_dict)
        if phi is not None:
            self._phi = [
                None if p is None else p.to(device=self._zeros_phi(i).device, dtype=torch.float64)
                for i, p in enumerate(phi)
            ]
        if prime_sr is not None and self._prime_sr is not None:
            self._prime_sr.load_state_dict(prime_sr, self._zeros_phi(0).device)
