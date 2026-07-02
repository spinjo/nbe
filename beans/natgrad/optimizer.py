from __future__ import annotations

import math
from functools import partial

import torch
import torch.func

from .jacobian import PerSampleJacobian
from .solvers import GramEighSolver


class _PrimeSR:
    """Tuning-free adaptive SPRING momentum: derives mu_k from the Gram spectrum in the solver's
    NATIVE space via spectrum_and_vectors() (reuses the cached factor; no extra Ns x Ns eigh for
    Np << Ns). alpha/rank are spectrum-only; beta is the leading-subspace overlap across steps.
    Per-particle state carried across steps and checkpointed. mu_max < 1 (mu=1 diverges along ker S)."""

    def __init__(self, n_particles, eps_r_factor=1.0, mu_max=0.999):
        if mu_max >= 1.0:
            raise ValueError(f"prime_sr_mu_max must be < 1, got {mu_max}")
        self.eps_r_factor = eps_r_factor
        self.mu_max = mu_max
        self._U_prev = [None] * n_particles  # leading eigenvectors (native_dim, m_prev)
        self._m_prev = [0] * n_particles  # ceil(alpha) of the previous step

    def mu(self, i, solver):
        """Adaptive mu_k for particle ``i`` and its ``(mu, {alpha, rank, beta})`` diagnostics."""
        s2, U = (
            solver.spectrum_and_vectors()
        )  # native space; eigenvalues desc, eigenvectors as cols
        native_dim = s2.shape[0]
        tiny = torch.finfo(s2.dtype).tiny
        smax = s2[0].clamp_min(tiny)
        eps_r = self.eps_r_factor * native_dim * torch.finfo(s2.dtype).eps
        rank = int((s2 > eps_r * smax).sum().clamp_min(1))
        alpha = float(
            s2.sum() ** 2 / (s2 * s2).sum().clamp_min(tiny)
        )  # participation ratio (<= rank)
        m = max(1, min(native_dim, math.ceil(alpha)))
        U_lead = U[:, :m]

        U_prev, m_prev = self._U_prev[i], self._m_prev[i]
        # reset only if the native dimension changed (params frozen/unfrozen), not on a batch change
        if U_prev is None or U_prev.shape[0] != native_dim:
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
    """Natural-gradient (Gauss-Newton) optimizer differentiating directly through the particles.

    Each particle exposes a pure per-sample ``forward(rho_s, y_s, *consts_s)`` plus
    ``natgrad_constants(rho)``; theta is its requires_grad ``named_parameters()``. Each step builds a
    ``PerSampleJacobian``, forms the update direction, and applies it to the live parameters.

    direction "gauss_newton"|"gradient"; step_control "none"|"line_search"|"norm_constraint" (caps
    ||J.dtheta||^2 at norm_constraint_C). SPRING momentum (momentum_mu in [0,1), or adaptive
    momentum_mode="prime_sr") requires step_control != "line_search" (fixed step).
    """

    # diagnostics surfaced per step; experiments build their metric set from these.
    _SOLVER_DIAG_KEYS = ("sigma_min", "rank", "n_truncated", "sigma_max")
    _STEP_CONTROL_KEYS = ("metric_norm_sq", "scale", "cap_active")
    _MOMENTUM_KEYS = ("mu", "prime_alpha", "prime_rank", "prime_beta")
    DIAGNOSTIC_KEYS = _SOLVER_DIAG_KEYS + _STEP_CONTROL_KEYS + _MOMENTUM_KEYS

    def __init__(
        self,
        particles,
        *,
        direction="gauss_newton",
        solver=None,
        lr=1.0,
        chunk_size=None,
        max_backtracks=30,
        step_control="none",
        norm_constraint_C=1.0e-3,
        use_momentum=False,
        momentum_mode="fixed",
        momentum_mu=0.9,
        prime_sr_eps_r_factor=1.0,
        prime_sr_mu_max=0.999,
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
        if direction not in ("gauss_newton", "gradient"):
            raise ValueError(f"unknown direction {direction!r}")
        self.direction = direction
        self.chunk_size = chunk_size
        self.max_backtracks = max_backtracks
        self.solver = solver or GramEighSolver()

        if step_control not in ("line_search", "norm_constraint", "none"):
            raise ValueError(f"unknown step_control {step_control!r}")
        self.step_control = step_control
        self.norm_constraint_C = norm_constraint_C

        self.use_momentum = bool(use_momentum)
        self.momentum_mode = momentum_mode
        self.mu = float(momentum_mu)
        self._prime_sr = None
        if self.use_momentum:
            if self.step_control == "line_search":  # SPRING needs a fixed step
                raise ValueError("momentum is not supported with step_control='line_search'")
            if self.momentum_mode == "prime_sr":
                self._prime_sr = _PrimeSR(
                    len(self._particles), prime_sr_eps_r_factor, prime_sr_mu_max
                )
            elif self.momentum_mode == "fixed":
                if self.mu >= 1.0:  # mu=1 diverges along ker S
                    raise ValueError(f"momentum_mu must be < 1, got {self.mu}")
            else:
                raise ValueError(f"unknown momentum_mode {self.momentum_mode!r}")
        self._phi = [None] * len(self._particles)  # SPRING state per particle

    @property
    def lr(self):
        return self.param_groups[0]["lr"]

    def reset_momentum(self):
        """Drop the SPRING/PRIME-SR history (the accumulated increment phi and PRIME-SR's kernel
        subspace). Used when switching optimization phases (e.g. pretrain -> march), where the carried
        direction is stale against the new target."""
        self._phi = [None] * len(self._particles)
        if self._prime_sr is not None:
            self._prime_sr = _PrimeSR(
                len(self._particles), self._prime_sr.eps_r_factor, self._prime_sr.mu_max
            )

    def set_inner_step(
        self,
        *,
        step_control,
        use_momentum,
        lr=None,
        momentum_mode=None,
        momentum_mu=None,
        norm_constraint_C=None,
        prime_sr_mu_max=None,
    ):
        """Reconfigure the inner step in place (resets momentum history). Used to hand the stepping
        loop a different inner step than the pretrain: either a clean line_search (adaptive full-GN
        step + backtracking, robust to MC noise but chases it), or a small fixed/trust-region step
        with SPRING/PRIME-SR momentum (filters the noisy collision across Picard iters -> smoother
        stepped n(x)). momentum with step_control='line_search' is rejected (SPRING needs a fixed
        step). momentum_mode ('prime_sr'|'fixed') rebuilds the momentum machinery so the stepping
        mode is independent of the pretrain's; momentum_mu sets the fixed-mode coefficient."""
        if step_control not in ("line_search", "norm_constraint", "none"):
            raise ValueError(f"unknown step_control {step_control!r}")
        if use_momentum and step_control == "line_search":
            raise ValueError("momentum is not supported with step_control='line_search'")
        self.step_control = step_control
        self.use_momentum = bool(use_momentum)
        if norm_constraint_C is not None:  # trust radius for step_control='norm_constraint'
            self.norm_constraint_C = float(norm_constraint_C)
        if momentum_mu is not None:
            self.mu = float(momentum_mu)
        if momentum_mode is not None:
            self.momentum_mode = momentum_mode
        if self.use_momentum:
            if self.momentum_mode == "prime_sr":
                # a converging fixed-point solve drives the adaptive mu toward mu_max -> cap it there
                mu_max = (
                    float(prime_sr_mu_max)
                    if prime_sr_mu_max is not None
                    else (self._prime_sr.mu_max if self._prime_sr is not None else 0.999)
                )
                eps_r = self._prime_sr.eps_r_factor if self._prime_sr is not None else 1.0
                self._prime_sr = _PrimeSR(len(self._particles), eps_r, mu_max)
            elif self.momentum_mode == "fixed":
                self._prime_sr = None
                if self.mu >= 1.0:
                    raise ValueError(f"momentum_mu must be < 1, got {self.mu}")
            else:
                raise ValueError(f"unknown momentum_mode {self.momentum_mode!r}")
        self.reset_momentum()
        if lr is not None:
            for g in self.param_groups:
                g["lr"] = float(lr)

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

    def _zeros_phi(self, i):
        dev = next(iter(self._params[i].values())).device
        return torch.zeros(self._numel[i], dtype=torch.float64, device=dev)

    @torch.no_grad()
    def _direction(self, i, op, r, weights):
        """Update direction (theta-pytree) plus step-control/momentum diagnostics."""
        extra = dict.fromkeys(self._STEP_CONTROL_KEYS + self._MOMENTUM_KEYS)
        if self.direction == "gradient":
            wr = r if weights is None else weights * r
            return op.rmatvec(-wr), extra

        self.solver.factorize(op, r, weights=weights, chunk_size=self.chunk_size)
        eps_bar = self.solver.rhs

        if self.use_momentum:  # SPRING: phi <- mu*phi + pinv(eps_bar - mu*(J @ phi))
            if self._prime_sr is not None:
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

        if self.use_momentum:  # store the applied increment for SPRING reuse
            self._phi[i] = delta_flat

        return self.solver.unflatten(delta_flat), extra

    @torch.no_grad()
    def step(self, closure, apply=True):
        """One optimization step over all particles.

        closure: zero-arg, returns a per-particle list of ``(rho, y, target, weights)``; called once,
        the line search re-evaluates only the loss. apply=False reports diagnostics (loss, solver
        spectrum) without moving theta or momentum state (step_scale is None). Returns per-particle
        lists keyed by "loss", "step_scale", and DIAGNOSTIC_KEYS (None when a feature is off).
        """
        batch = closure()
        info = {k: [] for k in ("loss", "step_scale", *self.DIAGNOSTIC_KEYS)}
        for i, (rho, y, target, weights) in enumerate(batch):
            op = self._build_op(i, rho, y)
            p_hat = (
                op.values()
                if self.direction == "gradient"
                else op.value_and_jac(self.chunk_size)[0]
            )
            r = p_hat - target
            pre = self._half_weighted_sq(r, weights).item()  # pre-update loss
            phi_snap = None if self._phi[i] is None else self._phi[i].clone()
            dtheta, extra = self._direction(i, op, r, weights)
            if not apply:  # diagnostics-only: leave theta & momentum as-is
                self._phi[i] = phi_snap
                step_scale = None
            elif self.step_control == "line_search":
                step_scale = self._line_search(i, op, target, weights, dtheta, pre)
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
    def _line_search(self, i, op, target, weights, dtheta, pre):
        """Halve the step until the weighted loss does not increase; return that scale, or 0.0.
        Writes theta in place (not via _apply, which would double-scale with lr)."""
        snap = {n: self._params[i][n].detach().clone() for n in self._names[i]}
        scale = self.lr
        for _ in range(self.max_backtracks):
            for n in self._names[i]:
                self._params[i][n].copy_(snap[n]).add_(dtheta[n], alpha=scale)
            post = self._half_weighted_sq(op.values() - target, weights).item()
            if math.isfinite(post) and post <= pre:
                return scale
            scale *= 0.5
        for n in self._names[i]:  # no acceptable step: restore theta
            self._params[i][n].copy_(snap[n])
        return 0.0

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
