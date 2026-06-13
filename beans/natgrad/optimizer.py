from __future__ import annotations

import math
from functools import partial

import torch
import torch.func

from .jacobian import PerSampleJacobian
from .solvers import GramEighSolver


class _PrimeSR:
    """Tuning-free adaptive SPRING momentum: an add-on that only *sets* mu, not a new scheme.

    Per step it derives mu_k from the spectrum of the small Ns x Ns kernel T = J J^T; the optimizer
    then runs the same SPRING update with mu = mu_k. Per-particle state (the leading kernel
    eigenvectors U_prev and participation-ratio size m_prev of the previous step) is carried across
    steps and checkpointed.

    Parameters
    ----------
    n_particles : int
        Number of particles to track state for.
    eps_r_factor : float, optional
        Numerical-rank tolerance, eps_r = eps_r_factor * Ns * machine_eps.
    mu_max : float, optional
        Caps mu_k (< 1; mu=1 diverges along ker S).
    """

    def __init__(self, n_particles, eps_r_factor=1.0, mu_max=0.999):
        if mu_max >= 1.0:
            raise ValueError(f"prime_sr_mu_max must be < 1, got {mu_max}")
        self.eps_r_factor = eps_r_factor
        self.mu_max = mu_max
        self._U_prev = [None] * n_particles  # leading kernel eigenvectors (Ns, m_prev)
        self._m_prev = [0] * n_particles  # ceil(alpha) of the previous step

    def mu(self, i, solver):
        """Adaptive mu_k for particle ``i``, with its ``(mu, {alpha, rank, beta})`` diagnostics."""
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
    """Natural-gradient (Gauss-Newton) optimizer differentiating directly through the particles.

    Each particle exposes a pure per-sample ``forward(rho_s, y_s, *consts_s)``
    plus ``natgrad_constants(rho)`` (and an optional ``natgrad_shared(rho)`` divisor); theta is its
    requires_grad ``named_parameters()``. Each step builds a ``PerSampleJacobian``, forms the update
    direction, and applies it to the live parameters.

    Parameters
    ----------
    particles : iterable of nn.Module
        Trainable particles; theta is the requires_grad subset of each one's ``named_parameters()``.
    direction : {"gauss_newton", "gradient"}, optional
        "gauss_newton" takes the curvature-corrected step via the spectral ``solver``; "gradient"
        takes the plain summed-gradient direction through the same operator -- a baseline that still
        gets line search / step control, unlike the Adam-family ``mode=gd``.
    solver : _SpectralSolver, optional
        Carries the regularization; defaults to ``GramEighSolver``. Unused by direction="gradient".
    lr : float, optional
        Step-size multiplier; the Gauss-Newton step is full at lr=1.0.
    chunk_size : int, optional
        Caps the vmap tape when assembling the Jacobian; None = no chunking.
    max_backtracks : int, optional
        Halvings tried by the line search before giving up.
    step_control : {"none", "line_search", "norm_constraint"}, optional
        "line_search" backtracks on the loss (the primary stabilizer for fresh-MC support);
        "norm_constraint" caps the metric norm ||J.dtheta||^2 at ``norm_constraint_C``; "none" takes
        the raw lr*dtheta step.
    norm_constraint_C : float, optional
        Trust-region budget on ||J.dtheta||^2 (step_control="norm_constraint" only).
    use_momentum : bool, optional
        Enable SPRING momentum (history reuse); mu=0 reproduces the memoryless update. Requires
        step_control "norm_constraint" or "none" -- SPRING assumes a fixed step, so it is
        incompatible with line_search backtracking.
    momentum_mode : {"fixed", "prime_sr"}, optional
        "fixed" uses constant ``momentum_mu``; "prime_sr" derives a tuning-free adaptive mu_k from
        the kernel spectrum.
    momentum_mu : float, optional
        SPRING momentum in [0, 1) for fixed mode; must be < 1 (mu=1 diverges on ker S).
    prime_sr_eps_r_factor : float, optional
        PRIME-SR numerical-rank tolerance factor (eps_r = factor*Ns*machine_eps).
    prime_sr_mu_max : float, optional
        PRIME-SR hard cap on mu_k (< 1).
    """

    # diagnostics surfaced per step (see step()); experiments build their metric set from these.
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
        # live theta views; requires_grad filtering IS the freezing mechanism (functional_call
        # treats non-substituted params as constants)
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
            if (
                self.step_control == "line_search"
            ):  # SPRING assumes a fixed step; backtracking breaks it
                raise ValueError("momentum is not supported with step_control='line_search'")
            if self.momentum_mode == "prime_sr":
                self._prime_sr = _PrimeSR(
                    len(self._particles), prime_sr_eps_r_factor, prime_sr_mu_max
                )
            elif self.momentum_mode == "fixed":
                if self.mu >= 1.0:  # mu=1 diverges along the kernel of S
                    raise ValueError(f"momentum_mu must be < 1, got {self.mu}")
            else:
                raise ValueError(f"unknown momentum_mode {self.momentum_mode!r}")
        self._phi = [None] * len(self._particles)  # SPRING state per particle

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

        kwargs = particle.natgrad_forward_kwargs()

        def fn(theta, *args_s):  # pure per-sample scalar (log f); theta enters via functional_call
            return torch.func.functional_call(particle, theta, args_s, kwargs)

        return PerSampleJacobian(
            fn,
            self._params[i],
            args,
            partial(self.flatten, i),
            partial(self.unflatten, i),
            shared=particle.natgrad_shared(rho),
        )

    def _zeros_phi(self, i):
        dev = next(iter(self._params[i].values())).device
        return torch.zeros(self._numel[i], dtype=torch.float64, device=dev)

    @torch.no_grad()
    def _direction(self, i, op, r, weights):
        """Update direction (theta-pytree) plus step-control / momentum diagnostics."""
        extra = dict.fromkeys(self._STEP_CONTROL_KEYS + self._MOMENTUM_KEYS)
        if self.direction == "gradient":
            wr = r if weights is None else weights * r
            return op.rmatvec(-wr), extra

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
        """Take one optimization step over all particles.

        Parameters
        ----------
        closure : callable
            Zero-arg; returns a per-particle list of ``(rho, y, target, weights)``. Called once;
            the line search re-evaluates only the loss.

        Returns
        -------
        dict of list
            Per-particle lists keyed by ``"loss"``, ``"step_scale"``, and ``DIAGNOSTIC_KEYS``
            (solver spectrum, step control, momentum); entries are None when a feature is off.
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
            dtheta, extra = self._direction(i, op, r, weights)
            if self.step_control == "line_search":
                step_scale = self._line_search(i, op, target, weights, dtheta, pre)
            else:  # norm_constraint / none: take the (already-constrained) step scaled by lr
                self._apply(i, dtheta)
                step_scale = self.lr
            info["loss"].append(pre)
            info["step_scale"].append(step_scale)
            diag = {**self.solver.diagnostics(), **extra}  # solver spectrum + step-control/momentum
            for k in self.DIAGNOSTIC_KEYS:
                info[k].append(diag[k])
        return info

    @torch.no_grad()
    def _line_search(self, i, op, target, weights, dtheta, pre):
        """Halve the step until the weighted loss does not increase; return that scale, or 0.0.

        Writes theta in place (not via _apply, which would double-scale with lr); op.values()
        re-evaluates at the live theta.
        """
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
