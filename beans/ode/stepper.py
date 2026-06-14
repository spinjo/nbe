"""Implicit (backward) Euler x-step solved by a Picard loop of natural-gradient iterations.

Couples N species jointly (shared Hubble + each leg's f); a single particle is treated as N=1."""

import math

import torch
import torch.func


class ODEStepper:
    def __init__(
        self,
        particles,
        bath,
        optimizer,
        target_builder,
        *,
        rho0,
        batchsize,
        nsamples,
        max_iters,
        patience,
        tol=0.0,
        weighting=True,
        weight_rel_floor=1e-3,
        chi2_tol=2.0,
        ip=None,
    ):
        # ip maps each stepper particle to its bath particle index; None -> stepper list is the bath list
        if isinstance(particles, (list, tuple, torch.nn.ModuleList)):
            self.particles = list(particles)
        else:
            self.particles = [particles]
        if ip is None:
            self.ips = list(range(len(self.particles)))
        elif isinstance(ip, int):
            self.ips = [ip]
        else:
            self.ips = list(ip)
        assert len(self.ips) == len(self.particles), "one bath index per stepper particle"

        self.bath = bath
        self.optimizer = optimizer
        self.target_builder = target_builder
        self.rho0 = rho0  # (1, num_rho) single control point
        self.batchsize = batchsize  # Ns outer samples
        self.nsamples = nsamples  # inner MC samples for the collision integral
        self.max_iters = max_iters
        self.patience = patience
        self.tol = tol
        self.weighting = weighting
        self.weight_rel_floor = weight_rel_floor  # relative std floor capping the weight spread
        self.chi2_tol = chi2_tol  # reduced-chi2 bound (~1 == residual at the MC noise floor)
        self.eps = self.particles[0].eps
        self.n_params = sum(
            p.numel() for part in self.particles for p in part.parameters() if p.requires_grad
        )

        # un-marched equilibrium partners (e.g. neff electron): enter the collision + shared Hubble, so
        # prepared at the resampled rho_s each step, but carry no trained params (kept out of the batch)
        bath_particles = getattr(bath, "particles", None)
        marched = {id(p) for p in self.particles}
        self._extra_particles = (
            [p for p in bath_particles if id(p) not in marched] if bath_particles else []
        )

    def _rho(self, n):
        return self.rho0.expand(n, -1)

    def _g_minus(self, particle, rho, y, params_minus, consts_minus):
        # frozen previous solution y^2*f; functional_call substitutes params without touching the live ones
        def f(r, yy):
            return torch.func.functional_call(particle, params_minus, (r, yy, *consts_minus))

        return torch.func.vmap(f)(rho, y).detach()

    def _weights(self, std):
        # inverse-std (BLUE-style) residual weights; relative floor caps the weight spread at 1/rel_floor
        # (an absolute floor blows up near equilibrium where std -> 0 pointwise)
        if not self.weighting:
            return None
        floor = self.weight_rel_floor * std.max().clamp(min=self.eps)
        return 1.0 / std.clamp(min=floor)

    @torch.no_grad()
    def _chi2_terms(self, particle, rho_s, y_s, g_target, std):
        # sum of standardized squared residuals; std floored as in _weights. At the fixed point the
        # residual is pure MC noise -> reduced chi2 ~ 1; a too-large step keeps a bias -> chi2 >> 1
        r = particle.fit_quantity(rho_s, y_s) - g_target
        floor = self.weight_rel_floor * std.max().clamp(min=self.eps)
        z = r / std.clamp(min=floor)
        return float((z * z).sum())

    def _reduced_chi2(self, rho_s, ys, g_targets, stds):
        # summed chi2 over species / effective dof; the sum requires every species at its MC noise floor
        chi2 = sum(
            self._chi2_terms(p, rho_s, ys[j], g_targets[j], stds[j])
            for j, p in enumerate(self.particles)
        )
        dof = max(len(self.particles) * self.batchsize - self.n_params, 1)
        return chi2 / dof

    @staticmethod
    def _fold(info, key, reduce):
        # collapse a per-species optimizer-info list to one scalar; None if absent/empty
        vals = [v for v in (info.get(key) or []) if v is not None]
        return reduce(vals) if vals else None

    def _history_entry(self, info, val, used):
        # one per-Picard-iteration record for stepping.pdf
        mns = [v for v in (info.get("metric_norm_sq") or []) if v is not None]
        grad_norm = math.sqrt(float(sum(mns))) if mns and len(mns) == len(self.particles) else None
        return {
            "iter": used,
            "redchi2": val,
            "loss": self._fold(info, "loss", lambda v: float(sum(v))),
            "grad_norm": grad_norm,
            "step_scale": self._fold(info, "step_scale", lambda v: float(sum(v) / len(v))),
            "sigma_min": self._fold(info, "sigma_min", lambda v: float(min(v))),
            "sigma_max": self._fold(info, "sigma_max", lambda v: float(max(v))),
            "rank": self._fold(info, "rank", lambda v: int(min(v))),
        }

    def run_step(self, logx_minus, logx_new):
        """One logx-step. Warm-starts from the live (logx_minus) params; on exit they are the logx_new
        solution. Returns {iters, val, converged, history}; converged when the summed reduced chi^2 on
        fresh batches drops to the MC noise floor (<= chi2_tol) or plateaus (patience)."""
        rho_s = self._rho(self.batchsize)
        dlogx = logx_new - logx_minus

        # freeze the previous solution at logx_minus for every species + capture theta-independent consts
        for p in self.particles:
            p.set_logx(logx_minus)
            p.prepare(rho_s)
        for p in self._extra_particles:
            p.set_logx(logx_minus)
            p.prepare(rho_s)
        params_minus = [
            {n: t.detach().clone() for n, t in p.named_parameters()} for p in self.particles
        ]
        consts_minus = [
            tuple(c.reshape(-1)[0].detach() for c in p.natgrad_constants(rho_s))
            for p in self.particles
        ]

        # Picard iterations at logx_new
        for p in self.particles:
            p.set_logx(logx_new)
        for p in self._extra_particles:
            p.set_logx(logx_new)
        best, bad, used, converged = math.inf, 0, 0, False
        history = []
        for it in range(self.max_iters):
            used = it + 1
            # prepare ALL species at the live iterate before assembling any step term (each collision
            # reads every species' f), else species 0's target would use species 1's stale distribution
            for p in self.particles:
                p.prepare(rho_s)
            for p in self._extra_particles:
                p.prepare(rho_s)
            ys, g_targets, weights_list, stds = [], [], [], []
            for j, p in enumerate(self.particles):
                y_j = p.sample(1)[0].reshape(-1).detach()  # (Ns,) one outer momentum per slot
                step = self.bath.get_collision_step_term(y_j, self.nsamples, ip=self.ips[j])
                g_minus = self._g_minus(p, rho_s, y_j, params_minus[j], consts_minus[j])
                g_target, std = self.target_builder.build(g_minus, step, dlogx)
                ys.append(y_j)
                g_targets.append(g_target)
                stds.append(std)
                weights_list.append(self._weights(std))

            # check before step: if the current iterate already solves the fixed point, commit without
            # moving theta (avoids accumulating rectified MC noise into the params over many small steps)
            val = self._reduced_chi2(rho_s, ys, g_targets, stds)
            commit = val <= self.chi2_tol
            if not commit:
                if val < best - self.tol:
                    best, bad = val, 0
                else:
                    bad += 1
                    if bad >= self.patience:  # plateaued -> commit best
                        commit = True

            # bind batch as a default so ruff (B023) sees the synchronous closure call
            batch = [
                (rho_s, ys[j], g_targets[j].detach(), weights_list[j])
                for j in range(len(self.particles))
            ]
            info = self.optimizer.step(lambda b=batch: b, apply=not commit) or {}
            history.append(self._history_entry(info, val, used))
            if commit:
                best, converged = min(best, val), True
                break

        # converged=False (max_iters hit) signals dlogx too large -- the controller's shrink/retry hook
        return {"iters": used, "val": best, "converged": converged, "history": history}
