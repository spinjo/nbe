"""Implicit x-step solved by a Picard loop of natural-gradient iterations.

The collision is always re-evaluated at the live iterate (the implicit part); the integrator scheme
(implicit Euler / Crank-Nicolson) sets how the live + frozen-old-node terms assemble the target.
Couples N species jointly (shared Hubble + each leg's f); a single particle is treated as N=1.

Inner stop is a 4-flag exit, classified each iteration on a ROBUST reduced chi^2 (median per-sample
z^2 / median(chi^2_1); see _reduced_chi2):
  - noop    : iteration 0 already at the MC noise floor (chi^2 <= chi2_acc) -> leave theta (accept)
  - healthy : reached the MC floor, OR PLATEAUED (no chi^2 improvement for `patience` iters) -> accept
  - stall   : chi^2 grew past div_factor*chi^2_0 -> the implicit Picard is not contractive (dlogx too
              large) -> REJECT
  - cap     : max_iters without converging -> REJECT
Two floors matter. The MC noise floor (chi^2~1) is reachable only when the model CAN fit to MC
precision (massless / deep-relativistic). In freeze-out the gamma mixture is expressivity-limited (it
cannot represent the non-equilibrium y^2*f shape to the collision's MC precision, std ~ 1/sqrt(N)), so
the solve converges to a PLATEAU above the MC floor -- accepting that plateau (rather than the old
"plateau-above-floor = reject") is what makes freeze-out work. The robust median chi^2 (vs mean/dof)
keeps the floor in reach in the relativistic regime by ignoring the expressivity-limited tail, and is
stable enough across the per-iter resampling for the plateau detector. Reject is reserved for genuine
divergence. SNR is an advisory (drift-below-resolution) hint, not an acceptance gate."""

import math

import torch
import torch.func

from experiments.distributed import broadcast_, broadcast_int, broadcast_module_, is_master

from .nodes import NodeCollision


class ODEStepper:
    def __init__(
        self,
        particles,
        bath,
        optimizer,
        scheme,
        *,
        rho0,
        batchsize,
        nsamples,
        max_iters,
        chi2_acc=1.2,
        eta_plateau=0.05,
        patience=3,
        div_factor=5.0,
        snr_min=1.0,
        weighting=True,
        weight_rel_floor=1e-3,
        tol=None,
        atol=1e-6,
        rtol=1e-3,
        kappa0=2.0,
        c_inf=1.0,
        c_mc=1.0,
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
        self.scheme = scheme
        self.rho0 = rho0  # (1, num_rho) single control point
        self.batchsize = batchsize  # Ns outer samples
        self.nsamples = nsamples  # inner MC samples for the collision integral
        self.max_iters = max_iters
        self.chi2_acc = (
            chi2_acc  # MC-noise-floor acceptance bound (~1 == bulk residual at MC noise)
        )
        self.eta_plateau = eta_plateau  # min relative redchi2 improvement that counts as progress
        self.patience = (
            patience  # iters without progress before declaring an expressivity-floor plateau
        )
        self.div_factor = (
            div_factor  # redchi2 growth (vs the start) flagging a non-contractive solve
        )
        self.snr_min = (
            snr_min  # advisory: median per-sample |C/H|/std below which drift is sub-resolution
        )
        self.weighting = weighting
        self.weight_rel_floor = weight_rel_floor  # relative std floor capping the weight spread

        # embedded-error acceptance (CN); tol=None -> accept on the exit flag alone (Euler/fixed/adaptive)
        self.tol = tol
        self.atol = atol
        self.rtol = rtol
        self.c_mc = c_mc  # noise-interlock factor on the L-inf scale
        n_tot = max(len(self.particles) * self.batchsize, 2)
        self.kappa_inf = kappa0 + c_inf * math.sqrt(math.log(n_tot))  # Gumbel max under MC noise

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

    # median of a chi^2_1 variable: normalizes the robust reduced chi^2 to ~1 at the MC noise floor
    _CHI2_1_MEDIAN = 0.454936

    @torch.no_grad()
    def _z2(self, particle, rho_s, y_s, g_target, std):
        # per-sample standardized squared residuals; std floored as in _weights
        r = particle.fit_quantity(rho_s, y_s) - g_target
        floor = self.weight_rel_floor * std.max().clamp(min=self.eps)
        z = r / std.clamp(min=floor)
        return z * z  # (Ns,)

    def _reduced_chi2(self, rho_s, ys, g_targets, stds):
        # ROBUST reduced chi^2 = median per-sample z^2 / median(chi^2_1). The mean/dof form is dominated
        # by the expressivity-limited tail (the few momenta the gamma mixture cannot represent to MC
        # precision -> z^2 ~ 1e4) so it never reaches the floor in freeze-out; the median tracks the
        # well-fit bulk -> ~1 at the MC noise floor, >> 1 only when the bulk itself is under-solved.
        z2 = torch.cat(
            [self._z2(p, rho_s, ys[j], g_targets[j], stds[j]) for j, p in enumerate(self.particles)]
        )
        return float(z2.median()) / self._CHI2_1_MEDIAN

    @torch.no_grad()
    def _snr(self, live_steps):
        # median per-sample z-score of C/H vs 0 (|step_term|/std; the y^2 factor cancels). Under detailed
        # balance the mean is consistent with zero -> median ~ 0.67; under real drift -> >> 1.
        zs = torch.cat([s.step_term.abs() / s.std.clamp(min=self.eps) for s in live_steps])
        return float(zs.median())

    @torch.no_grad()
    def _error_norms(self, errs, g_minuses, stds):
        # Embedded per-sample error e_s vs a noise-interlocked tolerance scale
        # sc_s = atol + rtol*|g| + c_mc*sigma_e (sigma_e == the target std for CN): a noise-dominated
        # estimate (e_s ~ sigma_e, e.g. at detailed balance) lands at err ~ 1/c_mc, not a blow-up.
        # WRMS err2 (PI control signal) + L-inf errinf (acceptance, Gumbel-corrected via kappa_inf).
        if any(e is None for e in errs):
            return None, None
        err = torch.cat(errs)
        g_minus = torch.cat(g_minuses)
        std = torch.cat(stds)  # CN: target std == error-estimate std (same propagation)
        sc = self.atol + self.rtol * g_minus.abs() + self.c_mc * std
        err2 = float(((err / sc) ** 2).mean().sqrt())
        errinf = float((err.abs() / sc).max())
        return err2, errinf

    @staticmethod
    def _fold(info, key, reduce):
        # collapse a per-species optimizer-info list to one scalar; None if absent/empty
        vals = [v for v in (info.get(key) or []) if v is not None]
        return reduce(vals) if vals else None

    def _history_entry(self, info, val, used, snr):
        # one per-Picard-iteration record for stepping.pdf
        mns = [v for v in (info.get("metric_norm_sq") or []) if v is not None]
        grad_norm = math.sqrt(float(sum(mns))) if mns and len(mns) == len(self.particles) else None
        return {
            "iter": used,
            "redchi2": val,
            "snr": snr,
            "loss": self._fold(info, "loss", lambda v: float(sum(v))),
            "grad_norm": grad_norm,
            "step_scale": self._fold(info, "step_scale", lambda v: float(sum(v) / len(v))),
            "sigma_min": self._fold(info, "sigma_min", lambda v: float(min(v))),
            "sigma_max": self._fold(info, "sigma_max", lambda v: float(max(v))),
            "rank": self._fold(info, "rank", lambda v: int(min(v))),
        }

    # exit-flag <-> int codes for the defensive cross-rank broadcast (no-op single-process)
    _FLAG_CODES = {None: 0, "noop": 1, "healthy": 2, "stall": 3, "cap": 4}
    _FLAG_BY_CODE = {v: k for k, v in _FLAG_CODES.items()}

    def _sync_flag(self, flag):
        # all ranks adopt the master's exit decision so the Picard loop breaks in lockstep (the inputs
        # are already identical via all-reduce, but this guards against any rank-dependent drift)
        return self._FLAG_BY_CODE[broadcast_int(self._FLAG_CODES[flag])]

    @torch.no_grad()
    def prime_node(self, logx0):
        """Seed the FSAL old-node collision field at the boundary theta_0 (one-time pump prime).
        Returns a per-species list of NodeCollision (None if the scheme needs no old node)."""
        if not self.scheme.needs_old_node:
            return None
        broadcast_module_(self.particles)  # multi-GPU: every rank primes from the master's params
        rho_s = self._rho(self.batchsize)
        for p in (*self.particles, *self._extra_particles):
            p.set_logx(logx0)
            p.prepare(rho_s)
        nodes = []
        for j, p in enumerate(self.particles):
            y = broadcast_(
                p.sample(1)[0].reshape(-1).detach()
            )  # shared outer momentum across ranks
            step = self.bath.get_collision_step_term(y, self.nsamples, ip=self.ips[j])
            nodes.append(NodeCollision(y, step.step_term, step.std))
        return nodes

    def run_step(self, logx_minus, logx_new, old_node=None):
        """One logx-step. Warm-starts from the live (logx_minus) params; on exit they are the logx_new
        solution. `old_node` is the FSAL field s_n for schemes that need it (None otherwise). Returns
        {flag, converged, iters, val, snr, err2, errinf, node, history}; converged when the inner
        Picard loop accepts (flag healthy/noop) and -- when an embedded estimate is available and tol
        is set -- the local error is within tolerance."""
        rho_s = self._rho(self.batchsize)
        dlogx = logx_new - logx_minus

        broadcast_module_(
            self.particles
        )  # multi-GPU: sync warm-start/restored params before freezing

        # freeze the previous solution at logx_minus for every species + capture theta-independent consts
        for p in (*self.particles, *self._extra_particles):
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
        for p in (*self.particles, *self._extra_particles):
            p.set_logx(logx_new)
        flag, used, val, snr = None, 0, math.inf, 0.0
        best, bad, val0 = math.inf, 0, None  # plateau tracker (best-so-far redchi2 + stall counter)
        history = []
        ys = g_minuses = stds = errs = live_steps = []
        for it in range(self.max_iters):
            used = it + 1
            # prepare ALL species at the live iterate before assembling any step term (each collision
            # reads every species' f), else species 0's target would use species 1's stale distribution
            for p in (*self.particles, *self._extra_particles):
                p.prepare(rho_s)
            ys, g_targets, weights_list, stds, errs, g_minuses, live_steps = (
                [],
                [],
                [],
                [],
                [],
                [],
                [],
            )
            for j, p in enumerate(self.particles):
                y_j = p.sample(1)[0].reshape(-1).detach()  # (Ns,) one outer momentum per slot
                broadcast_(y_j)  # multi-GPU: all ranks integrate the SAME outer points
                live = self.bath.get_collision_step_term(y_j, self.nsamples, ip=self.ips[j])
                g_minus = self._g_minus(p, rho_s, y_j, params_minus[j], consts_minus[j])
                old = old_node[j].query(y_j) if (self.scheme.needs_old_node and old_node) else None
                g_target, std, err = self.scheme.build(g_minus, live, old, dlogx=dlogx)
                ys.append(y_j)
                g_targets.append(g_target)
                weights_list.append(self._weights(std))
                stds.append(std)
                errs.append(err)
                g_minuses.append(g_minus)
                live_steps.append(live)

            val = self._reduced_chi2(rho_s, ys, g_targets, stds)
            snr = self._snr(live_steps)
            if val0 is None:
                val0 = val
            if val < best * (1.0 - self.eta_plateau):  # meaningful relative improvement
                best, bad = val, 0
            else:
                bad += 1

            # Classify on the robust reduced chi^2. The floor (chi2_acc) is only reachable when the model
            # CAN fit to MC precision (massless / deep relativistic). In freeze-out the gamma mixture is
            # expressivity-limited, so the solve converges to a plateau ABOVE the floor -- that is success
            # (healthy), not a reject. Reject only on divergence (the implicit Picard is not contractive
            # -> redchi2 grows past div_factor*val0) or the iteration cap.
            if val <= self.chi2_acc:  # at the MC noise floor
                flag = "noop" if it == 0 else "healthy"
            elif it >= 1 and val > self.div_factor * val0:  # non-contractive -> dlogx too large
                flag = "stall"
            elif bad >= self.patience:  # converged to the optimizer's (expressivity) floor
                flag = "healthy"
            else:
                flag = None  # still descending: take a step

            flag = self._sync_flag(flag)  # multi-GPU: every rank agrees on the exit decision

            # The natural-gradient solve (Jacobian + eigh/SVD) runs on the master rank only; the
            # workers then receive the updated theta. apply=True only when stepping.
            batch = [
                (rho_s, ys[j], g_targets[j].detach(), weights_list[j])
                for j in range(len(self.particles))
            ]
            info = (
                (self.optimizer.step(lambda b=batch: b, apply=flag is None) or {})
                if is_master()
                else {}
            )
            broadcast_module_(self.particles)  # propagate the master update to the workers
            history.append(self._history_entry(info, val, used, snr))
            if flag is not None:  # accepted (noop/healthy) or rejected (stall): theta left in place
                break
        else:
            flag = "cap"  # max_iters without converging -> reject

        # FSAL: the live collision at the (unmoved) final iterate is the next step's old node s_n.
        node = (
            [
                NodeCollision(ys[j], live_steps[j].step_term, live_steps[j].std)
                for j in range(len(ys))
            ]
            if self.scheme.needs_old_node and ys
            else None
        )
        err2, errinf = (None, None)
        accepted = flag in ("healthy", "noop")
        if accepted:
            err2, errinf = self._error_norms(errs, g_minuses, stds)
            if self.tol is not None and err2 is not None:  # error-gated acceptance (PI/CN)
                accepted = err2 <= self.tol and errinf <= self.kappa_inf * self.tol
        return {
            "flag": flag,
            "converged": accepted,
            "iters": used,
            "val": val,
            "snr": snr,
            "err2": err2,
            "errinf": errinf,
            "node": node,
            "history": history,
        }
