"""Implicit x-step solved by a Picard loop of natural-gradient iterations.

The collision is always re-evaluated at the live iterate (the implicit part); the integrator scheme
(implicit Euler / Crank-Nicolson) sets how the live + frozen-old-node terms assemble the target.
Couples N species jointly (shared Hubble + each leg's f); a single particle is treated as N=1.

Explicit schemes (explicit_euler / ab2) take a separate path (_run_step_explicit): the stage
s(g_n, x_n) is evaluated ONCE at the previous solution (the warm-start params at entry are exactly
g_n), the scheme builds a frozen target, and a SINGLE natural-gradient fit moves the network to it --
one collision integral + one GN step per x-step, no Picard loop.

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

from .nodes import FrozenSolution, NodeCollision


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
        accumulate=1,
        stall_reject=False,
        n_tol=None,
        chi2_acc=1.2,
        eta_plateau=0.05,
        patience=3,
        div_factor=5.0,
        snr_min=1.0,
        weight_rel_floor=1e-3,
        tol=None,
        atol=1e-6,
        rtol=1e-3,
        c_mc=1.0,
        cfl_guard=None,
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
        self.accumulate = accumulate  # inner-MC chunks averaged per collision eval (noise / sqrt)
        # treat a residual plateau ABOVE chi2_acc as an undertrained stall (reject -> shrink dlogx),
        # not an expressivity floor to accept. See the exit classifier in run_step.
        self.stall_reject = stall_reject
        # n_tol: robust convergence criterion on the PHYSICAL abundance n. redchi2/solve-loss are
        # per-sample SHAPE residuals that stay noisy (median z^2 spikes when a few samples' std -> 0
        # near equilibrium), so they reject perfectly-good steps; but n is an INTEGRAL that averages
        # that per-sample noise out and is well-determined. Accept a step once n stops moving between
        # Picard iters (|dn|/n < n_tol) for `patience` iters -> converged to the fixed point in the
        # quantity we actually care about. None -> criterion off (legacy shape-based exit).
        self.n_tol = n_tol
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
        self.weight_rel_floor = weight_rel_floor  # relative floor on q*g capping the weight spread

        # embedded-error acceptance (CN); tol=None -> accept on the exit flag alone (Euler/fixed/adaptive)
        self.tol = tol
        self.atol = atol
        self.rtol = rtol
        self.c_mc = c_mc  # noise-interlock factor on the L-inf scale
        # CFL guard: reject a step whose Fisher-Rao length (relative move of the fitted g=y^2 f in the
        # solver's own metric) exceeds this (None -> off). Generic "big jump" bound; see _cfl_step.
        self.cfl_guard = cfl_guard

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

    @torch.no_grad()
    def _sampling_density(self, particle, y):
        # q: sampling density per outer point (the density the y were DRAWN from). get_log_prob returns
        # (Ns,) for a boson but the (Ns, Ns) control-point x momentum grid for a fermion -> take its
        # diagonal (each y_i at its own point).
        lp = particle.get_log_prob(y)
        return (lp.diagonal() if lp.ndim == 2 else lp).reshape(-1).exp().detach()

    @torch.no_grad()
    def _weights(self, particle, rho_s, y, q=None):
        # Fisher-Rao GN fit weights w = 1/(q*g): the q-sampled MC estimate of <u,v> = int u v / g dy.
        # The eta-channel stationarity sum_i w_i g_i r_i = 0 (dg/dcorr = g) then reads sum_i r_i/q_i = 0,
        # so the converged fit absorbs exactly the importance-estimated number of the target and the
        # projection cannot leak n. Relative floor caps the weight spread at 1/rel_floor^2.
        # q: the sampling density y was drawn from. None -> read it here at the live prepared state
        # (implicit path, sampling and weighting share one state). The explicit path draws y at
        # logx_minus but weights at logx_new, so it precomputes q at logx_minus and passes it in while g
        # stays the live Fisher factor -- using the live q would bias the metric estimate.
        if q is None:
            q = self._sampling_density(particle, y)
        g = particle.fit_quantity(rho_s, y).reshape(-1).detach()
        m = q * g
        return 1.0 / m.clamp(min=self.weight_rel_floor**2 * m.max().clamp(min=self.eps))

    # median of a chi^2_1 variable: normalizes the robust reduced chi^2 to ~1 at the MC noise floor
    _CHI2_1_MEDIAN = 0.454936

    @torch.no_grad()
    def _z2(self, particle, rho_s, y_s, g_target, std, p_hat=None):
        # per-sample standardized squared residuals; std floored as in _weights
        r = (particle.fit_quantity(rho_s, y_s) if p_hat is None else p_hat) - g_target
        floor = self.weight_rel_floor * std.max().clamp(min=self.eps)
        z = r / std.clamp(min=floor)
        return z * z  # (Ns,)

    def _reduced_chi2(self, rho_s, ys, g_targets, stds, p_hats=None):
        # ROBUST reduced chi^2 = median per-sample z^2 / median(chi^2_1). The mean/dof form is dominated
        # by the expressivity-limited tail (the few momenta the gamma mixture cannot represent to MC
        # precision -> z^2 ~ 1e4) so it never reaches the floor in freeze-out; the median tracks the
        # well-fit bulk -> ~1 at the MC noise floor, >> 1 only when the bulk itself is under-solved.
        z2 = torch.cat(
            [
                self._z2(
                    p, rho_s, ys[j], g_targets[j], stds[j], None if p_hats is None else p_hats[j]
                )
                for j, p in enumerate(self.particles)
            ]
        )
        return float(z2.median()) / self._CHI2_1_MEDIAN

    @torch.no_grad()
    def _solve_loss(self, rho_s, ys, g_targets, weights, p_hats=None):
        # Smooth convergence metric: the optimizer's own objective, the fisher-weighted mean squared
        # residual Sum w_i r_i^2 (the optimizer whitens residuals by sqrt(w), so it minimizes exactly
        # this). Unlike the reported redchi2 (median z^2, pinned at the noisy expressivity-limited tail
        # floor) it descends smoothly and flattens at the fixed point -> reliable plateau/divergence.
        total, count = 0.0, 0
        for j, p in enumerate(self.particles):
            p_hat = p.fit_quantity(rho_s, ys[j]) if p_hats is None else p_hats[j]
            r = p_hat - g_targets[j]
            total += float((r * r * weights[j]).sum())
            count += r.numel()
        return total / max(count, 1)

    @torch.no_grad()
    def _solve_loss_norm(self, rho_s, ys, g_targets, g_minuses, stds, p_hats=None):
        # Reported stepping metric: the fit residual in err2's noise scale, mean((r/sc)^2) with
        # r = fit - target, sc = atol + rtol*|g| + c_mc*sigma. Dimensionless and comparable across x
        # (the raw Fisher `mse` scale drifts with the weight): <1 the fit beats the local noise/tol
        # scale, >1 the pointwise fit is expressivity-limited (the Boltzmann tail, where the INTEGRAL
        # n still conserves). 1 == residual at the noise scale.
        total, count = 0.0, 0
        for j in range(len(self.particles)):
            p_hat = self.particles[j].fit_quantity(rho_s, ys[j]) if p_hats is None else p_hats[j]
            r = p_hat.reshape(-1) - g_targets[j].reshape(-1)
            sc = (
                self.atol
                + self.rtol * g_minuses[j].reshape(-1).abs()
                + self.c_mc * stds[j].reshape(-1)
            )
            total += float(((r / sc) ** 2).sum())
            count += r.numel()
        return total / max(count, 1)

    @torch.no_grad()
    def _eta_block_step(self, rho_s, ys, g_targets, weights):
        """1-D block-Gauss-Seidel step on the eta/scale channel, applied after each shape GN step.

        The number direction dg/dcorr is a weak, near-degenerate singular direction of the shape
        Jacobian (for a boson dg/dcorr = g and sum_k dg/dlog w_k = g exactly, so corr's column nearly
        lies in the shape span). Its conditional (Schur-complement) curvature ||g_perp||^2_W collapses,
        so the joint GN cannot move it and the projection leaks n. This step resolves corr from its
        MARGINAL curvature <d,d>_W (which never rank-collapses) instead.

        Boson: g = eta_equi*exp(corr)*shape scales exactly as g -> g*exp(delta), so the weighted loss
        along corr is convex in a=exp(delta) and minimized in closed form at a* = <g,t>_W/<g,g>_W
        (delta* = log a*), zeroing the eta-row gradient in one step. Under fisher weights a* =
        n_hat[t]/n_hat[g] -> the model's MC-number is matched to the target's, so n cannot leak.

        Fermion: f = f_bare/(1+f_bare), so dg/dcorr = g*(1-f) has no closed form -> one Gauss-Newton
        step delta* = <d, t-g>_W/<d,d>_W with tangent d = g*(1-f); the Picard loop refines it."""
        for j, p in enumerate(self.particles):
            net = getattr(p, "net", None)
            if not getattr(net, "learn_eta", False):
                continue  # no eta-correction channel (MLP nets / bare-mock particles)
            g = p.fit_quantity(rho_s, ys[j]).reshape(-1).detach()
            t = g_targets[j].reshape(-1)
            w = weights[j].reshape(-1)
            if getattr(p, "is_boson", False):
                num = float((w * g * t).sum())
                den = float((w * g * g).sum())
                if den > self.eps and num > self.eps:  # a* > 0 required for the log
                    p.apply_eta_log_shift(math.log(num / den))
            else:
                f = (g / ys[j].reshape(-1) ** 2).clamp(0.0, 1.0)  # occupation
                d = g * (1.0 - f)  # tangent dg/dcorr
                den = float((w * d * d).sum())
                if den > self.eps:
                    p.apply_eta_log_shift(float((w * d * (t - g)).sum()) / den)

    @torch.no_grad()
    def _snr(self, live_steps):
        # median per-sample z-score of C/H vs 0 (|step_term|/std; the y^2 factor cancels). Under detailed
        # balance the mean is consistent with zero -> median ~ 0.67; under real drift -> >> 1.
        zs = torch.cat([s.step_term.abs() / s.std.clamp(min=self.eps) for s in live_steps])
        return float(zs.median())

    @torch.no_grad()
    def _integrated_drift_z(self, live_steps):
        # Significance of the batch-INTEGRATED collision drift: |mean(step_term)| / SE(mean), the SE
        # formed from the independent per-sample inner-MC errors (Var(mean)=Sum sigma_i^2 / N^2). This
        # complements the per-sample median SNR: as the mass grows the equilibrium shifts slowly, so the
        # net drift can be sub-resolution PER SAMPLE (median |C/H|/std < snr_min) yet significant once
        # integrated over the N outer samples (it grows ~sqrt(N) vs the per-sample z). If the noop skips
        # such a step, the frozen shape drifts off the moving equilibrium and the abundance error
        # ACCUMULATES step over step -- the systematic freeze-out dip. Gating the noop on this too makes
        # the stepper track the slowly-shifting equilibrium instead of coasting through it. At true
        # detailed balance the mean is ~0 so this stays O(1), leaving the genuine no-op region a no-op.
        terms = torch.cat([s.step_term for s in live_steps])
        var = torch.cat([s.std for s in live_steps]) ** 2
        se = var.sum().clamp(min=self.eps).sqrt() / max(terms.numel(), 1)
        return float(terms.mean().abs() / se.clamp(min=self.eps))

    @torch.no_grad()
    def _error_norm(self, errs, g_minuses, stds):
        # Embedded per-sample error e_s vs a noise-interlocked tolerance scale
        # sc_s = atol + rtol*|g| + c_mc*sigma_e (sigma_e == the target std for CN): a noise-dominated
        # estimate (e_s ~ sigma_e, e.g. at detailed balance) lands at err ~ 1/c_mc, not a blow-up.
        # Returns the WRMS err2 (the PI control signal + accuracy gate); None for 1st-order schemes.
        if any(e is None for e in errs):
            return None
        err = torch.cat(errs)
        g_minus = torch.cat(g_minuses)
        std = torch.cat(stds)  # CN: target std == error-estimate std (same propagation)
        sc = self.atol + self.rtol * g_minus.abs() + self.c_mc * std
        return float(((err / sc) ** 2).mean().sqrt())

    @torch.no_grad()
    def _cfl_step(self, rho_s, ys, g_minuses, weights, p_hats=None):
        # Relative Fisher-Rao length of the step: sqrt(<dg,dg>_W / <g,g>_W) with dg = g_new - g_minus and
        # the solver's own metric <u,v>_W = sum w u v (w = 1/(q g)). <g,g>_W importance-estimates int g dy
        # ~ n, so this reduces to |dn/n| for a pure scale (corr) move but also sees shape motion -- a
        # generic, n-free "distance the fit moved". Max over species.
        worst = 0.0
        for j, p in enumerate(self.particles):
            g_new = (p.fit_quantity(rho_s, ys[j]) if p_hats is None else p_hats[j]).reshape(-1)
            dg = g_new - g_minuses[j].reshape(-1)
            w = weights[j].reshape(-1)
            den = float((w * g_new * g_new).sum())
            if den > self.eps:
                worst = max(worst, math.sqrt(float((w * dg * dg).sum()) / den))
        return worst

    @staticmethod
    def _fold(info, key, reduce):
        # collapse a per-species optimizer-info list to one scalar; None if absent/empty
        vals = [v for v in (info.get(key) or []) if v is not None]
        return reduce(vals) if vals else None

    def _history_entry(self, info, val, used, snr, dn_iter, mse):
        # one per-Picard-iteration record for stepping.pdf
        mns = [v for v in (info.get("metric_norm_sq") or []) if v is not None]
        grad_norm = math.sqrt(float(sum(mns))) if mns and len(mns) == len(self.particles) else None
        return {
            "iter": used,
            "redchi2": val,
            "snr": snr,
            "dn_iter": dn_iter,
            "mse": mse,  # normalized solve loss (stepping.pdf per-iter curve)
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
        # explicit AB2 seeds its own old node from step 1's stage (self-starting as explicit Euler), so
        # it needs no boundary prime even though it uses the FSAL carry.
        if not self.scheme.needs_old_node or self.scheme.is_explicit:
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
            step = self.bath.get_collision_step_term(
                y, self.nsamples, ip=self.ips[j], accumulate=self.accumulate
            )
            nodes.append(NodeCollision(y, step.step_term, step.std))
        return nodes

    def run_step(self, logx_minus, logx_new, old_node=None, old_solution=None, dlogx_prev=None):
        """One logx-step. Warm-starts from the live (logx_minus) params; on exit they are the logx_new
        solution. `old_node` is the FSAL field s_n for schemes that need it (None otherwise);
        `old_solution` is the FrozenSolution g_{n-1} + `dlogx_prev` the previous step size, for
        multistep schemes (BDF2). Returns {flag, converged, iters, val, mse, sval, snr, err2, cfl,
        node, solution_carry, history}; converged when the inner Picard loop accepts (flag
        healthy/noop) and -- when an embedded estimate is available and tol is set -- the local error
        is within tolerance."""
        if self.scheme.is_explicit:
            return self._run_step_explicit(
                logx_minus, logx_new, old_node=old_node, dlogx_prev=dlogx_prev
            )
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
        flag, used, val, snr, sval, mse = None, 0, math.inf, 0.0, math.inf, math.inf
        best, bad, sval0 = (
            math.inf,
            0,
            None,
        )  # plateau tracker (best-so-far solve loss + stall counter)
        n_prev, n_conv, dn_iter = None, 0, None  # n-movement tracker (convergence + stepping.pdf)
        history = []
        # pre-loop defaults for the post-loop FSAL/err2 reads (rebound each iteration below)
        ys, g_minuses, stds, errs, live_steps = [], [], [], [], []
        for it in range(self.max_iters):
            used = it + 1
            # prepare ALL species at the live iterate before assembling any step term (each collision
            # reads every species' f), else species 0's target would use species 1's stale distribution
            for p in (*self.particles, *self._extra_particles):
                p.prepare(rho_s)
            # n-movement: max relative change of the abundance across marched species since the previous
            # Picard iterate (a low-noise integral). Drives the n_tol convergence exit AND the
            # stepping.pdf per-iter curve; the abundance moment is cheap next to the collision MC.
            n_now = [float(p.get_number_density().mean()) for p in self.particles]
            dn_iter = (
                max(abs(a - b) / max(abs(a), self.eps) for a, b in zip(n_now, n_prev, strict=True))
                if n_prev is not None
                else None
            )
            if self.n_tol is not None and dn_iter is not None:
                n_conv = n_conv + 1 if dn_iter < self.n_tol else 0
            n_prev = n_now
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
                live = self.bath.get_collision_step_term(
                    y_j, self.nsamples, ip=self.ips[j], accumulate=self.accumulate
                )
                g_minus = self._g_minus(p, rho_s, y_j, params_minus[j], consts_minus[j])
                old = old_node[j].query(y_j) if (self.scheme.needs_old_node and old_node) else None
                # BDF2: g_{n-1} at the resampled y from the carried previous solution (params + consts)
                g_minus2 = (
                    self._g_minus(p, rho_s, y_j, old_solution[j].params, old_solution[j].consts)
                    if (self.scheme.needs_prev_solution and old_solution is not None)
                    else None
                )
                g_target, std, err = self.scheme.build(
                    g_minus, live, old, dlogx=dlogx, g_minus2=g_minus2, dlogx_prev=dlogx_prev
                )
                ys.append(y_j)
                g_targets.append(g_target)
                weights_list.append(self._weights(p, rho_s, y_j))
                stds.append(std)
                errs.append(err)
                g_minuses.append(g_minus)
                live_steps.append(live)

            val = self._reduced_chi2(rho_s, ys, g_targets, stds)  # reported; chi2_acc noop floor
            sval = self._solve_loss(rho_s, ys, g_targets, weights_list)  # smooth convergence metric
            mse = self._solve_loss_norm(
                rho_s, ys, g_targets, g_minuses, stds
            )  # reported (normalized)
            snr = self._snr(live_steps)  # per-sample median z (reported)
            # noop discriminant = the LARGER of the per-sample and batch-integrated drift significance,
            # so a small systematic net drift (sub-resolution per sample but real once integrated) is NOT
            # skipped -- that skip is what let the abundance drift below equilibrium and accumulate.
            drift_z = max(snr, self._integrated_drift_z(live_steps))
            if sval0 is None:
                sval0 = sval
            if sval < best * (1.0 - self.eta_plateau):  # meaningful relative improvement
                best, bad = sval, 0
            else:
                bad += 1

            # Classify the exit. Plateau and divergence are judged on the SMOOTH solve loss `sval` (the
            # optimizer's own 1/std-weighted objective), which descends cleanly and flattens at the fixed
            # point; the reported redchi2 (`val`) is the noisy median-z^2 that sits at the expressivity
            # floor throughout freeze-out, so it is kept only for the deep-relativistic noop floor below.
            # In freeze-out the gamma mixture is expressivity-limited, so the solve flattens ABOVE the MC
            # floor -- that plateau is success (healthy), not a reject. Reject only on divergence (the
            # implicit Picard is not contractive -> sval grows past div_factor*sval0) or the iteration cap.
            #
            # SNR fast path (the "nothing happens" region): when the per-sample collision drift is below
            # MC resolution (median |C/H|/std < snr_min), there is nothing to fit -- the warm-started
            # equilibrium net is already correct. Accept immediately. This is the robust signal in the
            # near-equilibrium regime where redchi2 is meaningless: the MC std -> 0 pointwise as the
            # collision -> detailed balance, so redchi2's denominator collapses and it blows up (and
            # never reaches chi2_acc) even though the step is a true no-op.
            if drift_z < self.snr_min:  # neither per-sample nor integrated drift resolvable -> noop
                flag = "noop" if it == 0 else "healthy"
            elif self.n_tol is not None and n_conv >= self.patience:
                # the abundance stopped moving between iterates -> converged in the physical observable
                # (robust to the per-sample redchi2/solve-loss noise that spuriously rejects good steps)
                flag = "healthy"
            elif val <= self.chi2_acc:  # residual reached the MC noise floor -> converged
                flag = "noop" if it == 0 else "healthy"
            elif it >= 1 and sval > self.div_factor * sval0:  # non-contractive -> dlogx too large
                flag = "stall"
            elif bad >= self.patience:
                # residual plateaued. Two readings: a genuine expressivity floor (accept -- nothing
                # better is reachable) OR an undertrained STALL of the stiff implicit solve (reject, so
                # the controller shrinks dlogx -> less stiff -> retries and actually reaches the fixed
                # point). The gamma mixture provably fits equilibrium to ~1e-8, so in this experiment a
                # plateau ABOVE the noise floor (val > chi2_acc) is a stall, not expressivity. With
                # stall_reject the shrink-and-retry loop converges the step (and, at dlogx_min, commits);
                # legacy behaviour accepts the plateau (needed where the model truly cannot reach the floor).
                flag = "stall" if self.stall_reject else "healthy"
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
            # eta-channel block solve: 1-D scale step after the shape GN (stepping iters only), master-
            # only; the broadcast below propagates both the GN update and the corr shift to the workers
            if flag is None and is_master():
                self._eta_block_step(rho_s, ys, g_targets, weights_list)
            broadcast_module_(
                self.particles
            )  # propagate the master update + eta block-solve to workers
            history.append(self._history_entry(info, val, used, snr, dn_iter, mse))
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
        # multistep carry: this step's frozen g_n (params + consts at logx_minus) is next step's g_{n-1}
        solution_carry = (
            [FrozenSolution(params_minus[j], consts_minus[j]) for j in range(len(self.particles))]
            if self.scheme.needs_prev_solution
            else None
        )
        err2 = None
        accepted = flag in ("healthy", "noop")
        cfl = None
        if accepted:
            err2 = self._error_norm(errs, g_minuses, stds)
            # Fisher-Rao step length: a low-noise scalar bounding the step three ways at once -- rejects
            # runaways (large jumps), caps accumulation creep in the stiff tail (keeps the relic plateau
            # flat), and still allows large steps where the solution is genuinely frozen (cfl ~ 0). A
            # generic n-free "big jump" bound. Cheap (no collision MC), so computed as a diagnostic even
            # when the guard is off.
            cfl = self._cfl_step(rho_s, ys, g_minuses, weights_list)
            # A noop (drift below MC resolution) is trivially accurate -- never reject it on a noisy err2.
            if (
                flag != "noop" and self.tol is not None and err2 is not None
            ):  # accuracy floor (CN err)
                accepted = err2 <= self.tol
            # The guard applies even to a noop: in the deep stiff tail the per-sample SNR can dip below
            # snr_min on MC noise while the solution is genuinely still moving, so a "noop" with
            # cfl > cfl_guard is a misfire -> reject it (the march retries at a smaller dlogx).
            if self.cfl_guard is not None:
                accepted = accepted and cfl <= self.cfl_guard
        return {
            "flag": flag,
            "converged": accepted,
            "iters": used,
            "val": val,
            "mse": mse,  # normalized solve loss at exit (the reported stepping metric)
            "sval": sval,  # raw Fisher solve loss (internal plateau/divergence classifier)
            "snr": snr,
            "err2": err2,
            "cfl": cfl,
            "node": node,
            "solution_carry": solution_carry,
            "history": history,
        }

    def _run_step_explicit(self, logx_minus, logx_new, old_node=None, dlogx_prev=None):
        """Explicit one-collision/one-GN-step x-step (explicit_euler / ab2).

        The warm-start params at entry ARE the previous solution g_n, so the stage s(g_n, x_n) is
        computed once at logx_minus -- no functional_call, no Picard loop. The scheme builds a frozen
        target; a single natural-gradient fit (+ the closed-form eta block step) moves the network to it
        at logx_new. AB2 carries the fresh stage s_n forward as the next step's old node (FSAL). Returns
        the SAME result-dict shape run_step does (iters=1, one history entry) so run_march is unchanged."""
        rho_s = self._rho(self.batchsize)
        dlogx = logx_new - logx_minus

        broadcast_module_(
            self.particles
        )  # multi-GPU: sync warm-start (== g_n) params before staging

        # Stage at g_n, x_n: prepare every species (incl. equilibrium partners) at logx_minus, then per
        # marched species sample y, capture the sampling density q HERE (the y are drawn at THIS state),
        # read g_minus = g_n(y) directly (params are g_n), and evaluate the single collision.
        for p in (*self.particles, *self._extra_particles):
            p.set_logx(logx_minus)
            p.prepare(rho_s)
        ys, qs, g_minuses, stages = [], [], [], []
        for j, p in enumerate(self.particles):
            y_j = p.sample(1)[0].reshape(-1).detach()  # (Ns,) one outer momentum per slot
            broadcast_(y_j)  # multi-GPU: all ranks integrate the SAME outer points
            qs.append(self._sampling_density(p, y_j))  # density y was drawn from (at logx_minus)
            g_minuses.append(p.fit_quantity(rho_s, y_j).reshape(-1).detach())  # g_n at logx_minus
            stages.append(
                self.bath.get_collision_step_term(
                    y_j, self.nsamples, ip=self.ips[j], accumulate=self.accumulate
                )
            )
            ys.append(y_j)

        # Build the frozen explicit target from the stage (+ the carried old stage s_{n-1} for AB2).
        g_targets, stds, errs = [], [], []
        for j in range(len(self.particles)):
            old = old_node[j].query(ys[j]) if (self.scheme.needs_old_node and old_node) else None
            g_target, std, err = self.scheme.build(
                g_minuses[j], stages[j], old, dlogx=dlogx, dlogx_prev=dlogx_prev
            )
            g_targets.append(g_target)
            stds.append(std)
            errs.append(err)

        # Fit at logx_new: weights use the live Fisher factor g here but the sampling density q from
        # logx_minus (see _weights); the warm-start params are still g_n (unmoved).
        for p in (*self.particles, *self._extra_particles):
            p.set_logx(logx_new)
            p.prepare(rho_s)
        weights_list = [
            self._weights(self.particles[j], rho_s, ys[j], q=qs[j])
            for j in range(len(self.particles))
        ]

        # noop gate: the LARGER of the per-sample and batch-integrated drift significance of the stage
        # (mirrors the implicit fast path). Below resolution -> the warm-started net is already correct.
        snr = self._snr(stages)
        drift_z = max(snr, self._integrated_drift_z(stages))
        flag = self._sync_flag("noop" if drift_z < self.snr_min else "healthy")

        # exactly ONE GN shape step + the eta block solve, master-only (skipped entirely on a noop)
        info = {}
        if flag != "noop":
            batch = [
                (rho_s, ys[j], g_targets[j].detach(), weights_list[j])
                for j in range(len(self.particles))
            ]
            info = (self.optimizer.step(lambda b=batch: b, apply=True) or {}) if is_master() else {}
            if is_master():
                self._eta_block_step(rho_s, ys, g_targets, weights_list)
            broadcast_module_(self.particles)  # propagate the master update + eta shift to workers

        # Post-update metrics (cheap, no collision): the fit residual after the single step -- this is
        # the logged evidence a step is fit-limited (would reveal a fit-limited AB2 in the study). One
        # forward at the updated params, shared across all four metrics (each is else a separate forward).
        p_hats = [
            self.particles[j].fit_quantity(rho_s, ys[j]).reshape(-1).detach()
            for j in range(len(self.particles))
        ]
        val = self._reduced_chi2(rho_s, ys, g_targets, stds, p_hats)  # reported redchi2
        sval = self._solve_loss(rho_s, ys, g_targets, weights_list, p_hats)  # raw Fisher solve loss
        mse = self._solve_loss_norm(rho_s, ys, g_targets, g_minuses, stds, p_hats)  # normalized
        err2 = self._error_norm(errs, g_minuses, stds)  # AB2 embedded estimate (None for Euler)
        cfl = self._cfl_step(rho_s, ys, g_minuses, weights_list, p_hats)  # Fisher-Rao step length

        # Acceptance mirrors the implicit post-loop: accept the flag, then (pi only) the err2 gate -- never
        # on a noop -- and the cfl guard (applies even to a noop, catching a mis-fired below-resolution step).
        accepted = flag in ("healthy", "noop")
        if flag != "noop" and self.tol is not None and err2 is not None:
            accepted = err2 <= self.tol
        if self.cfl_guard is not None:
            accepted = accepted and cfl <= self.cfl_guard

        # FSAL: the fresh stage s_n becomes next step's old node s_{n-1} (built even on a noop -- the
        # stage exists). Explicit schemes keep no previous-solution carry.
        node = (
            [NodeCollision(ys[j], stages[j].step_term, stages[j].std) for j in range(len(ys))]
            if self.scheme.needs_old_node
            else None
        )
        history = [self._history_entry(info, val, 1, snr, None, mse)]
        return {
            "flag": flag,
            "converged": accepted,
            "iters": 1,
            "val": val,
            "mse": mse,
            "sval": sval,
            "snr": snr,
            "err2": err2,
            "cfl": cfl,
            "node": node,
            "solution_carry": None,
            "history": history,
        }
