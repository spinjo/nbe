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
the solve converges to a PLATEAU above the MC floor, which is accepted. The robust median chi^2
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
        n_tol=None,
        chi2_acc=1.2,
        eta_plateau=0.05,
        patience=3,
        div_factor=5.0,
        snr_min=1.0,
        weight_rel_floor=1e-3,
        factor_number=True,
        factor_temperature=True,
        tol=None,
        atol=1e-6,
        rtol=1e-3,
        c_mc=1.0,
        cfl_guard=None,
        telemetry=False,
        telemetry_stride=0,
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
        # factor_number / factor_temperature: the "factor out the collision-unconstrained moments"
        # preconditioner. Each enabled coordinate is (a) Schur-deflated from the shape GN -- its W-metric
        # direction is projected out so the GN never moves it (see _factor_out_dirs) -- and (b) resolved
        # by an exact 1-D solve at the post-step state with FRESH fisher weights (see _factor_out_solve).
        # This removes the stale-weight distortion and the shape/scale double-update a naive joint fit
        # suffers on these weak, near-degenerate directions.
        #   factor_number      -> pin n via the corr scale a* = sum(t/q)/sum(g/q)
        #   factor_temperature -> pin <E> via the exp(-beta*E) energy reweight (boson only)
        # Both on -> rank-2 deflation (pin n AND <E>). The two coordinates decouple: mean energy per
        # particle depends only on the reweight (shape), number only on the scale. Temperature is
        # boson-only (no fermion reweight closed form).
        self._do_number = factor_number
        self._do_temperature = factor_temperature
        self._factor_out_on = factor_number or factor_temperature

        # embedded-error acceptance (CN); tol=None -> accept on the exit flag alone (Euler/fixed/adaptive)
        self.tol = tol
        self.atol = atol
        self.rtol = rtol
        self.c_mc = c_mc  # noise-interlock factor on the L-inf scale
        # CFL guard: reject a step whose Fisher-Rao length (relative move of the fitted g=y^2 f in the
        # solver's own metric) exceeds this (None -> off). Generic "big jump" bound; see _cfl_step.
        self.cfl_guard = cfl_guard
        # conservation telemetry (M1-M4): per-step invariant-flux probes returned in the result dict
        # (None when off). telemetry_stride>0 additionally runs the strided extra-eval probes
        # (Richardson inner-MC bias, fresh-batch shadow) every that-many telemetry calls.
        self.telemetry = telemetry
        self.telemetry_stride = telemetry_stride
        self._telem_step = 0
        # per-species factor-out diagnostics (applied corr scale shift, energy-reweight b, skip flag),
        # refreshed by _factor_out_solve each stepping iteration; read by _eta_telemetry per step.
        self._eta_dcorr = [0.0] * len(self.particles)
        self._eta_dbeta = [0.0] * len(self.particles)
        self._eta_skipped = [False] * len(self.particles)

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
        # so the converged fit matches the model's IS-number to the TARGET's IS-number exactly: the
        # SHAPE step contributes 0 to dn (all dn flows through the flux channel), NOT n=const. Relative
        # floor caps the weight spread at 1/rel_floor^2.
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
    def _factor_out_dirs(self, p, rho_s, y):
        """W-metric directions passed to the GN solver for Schur deflation of the factored-out
        coordinates, evaluated at the current (pre-step) iterate. One column per enabled coordinate:
          number      -> dg/dcorr = g (boson), g*(1-f) (fermion)
          temperature -> dg/db = z*g with z = (E-m)/T   (boson only; the exp(-b*z) reweight direction)
        Deflating these near-degenerate shape-Jacobian directions from the joint GN lets the exact 1-D
        post-step solve own the moment. None when the particle has no eta channel or nothing is
        factored out. Returns (Ns, k)."""
        if not getattr(getattr(p, "net", None), "learn_eta", False):
            return None
        y = y.reshape(-1)
        g = p.fit_quantity(rho_s, y).reshape(-1).detach()
        boson = getattr(p, "is_boson", False)
        cols = []
        if self._do_number:
            cols.append(g if boson else g * (1.0 - (g / y**2).clamp(0.0, 1.0)))
        if self._do_temperature and boson:
            z = (p.get_energy(y).reshape(-1) - float(p.mass.reshape(-1)[0])) / p.temperature
            cols.append(z * g)
        if not cols:
            return None
        return torch.stack(cols, dim=1)  # (Ns, k)

    @torch.no_grad()
    def _fresh_fisher(self, q, g):
        # 1/(q*g) with the same relative floor as _weights, recomputed at the post-step g (not stale)
        m = q * g
        return 1.0 / m.clamp(min=self.weight_rel_floor**2 * m.max().clamp(min=self.eps))

    @torch.no_grad()
    def _factor_out_solve(self, rho_s, ys, g_targets):
        """Exact post-step solve for the factored-out coordinate(s), the Schur-deflation partner of the
        shape GN. Each coordinate the GN deflated (see _factor_out_dirs) is resolved here at the
        post-GN state with FRESH fisher weights, so it sees the actually-accepted (line-searched) shape.
        TEMPERATURE first (it reshapes via the exp(-b*E) energy reweight -> pins the intensive mean
        energy per particle), then
        NUMBER (the corr scale, which absorbs the reweight's overall normalization). They decouple:
        mean energy per particle depends only on the reweight, number only on the scale."""
        for j, p in enumerate(self.particles):
            self._eta_dcorr[j], self._eta_dbeta[j], self._eta_skipped[j] = 0.0, 0.0, False
            if not getattr(getattr(p, "net", None), "learn_eta", False):
                continue
            y = ys[j].reshape(-1)
            t = g_targets[j].reshape(-1)
            q = self._sampling_density(p, y)
            g = p.fit_quantity(rho_s, y).reshape(-1).detach()
            boson = getattr(p, "is_boson", False)
            if self._do_temperature and boson:
                g = self._pin_temperature(p, rho_s, y, g, t, q, j)  # reshapes + re-evals g
            if self._do_number:
                self._pin_number(p, y, g, t, q, j, boson)

    @torch.no_grad()
    def _pin_number(self, p, y, g, t, q, j, boson):
        # pin the number moment via the corr scale (fugacity a = exp(delta): g -> a*g boson,
        # a*g/(1-f+a*f) fermion). Boson: closed-form fisher projection a* = <g,t>_W/<g,g>_W =
        # sum(t/q)/sum(g/q), the exact unfloored 1-D ratio (no conditioning risk, unlike the shape GN).
        # Fermion: safeguarded 1-D root of d/ddelta sum w (g_new-t)^2 (no closed form).
        if boson:
            inv_q = 1.0 / q
            num, den = float((inv_q * t).sum()), float((inv_q * g).sum())
            delta = math.log(num / den) if (den > self.eps and num > self.eps) else None
        else:
            w = self._fresh_fisher(q, g)
            f = (g / y**2).clamp(0.0, 1.0)
            delta = self._fermion_scale_solve(w, g, f, t)
        if delta is None:
            self._eta_skipped[j] = True
        else:
            self._eta_dcorr[j] = delta
            p.apply_eta_log_shift(delta)

    @torch.no_grad()
    def _pin_temperature(self, p, rho_s, y, g, t, q, j):
        # pin the intensive mean energy per particle <E> = e/n via the exp(-b*E) energy reweight
        # (boson). Root-find b so <E>_model(b) = <E>_target (number-independent -- a ratio), apply the
        # exact reparametrization (number-neutral kinetic shape change), and re-eval g for the number
        # pin. Returns the (possibly reweighted) g. Degenerate spectrum (e~m*n, no kinetic spread) ->
        # no leverage, b None, g unchanged.
        inv_q = 1.0 / q
        E = p.get_energy(y).reshape(-1)
        Nt = float((inv_q * t).sum())
        if Nt <= self.eps:  # target carries no number -> no mean energy to match
            self._eta_skipped[j] = True
            return g
        Ebar_t = float((inv_q * E * t).sum()) / Nt  # target mean energy per particle
        b = self._energy_shift_root(E, g, inv_q, Ebar_t, p)
        if b is not None and abs(b) > 1e-12:
            p.apply_energy_shift(b)
            self._eta_dbeta[j] = b
            g = (
                p.fit_quantity(rho_s, y).reshape(-1).detach()
            )  # re-eval at the reweighted shape (new Z)
        return g

    @torch.no_grad()
    def _energy_shift_root(self, E, g, inv_q, Ebar_t, p, bmax=2.0, iters=40):
        """Safeguarded root of h(b) = <E>_model(b) - Ebar_t, with <E>_model(b) = sum(E e^{-b z} g/q) /
        sum(e^{-b z} g/q) and z = kin/T = (E-m)/T. h is MONOTONE DECREASING in b (larger b cools). b is
        the z-space reweight (= beta*T) fed straight to apply_energy_shift. Returns None when it has no
        leverage (energy variance ~0 -> degenerate spectrum, the number pin already fixes E)."""
        z = (E - float(p.mass.reshape(-1)[0])) / p.temperature  # (E - m)/T
        gq = g * inv_q

        def h(b):
            gw = gq * (-b * z).clamp(min=-30, max=30).exp()
            s = float(gw.sum())
            return (float((E * gw).sum()) / s - Ebar_t) if s > self.eps else None

        s0 = float(gq.sum())
        if s0 <= self.eps:
            return None
        Ebar0 = float((E * gq).sum()) / s0
        var0 = (
            float((E * E * gq).sum()) / s0 - Ebar0 * Ebar0
        )  # d<E>/db|0 = -var0 (weighted E-variance)
        if var0 <= self.eps * max(Ebar0 * Ebar0, self.eps):  # no spread to tilt -> degenerate
            return None
        h0 = Ebar0 - Ebar_t
        if abs(h0) <= 1e-10 * max(abs(Ebar_t), self.eps):  # already matched
            return 0.0
        lo, hi = -bmax, bmax
        hlo, hhi = h(lo), h(hi)
        if hlo is None or hhi is None:
            return None
        if hlo * hhi > 0:  # root beyond the trust region -> clamped Newton step (h'(0) = -var0)
            return max(lo, min(hi, h0 / var0))
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            hm = h(mid)
            if hm is None:
                break
            if hlo * hm <= 0:
                hi = mid
            else:
                lo, hlo = mid, hm
        return 0.5 * (lo + hi)

    @torch.no_grad()
    def _fermion_scale_solve(self, w, g, f, t, lo=-2.0, hi=2.0, iters=40):
        # minimize L(delta) = sum w (g_new-t)^2 with g_new = g*a/(1-f+a*f), a = exp(delta). Safeguarded
        # bisection on s(delta) = dL/ddelta; falls back to one linearized GN step (clamped to the
        # bracket) when s has no sign change in [lo,hi]. None when the leverage <d,d>_W collapses
        # (f -> 1 saturates the fugacity response, no observable scale direction).
        one_f = 1.0 - f

        def s_of(delta):
            a = math.exp(delta)
            denom = (one_f + a * f).clamp(min=self.eps)
            g_new = g * a / denom
            g_prime = a * g * one_f / (denom * denom)  # dg_new/ddelta
            return float((w * (g_new - t) * g_prime).sum())

        d = g * one_f  # dg_new/ddelta at a=1
        den = float((w * d * d).sum())
        if den <= self.eps:
            return None
        s_lo, s_hi = s_of(lo), s_of(hi)
        if s_lo * s_hi > 0:  # minimizer outside the bracket -> clamped linearized step
            return max(lo, min(hi, float((w * d * (t - g)).sum()) / den))
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            s_mid = s_of(mid)
            if s_lo * s_mid <= 0:
                hi = mid
            else:
                lo, s_lo = mid, s_mid
        return 0.5 * (lo + hi)

    def _eta_batch(self, rho_s, ys, g_targets, weights_list):
        # Per-species GN batch items, extended (when factor-out is on) with the (Ns, k) directions of
        # the factored-out coordinates Schur-eliminated from the shape solve. Both bools off -> the
        # plain 4-tuple (5th element None).
        deflate = (
            [self._factor_out_dirs(p, rho_s, ys[j]) for j, p in enumerate(self.particles)]
            if self._factor_out_on
            else [None] * len(self.particles)
        )
        return [
            (rho_s, ys[j], g_targets[j].detach(), weights_list[j], deflate[j])
            for j in range(len(self.particles))
        ]

    @torch.no_grad()
    def _apply_eta_scale(self, rho_s, ys, g_targets):
        # Master-only post-shape-step: the exact 1-D factor-out solve. Callers gate on flag/is_master.
        if self._factor_out_on:
            self._factor_out_solve(rho_s, ys, g_targets)

    @torch.no_grad()
    def _eta_telemetry(self, rho_s, ys, g_targets):
        """Per-step factor-out diagnostics at the accepted state (primary species). Reports the applied
        corr shift (dcorr) and energy-reweight b (dbeta) and skip flag, the fraction of the fit residual
        lying in the number/scale direction u in the W-metric (res_frac = cos angle; large -> the shape
        solve left number/scale on the table for the factor-out solve), and the RELATIVE number/energy
        moments of the post-fit residual (t - g)/g. None when factor-out is off."""
        if not self._factor_out_on:
            return None
        j, p = 0, self.particles[0]
        if not getattr(getattr(p, "net", None), "learn_eta", False):
            return None
        y = ys[j].reshape(-1)
        g = p.fit_quantity(rho_s, y).reshape(-1).detach()
        t = g_targets[j].reshape(-1)
        q = self._sampling_density(p, y)
        w = self._fresh_fisher(q, g)
        u = g if getattr(p, "is_boson", False) else g * (1.0 - (g / y**2).clamp(0.0, 1.0))
        r = t - g
        uu, rr = float((w * u * u).sum()), float((w * r * r).sum())
        res_frac = float((w * u * r).sum()) / math.sqrt(max(uu, self.eps) * max(rr, self.eps))
        E = p.get_energy(y).reshape(-1)
        gn, ge = float((g / q).sum()), float((E * g / q).sum())  # IS number / energy of the fit
        return {
            "dcorr": self._eta_dcorr[j],
            "dbeta": self._eta_dbeta[j],  # applied energy reweight b (factor_temperature; 0 else)
            "skipped": self._eta_skipped[j],
            "res_frac": res_frac,  # residual overlap with the scale direction (W-metric cosine)
            "res_n": float(((t - g) / q).sum()) / max(abs(gn), self.eps),  # rel. number residual
            "res_E": float((E * (t - g) / q).sum())
            / max(abs(ge), self.eps),  # rel. energy residual
        }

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
        # integrated over the N outer samples (it grows ~sqrt(N) vs the per-sample z), so gating the noop
        # on it too keeps the stepper tracking the slowly-shifting equilibrium. At true detailed balance
        # the mean is ~0 so this stays O(1), leaving the genuine no-op region a no-op.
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
    def _ratio_flux(h, num_per, den_per):
        # F = sum(h num)/sum(h den) with a linearized ratio-estimator SE from the per-sample scatter
        # e_i = h_i num_i - F h_i den_i (no propagated std needed -- the realized scatter IS the error).
        u = h * num_per
        v = h * den_per
        den = v.sum()
        if den.abs() < 1e-300:
            return 0.0, 0.0
        F = u.sum() / den
        se = (u - F * v).pow(2).sum().sqrt() / den.abs()
        return float(F), float(se)

    @staticmethod
    def _jackknife_ratio(num_per, den_per):
        # a* = sum(num)/sum(den) on the full batch and on each half; the half-vs-full gap estimates the
        # O(1/B) self-normalized ratio bias (delta method). Returns (a_full, |a_h1 - a_h2|/2 as SE).
        a_full = float(num_per.sum() / den_per.sum().clamp(min=1e-300))
        h = num_per.numel() // 2
        if h < 1:
            return a_full, 0.0, 0.0
        a1 = float(num_per[:h].sum() / den_per[:h].sum().clamp(min=1e-300))
        a2 = float(num_per[h : 2 * h].sum() / den_per[h : 2 * h].sum().clamp(min=1e-300))
        return a_full, 0.5 * (a1 + a2) - a_full, 0.5 * abs(a1 - a2)

    @torch.no_grad()
    def _telemetry(self, rho_s, ys, stages, g_targets, g_minuses, old_node):
        """Per-step conservation-invariant probes for the ConservationMonitor, computed at the live
        prepared state. `stages` are the fresh-stage CollisionStepTerm (s_n); `old_node` the FSAL
        list or None.

        Two scopes: species-0 (F*/inj_*; exactly 0 for same-species elastic) and joint_* (numerator
        and denominator concatenated across every marched species before the ratio; exactly 0 for any
        process that conserves the invariant across species). Cross-species transfer (e.g. elastic
        A+B->A+B moving energy between species) is invisible per-species, so only the joint channels
        probe it. No extra collision evals: reuses the caller's per-species stages/targets."""
        if not self.telemetry:
            return None
        self._telem_step += 1
        qs = [self._sampling_density(p, ys[jj].reshape(-1)) for jj, p in enumerate(self.particles)]
        Es = [p.get_energy(ys[jj].reshape(-1)).reshape(-1) for jj, p in enumerate(self.particles)]
        rec = {}

        # primary species-0 probes (kept for single-species-march parity / backward compat)
        j, p = 0, self.particles[0]
        y, q, E = ys[j].reshape(-1), qs[j], Es[j]
        gm = g_minuses[j].reshape(-1)
        s = stages[j].step_term.reshape(-1)
        t = g_targets[j].reshape(-1)
        one = torch.ones_like(E)
        for c, h in (("n", one), ("E", E)):
            F, se = self._ratio_flux(h, s / q, gm / q)  # fresh-stage flux (true 0)
            rec[f"F{c}"], rec[f"F{c}_se"], rec[f"F{c}_z"] = F, se, (F / se if se > 0 else 0.0)
            inj, ise = self._ratio_flux(h, (t - gm) / q, gm / q)  # applied integrator increment
            rec[f"inj_{c}"], rec[f"inj_{c}_se"] = inj, ise
        if self.scheme.needs_old_node and old_node is not None:  # multistep old-stage audit
            so = old_node[j].query(y).step_term.reshape(-1)
            for c, h in (("n", one), ("E", E)):
                oc, ose = self._ratio_flux(h, so / q, gm / q)
                rec[f"old_{c}"], rec[f"old_{c}_se"] = oc, ose
        _, jack, jse = self._jackknife_ratio(t / q, gm / q)  # eta-ratio jackknife bias (number)
        rec["jack_a"], rec["jack_a_se"] = jack, jse
        if self.telemetry_stride and self._telem_step % self.telemetry_stride == 0:
            self._telemetry_strided(rho_s, p, j, y, q, gm, s, E, one, rec)

        # joint cross-species probes: per-species num/den terms concatenated (not averaged) before
        # the ratio -- the mean-zero cancellation of an A<->B transfer only holds jointly
        s_over_q = torch.cat(
            [stages[jj].step_term.reshape(-1) / qs[jj] for jj in range(len(self.particles))]
        )
        g_over_q = torch.cat(
            [g_minuses[jj].reshape(-1) / qs[jj] for jj in range(len(self.particles))]
        )
        inj_over_q = torch.cat(
            [
                (g_targets[jj].reshape(-1) - g_minuses[jj].reshape(-1)) / qs[jj]
                for jj in range(len(self.particles))
            ]
        )
        E_all = torch.cat(Es)
        one_all = torch.ones_like(E_all)
        for c, h in (("n", one_all), ("E", E_all)):
            F, se = self._ratio_flux(h, s_over_q, g_over_q)
            rec[f"joint_F{c}"], rec[f"joint_F{c}_se"], rec[f"joint_F{c}_z"] = (
                F,
                se,
                (F / se if se > 0 else 0.0),
            )
            inj, ise = self._ratio_flux(h, inj_over_q, g_over_q)
            rec[f"joint_inj_{c}"], rec[f"joint_inj_{c}_se"] = inj, ise
        return rec

    @torch.no_grad()
    def _telemetry_strided(self, rho_s, p, j, y, q, g, s, E, one, rec):
        # M3 inner-MC Richardson (skip if doubling nsamples would blow the phase-space budget) + M4
        # fresh-batch shadow. Both need extra collision evals -> strided, opt-in.
        if self.batchsize * self.nsamples * self.accumulate * 2 < 4_000_000:
            s2 = self.bath.get_collision_step_term(
                y, self.nsamples, ip=self.ips[j], accumulate=2 * self.accumulate
            ).step_term.reshape(-1)
            rc, rse = self._ratio_flux(one, (s - s2) / q, g / q)
            rec["rich_n"], rec["rich_n_se"] = rc, rse
        y2 = p.sample(1)[0].reshape(-1).detach()  # independent outer batch at the same state
        q2 = self._sampling_density(p, y2)
        g2 = p.fit_quantity(rho_s, y2).reshape(-1).detach()
        s2 = self.bath.get_collision_step_term(
            y2, self.nsamples, ip=self.ips[j], accumulate=self.accumulate
        ).step_term.reshape(-1)
        E2 = p.get_energy(y2).reshape(-1)
        for c, h in (("n", torch.ones_like(E2)), ("E", E2)):
            F, se = self._ratio_flux(h, s2 / q2, g2 / q2)
            rec[f"shadow_F{c}"], rec[f"shadow_F{c}_se"] = F, se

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
            # skipped.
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
                # residual plateaued without reaching the MC floor: accept as the expressivity floor
                # (the model genuinely can't do better -- see div_factor above for the non-contractive
                # case, which rejects instead).
                flag = "healthy"
            else:
                flag = None  # still descending: take a step

            flag = self._sync_flag(flag)  # multi-GPU: every rank agrees on the exit decision

            # The natural-gradient solve (Jacobian + eigh/SVD) runs on the master rank only; the workers
            # then receive the updated theta. apply=True only when stepping. The batch carries the
            # factored-out coordinate directions (number/temperature deflation) in its 5th element.
            batch = self._eta_batch(rho_s, ys, g_targets, weights_list)
            info = (
                (self.optimizer.step(lambda b=batch: b, apply=flag is None) or {})
                if is_master()
                else {}
            )
            # factor-out solve: exact 1-D pins after the shape GN (stepping iters only), master-only;
            # the broadcast below propagates both the GN update and the corr/reweight shifts to workers.
            if flag is None and is_master():
                self._apply_eta_scale(rho_s, ys, g_targets)
            broadcast_module_(
                self.particles
            )  # propagate the master update + eta scale-solve to workers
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
        telem = (
            self._telemetry(rho_s, ys, live_steps, g_targets, g_minuses, old_node) if ys else None
        )
        eta_diag = self._eta_telemetry(rho_s, ys, g_targets) if ys else None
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
            "telemetry": telem,
            "eta_diag": eta_diag,
        }

    def _run_step_explicit(self, logx_minus, logx_new, old_node=None, dlogx_prev=None):
        """Explicit one-collision/one-GN-step x-step (explicit_euler / ab2).

        The warm-start params at entry ARE the previous solution g_n, so the stage s(g_n, x_n) is
        computed once at logx_minus -- no functional_call, no Picard loop. The scheme builds a frozen
        target; a single natural-gradient fit (+ the closed-form eta block step) moves the network to it
        at logx_new. AB2 carries the fresh stage s_n forward as the next step's old node (FSAL). Returns
        the SAME result-dict shape run_step does (iters=1, one history entry)."""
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
            self._weights(self.particles[j], rho_s, ys[j], q=qs[j]) for j in range(len(self.particles))
        ]

        # noop gate: the LARGER of the per-sample and batch-integrated drift significance of the stage
        # (mirrors the implicit fast path). Below resolution -> the warm-started net is already correct.
        snr = self._snr(stages)
        drift_z = max(snr, self._integrated_drift_z(stages))
        flag = self._sync_flag("noop" if drift_z < self.snr_min else "healthy")

        # exactly ONE GN shape step + the factor-out solve, master-only (skipped entirely on a noop)
        info = {}
        if flag != "noop":
            batch = self._eta_batch(rho_s, ys, g_targets, weights_list)
            info = (self.optimizer.step(lambda b=batch: b, apply=True) or {}) if is_master() else {}
            if is_master():
                self._apply_eta_scale(rho_s, ys, g_targets)
            broadcast_module_(self.particles)  # propagate the master update + factor-out shifts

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
        telem = self._telemetry(rho_s, ys, stages, g_targets, g_minuses, old_node)
        eta_diag = self._eta_telemetry(rho_s, ys, g_targets)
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
            "telemetry": telem,
            "eta_diag": eta_diag,
        }
