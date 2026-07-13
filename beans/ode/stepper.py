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
  - stall   : chi^2 grew past div_factor*chi^2_0 AND the normalized residual is still above the noise
              scale (fres > div_fres) -> the implicit Picard is not contractive (dlogx too large) ->
              REJECT. The fres floor is decisive: a warm start already at the fixed point (stiff start
              equilibrium IC, or a frozen tail) has chi^2_0 at the MC/machine floor, so noise trivially
              exceeds div_factor*chi^2_0 -- but its residual sits far below the noise scale (fres << 1),
              so it is NOT divergence and must be accepted, not rejected.
  - cap     : max_iters without converging -> REJECT
Two floors matter. The MC noise floor (chi^2~1) is reachable only when the model CAN fit to MC
precision (massless / deep-relativistic). In freeze-out the gamma mixture is expressivity-limited (it
cannot represent the non-equilibrium y^2*f shape to the collision's MC precision, std ~ 1/sqrt(N)), so
the solve converges to a PLATEAU above the MC floor, which is accepted. The robust median chi^2
keeps the floor in reach in the relativistic regime by ignoring the expressivity-limited tail, and is
stable enough across the per-iter resampling for the plateau detector. Reject is reserved for genuine
divergence. SNR is an advisory (drift-below-resolution) hint, not an acceptance gate."""

import collections
import math

import torch
import torch.func

from experiments.distributed import (
    broadcast_,
    broadcast_floats,
    broadcast_int,
    broadcast_module_,
    is_master,
)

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
        div_fres=1.0,
        snr_min=1.0,
        weight_rel_floor=1e-4,
        factor_number=True,
        factor_temperature=True,
        tol=None,
        atol=1e-6,
        rtol=1e-3,
        c_mc=1.0,
        cfl_guard=None,
        jump_guard=None,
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
        self.div_fres = div_fres  # absolute floor: divergence also needs fres > this (residual above noise scale)
        self.snr_min = (
            snr_min  # advisory: median per-sample |C/H|/std below which drift is sub-resolution
        )
        self.weight_rel_floor = (
            weight_rel_floor  # relative floor on the per-sample redchi2 std denom (_z2)
        )
        # factor_number / factor_temperature: the "factor out the collision-unconstrained moments"
        # preconditioner. Each enabled coordinate is (a) Schur-deflated from the shape GN -- its W-metric
        # direction is projected out so the GN never moves it (see _factor_out_dirs) -- and (b) resolved
        # by an exact 1-D solve at the post-step state with FRESH fisher weights (see _factor_out_solve).
        # This removes the stale-weight distortion and the shape/scale double-update a naive joint fit
        # suffers on these weak, near-degenerate directions.
        #   factor_number      -> pin n via the corr scale (boson closed form / fermion fugacity root)
        #   factor_temperature -> pin <E> via the exp(-beta*E) energy reweight
        # Both on -> rank-2 deflation (pin n AND <E>). Boson: the two coordinates decouple (mean energy
        # per particle depends only on the reweight, number only on the scale). Fermion: coupled through
        # Pauli blocking, solved jointly by nesting the number solve inside the reweight root
        # (see _energy_shift_root).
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
        # Moment-jump gate: reject a step whose applied target-increment is dominated by a single
        # heavy-tailed MC draw (`share` over threshold, with a mild `scale` MAD-outlier floor so it
        # never fires on well-resolved noise -- see _jump_fires). jump_guard mirrors cfl_guard's
        # "None disables" convention but is a dict {enabled, share, ...}; the raw stats + rolling
        # history are always computed (independent of jump_guard) -- only the accept/reject override
        # is gated on _jump_guard_on.
        self.jump_guard = jump_guard
        self._jump_guard_on = bool(jump_guard) and jump_guard.get("enabled", True)
        self._jump_share_thr = float(jump_guard.get("share", 0.5)) if jump_guard else 0.5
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
        # per-species IS-moment deltas of the current/last Picard iteration: gn = post-GN - pre-GN
        # (true solve motion), pin = post-pin - post-GN (pin transmission). Set by _factor_out_solve.
        self._gn_n = [0.0] * len(self.particles)
        self._gn_E = [0.0] * len(self.particles)
        self._pin_n = [0.0] * len(self.particles)
        self._pin_E = [0.0] * len(self.particles)
        # rolling history (last ~50 committed steps) of relative moment deltas per species + joint,
        # the MAD reference _scale is judged against. Pushed only on acceptance (_jump_commit).
        self._dn_hist = [collections.deque(maxlen=50) for _ in self.particles]
        self._dE_hist = [collections.deque(maxlen=50) for _ in self.particles]
        self._dn_hist_joint = collections.deque(maxlen=50)
        self._dE_hist_joint = collections.deque(maxlen=50)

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

        # optional EM-temperature solve hooks (neff): the bath marches a shared T_EM DOF by an exact
        # 1-D energy-balance solve at each step. Absent (None) on every other experiment -> full no-op.
        # NOTE (multi-GPU): the shared T_EM param is NOT in broadcast_module_; the solve is deterministic
        # across ranks today only because the collision reduces to master and the outer y are broadcast.
        # A non-deterministic EM solve would need an explicit T_EM broadcast before any multi-GPU neff run.
        self._em_freeze = getattr(bath, "em_freeze", None)
        self._em_update = getattr(bath, "em_step_update", None)
        self._em_coupling = getattr(bath, "em_coupling", False)
        self._em_tol = getattr(bath, "em_solve_tol", 1e-12)
        if (
            self._em_update is not None
        ):  # fail fast on an integrator with no EM balance (AB2), at build
            try:  # time rather than mid-first-step (em_balance raises NotImplementedError there)
                self.scheme.em_balance(has_old=False, has_prev=False, dlogx=1.0, dlogx_prev=None)
            except NotImplementedError as e:
                raise ValueError(
                    f"neff EM solve does not support integrator {type(self.scheme).__name__}; use "
                    f"bdf2 / crank_nicolson / implicit_euler / explicit_euler"
                ) from e

    def _rho(self, n):
        return self.rho0.expand(n, -1)

    def _g_minus(self, particle, rho, y, params_minus, consts_minus):
        # frozen previous solution y^2*f; functional_call substitutes params without touching the live ones
        def f(r, yy):
            return torch.func.functional_call(particle, params_minus, (r, yy, *consts_minus))

        return torch.func.vmap(f)(rho, y).detach()

    @torch.no_grad()
    def _sampling_density(self, particle, y):
        # q: sampling density per outer point (the density the y were DRAWN from). get_log_prob pairs a
        # 1-D y diagonally (each y_i at its own control point) for both statistics.
        return particle.get_log_prob(y).reshape(-1).exp().detach()

    @torch.no_grad()
    def _fisher_weight(self, m):
        # Fisher-Rao GN weight w = 1/(q*g), shared by the shape GN and the pins. Pure importance
        # weight: the eta-channel stationarity sum_i w_i g_i r_i = 0 reads sum_i r_i/q_i = 0, the
        # unbiased IS-moment match. Returns (w, ess) with ess the effective sample size the solve sees
        # -- a robustness diagnostic (logged), collapsing toward O(1) when the weights develop a
        # heavy tail (a regime the model/sampler has outgrown), not a correction that is applied.
        w = 1.0 / m.clamp(min=self.eps)
        sw = w.sum()
        ess = float(sw * sw / (w * w).sum().clamp(min=self.eps))
        return w, ess

    @torch.no_grad()
    def _weights_and_pre_gn(self, particle, rho_s, y, q=None):
        # Like _weights, but also returns (g, q) -- the pre-GN IS-moment inputs -- from the same
        # forward pass, so the pre-GN checkpoint costs zero extra fit_quantity calls.
        if q is None:
            q = self._sampling_density(particle, y)
        g = particle.fit_quantity(rho_s, y).reshape(-1).detach()
        w, self._ess_last = self._fisher_weight(q * g)  # ess: effective sample size diagnostic
        return w, g, q

    @torch.no_grad()
    def _weights(self, particle, rho_s, y, q=None):
        # Fisher-Rao GN fit weights w = 1/(q*g): the q-sampled MC estimate of <u,v> = int u v / g dy.
        # The eta-channel stationarity sum_i w_i g_i r_i = 0 (dg/dcorr = g) then reads sum_i r_i/q_i = 0,
        # so the converged fit matches the model's IS-number to the TARGET's IS-number exactly: the
        # SHAPE step contributes 0 to dn (all dn flows through the flux channel), NOT n=const.
        # q: the sampling density y was drawn from. None -> read it here at the live prepared state
        # (implicit path, sampling and weighting share one state). The explicit path draws y at
        # logx_minus but weights at logx_new, so it precomputes q at logx_minus and passes it in while g
        # stays the live Fisher factor -- using the live q would bias the metric estimate.
        return self._weights_and_pre_gn(particle, rho_s, y, q)[0]

    # median of a chi^2_1 variable: normalizes the robust reduced chi^2 to ~1 at the MC noise floor
    _CHI2_1_MEDIAN = 0.454936
    _JUMP_WARMUP = 20  # committed-history length below which the jump gate is inactive
    _JUMP_SHARE_MIN_SCALE = (
        3.0  # scale floor gating the share trigger (never fire on well-resolved noise)
    )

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
        # Reported stepping metric `fres`: the fit residual in err's noise scale, mean((r/sc)^2) with
        # r = fit - target, sc = atol + rtol*|g| + c_mc*sigma. Dimensionless and comparable across x
        # (the raw Fisher solve-loss scale drifts with the weight): <1 the fit beats the local
        # noise/tol scale, >1 the pointwise fit is expressivity-limited (the Boltzmann tail, where the
        # INTEGRAL n still conserves). 1 == residual at the noise scale.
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
          temperature -> dg/db = z*g (boson), z*g*(1-f) (fermion); z = (E-m)/T, the reweight direction.
            The fermion column's z-independent piece lies in the number column's span, so z*g*(1-f) is
            an adequate deflation direction (the exact 1-D solve owns the moment either way).
        Deflating these near-degenerate shape-Jacobian directions from the joint GN lets the exact 1-D
        post-step solve own the moment. None when the particle has no eta channel or nothing is
        factored out. Returns (Ns, k)."""
        if not getattr(getattr(p, "net", None), "learn_eta", False):
            return None
        y = y.reshape(-1)
        g = p.fit_quantity(rho_s, y).reshape(-1).detach()
        boson = getattr(p, "is_boson", False)
        one_f = None if boson else 1.0 - (g / y**2).clamp(0.0, 1.0)
        cols = []
        if self._do_number:
            cols.append(g if boson else g * one_f)
        if self._do_temperature:
            z = (p.get_energy(y).reshape(-1) - float(p.mass.reshape(-1)[0])) / p.temperature
            cols.append(z * g if boson else z * g * one_f)
        if not cols:
            return None
        return torch.stack(cols, dim=1)  # (Ns, k)

    @torch.no_grad()
    def _fresh_fisher(self, q, g):
        # 1/(q*g) recomputed at the post-step g so the pin channel and the shape GN see one metric.
        return self._fisher_weight(q * g)[0]

    @torch.no_grad()
    def _factor_out_solve(self, rho_s, ys, g_targets, pre_gn=None):
        """Exact post-step solve for the factored-out coordinate(s), the Schur-deflation partner of the
        shape GN. Each coordinate the GN deflated (see _factor_out_dirs) is resolved here at the
        post-GN state with FRESH fisher weights, so it sees the actually-accepted (line-searched) shape.
        TEMPERATURE first (it reshapes via the exp(-b*E) energy reweight -> pins the intensive mean
        energy per particle), then
        NUMBER (the corr scale, which absorbs the reweight's overall normalization). Boson: the two
        decouple exactly (mean energy per particle depends only on the reweight, number only on the
        scale), so one pass pins both. Fermion: coupled (the fugacity scale reshapes f through Pauli
        blocking and moves <E>), but both pins are affine shifts of logit f = log f_bare, so the
        temperature root nests the exact number solve (see _energy_shift_root) and one pass is
        still jointly exact.

        `pre_gn`: per-species (n, E) IS-moment pair of the fit BEFORE this GN step, used as the
        same-batch baseline. When given, also fills self._gn_n/_gn_E (post-GN - pre-GN) and
        self._pin_n/_pin_E (post-pin - post-GN) as DIMENSIONLESS fractions of that baseline (see
        below); both reset to 0.0 here regardless."""
        for j, p in enumerate(self.particles):
            self._eta_dcorr[j], self._eta_dbeta[j], self._eta_skipped[j] = 0.0, 0.0, False
            self._gn_n[j] = self._gn_E[j] = self._pin_n[j] = self._pin_E[j] = 0.0
            if not getattr(getattr(p, "net", None), "learn_eta", False):
                continue
            y = ys[j].reshape(-1)
            t = g_targets[j].reshape(-1)
            q = self._sampling_density(p, y)
            E = p.get_energy(y).reshape(-1)
            g = p.fit_quantity(rho_s, y).reshape(-1).detach()  # post-GN, pre-pin
            post_gn_n, post_gn_E = float((g / q).sum()), float((E * g / q).sum())
            # Dimensionless checkpoint deltas: divide the same-batch IS-moment DIFFERENCES by the
            # same-batch pre-GN IS baseline, so the raw sums' Ns / 2pi^2 / dofs / eta conventions cancel
            # and gn_*/pin_* become fractions directly comparable to dn/dE. (The raw sums run ~Ns*2pi^2*n,
            # so summing them against the quadrature n_old inflated the budget page by ~Ns*2pi^2.) The
            # SAME baseline serves gn and pin, so gn_frac + pin_frac telescopes to (post_pin - pre)/pre.
            base = pre_gn[j] if (pre_gn is not None and pre_gn[j] is not None) else (None, None)
            base_n = base[0] if base[0] is not None and abs(base[0]) > self.eps else None
            base_E = base[1] if base[1] is not None and abs(base[1]) > self.eps else None
            if base_n is not None:
                self._gn_n[j] = (post_gn_n - base[0]) / base_n
            if base_E is not None:
                self._gn_E[j] = (post_gn_E - base[1]) / base_E
            boson = getattr(p, "is_boson", False)
            pinned = self._do_temperature or self._do_number
            if self._do_temperature:
                g = self._pin_temperature(p, rho_s, y, g, t, q, j)  # reshapes + re-evals g
            if self._do_number:
                self._pin_number(p, y, g, t, q, j, boson)
            if pinned:
                g_post = (
                    p.fit_quantity(rho_s, y).reshape(-1).detach()
                )  # definitive post-pin re-eval
                post_pin_n = float((g_post / q).sum())
                post_pin_E = float((E * g_post / q).sum())
                if base_n is not None:
                    self._pin_n[j] = (post_pin_n - post_gn_n) / base_n
                if base_E is not None:
                    self._pin_E[j] = (post_pin_E - post_gn_E) / base_E

    @torch.no_grad()
    def _pin_number(self, p, y, g, t, q, j, boson):
        # pin the IS number moment sum(g/q) -> sum(t/q) via the corr scale (fugacity a = exp(delta):
        # g -> a*g boson, a*g/(1-f+a*f) fermion). Boson: closed-form ratio a* = sum(t/q)/sum(g/q).
        # Fermion: safeguarded bisection on the same moment (monotone in delta; no closed form). Both
        # zero the number residual exactly.
        inv_q = 1.0 / q
        if boson:
            num, den = float((inv_q * t).sum()), float((inv_q * g).sum())
            delta = math.log(num / den) if (den > self.eps and num > self.eps) else None
        else:
            f = (g / y**2).clamp(0.0, 1.0)
            delta = self._fermion_number_solve(inv_q, g, f, t)
        if delta is None:
            self._eta_skipped[j] = True
        else:
            self._eta_dcorr[j] = delta
            p.apply_eta_log_shift(delta)

    @torch.no_grad()
    def _pin_temperature(self, p, rho_s, y, g, t, q, j):
        # pin the intensive mean energy per particle <E> = e/n via the energy reweight (boson: exact
        # exp(-b*E) mixture reparametrization; fermion: the same reweight of f_bare, applied through the
        # energy_reweight_response predictor). Root-find b so <E>_model(b) = <E>_target (boson: number-
        # independent -- a ratio; fermion with the number pin also on: <E> AFTER the exact number solve,
        # so the subsequent _pin_number lands the joint pin), apply the reparametrization, and re-eval g
        # for the number pin. Returns the (possibly reweighted) g. Degenerate spectrum (e~m*n, no
        # kinetic spread) -> no leverage, b None, g unchanged.
        inv_q = 1.0 / q
        E = p.get_energy(y).reshape(-1)
        Nt = float((inv_q * t).sum())
        if Nt <= self.eps:  # target carries no number -> no mean energy to match
            self._eta_skipped[j] = True
            return g
        Ebar_t = float((inv_q * E * t).sum()) / Nt  # target mean energy per particle
        b = self._energy_shift_root(
            rho_s, y, E, g, inv_q, Ebar_t, p, t=t if self._do_number else None
        )
        if b is not None and abs(b) > 1e-12:
            p.apply_energy_shift(b)
            self._eta_dbeta[j] = b
            g = (
                p.fit_quantity(rho_s, y).reshape(-1).detach()
            )  # re-eval at the reweighted shape (new Z)
        return g

    @torch.no_grad()
    def _energy_shift_root(self, rho_s, y, E, g, inv_q, Ebar_t, p, t=None, bmax=2.0, iters=40):
        """Safeguarded root of h(b) = <E>_model(b) - Ebar_t, b the energy reweight fed to
        apply_energy_shift. Boson: <E>_model(b) = sum(E e^{-b z} g/q)/sum(e^{-b z} g/q), z = (E-m)/T,
        monotone decreasing (larger b cools; h'(0) = -var0). Fermion with `t` given (number pin also
        on): each h evaluation runs the exact number solve on the reweight response first, so the
        root b is the JOINT (n, <E>) pin -- both pins are affine shifts of logit f (delta - b*z; the
        response's log Z(b) is a constant the number solve absorbs), making the number-pinned <E>
        the moment map of a 2-parameter exponential family: monotone decreasing in b, unique joint
        solution, bisection exact. Fermion without `t`: raw response mean (its log Z(b) breaks clean
        monotonicity) -- same bracket bisection, finite-difference slope for the Newton fallback.
        Returns None with no leverage (energy variance / reweight response ~0 -> degenerate
        spectrum)."""
        boson = getattr(p, "is_boson", False)
        nested = t is not None and not boson
        gq = g * inv_q
        s0 = float(gq.sum())
        if s0 <= self.eps:
            return None
        Ebar0 = float((E * gq).sum()) / s0
        if boson:
            z = (E - float(p.mass.reshape(-1)[0])) / p.temperature  # (E - m)/T

            def h(b):
                gw = gq * (-b * z).clamp(min=-30, max=30).exp()
                s = float(gw.sum())
                return (float((E * gw).sum()) / s - Ebar_t) if s > self.eps else None

            var0 = float((E * E * gq).sum()) / s0 - Ebar0 * Ebar0  # d<E>/db|0 = -var0
            if var0 <= self.eps * max(Ebar0 * Ebar0, self.eps):  # no spread to tilt -> degenerate
                return None

            def newton_step(h0):
                return h0 / var0

            h0 = Ebar0 - Ebar_t
        else:

            def h(b):
                gb = p.energy_reweight_response(rho_s, y, g, b).reshape(-1)
                if nested:
                    fb = (gb / y**2).clamp(0.0, 1.0)
                    delta = self._fermion_number_solve(inv_q, gb, fb, t)
                    if delta is None:
                        return None
                    a = math.exp(delta)
                    gb = gb * a / ((1.0 - fb) + a * fb).clamp(min=self.eps)
                gw = gb * inv_q
                s = float(gw.sum())
                return (float((E * gw).sum()) / s - Ebar_t) if s > self.eps else None

            h0 = h(0.0) if nested else (Ebar0 - Ebar_t)
            if h0 is None:
                return None
            db = 1e-4  # finite-difference slope d<E>/db|0 (leverage check + Newton fallback)
            hd = h(db)
            if hd is None:
                return None
            slope0 = (hd - h0) / db
            if abs(slope0) <= self.eps * max(Ebar0 * Ebar0, self.eps):  # no reweight leverage
                return None

            def newton_step(h0):
                return -h0 / slope0

        if abs(h0) <= 1e-10 * max(abs(Ebar_t), self.eps):  # already matched
            return 0.0
        lo, hi = -bmax, bmax
        hlo, hhi = h(lo), h(hi)
        # the fermion reweight is undefined for b <= -min(rate) (component r+b<=0 -> g collapses, h None);
        # contract an invalid bracket end toward 0 until finite (no-op for the boson, whose h is always
        # finite). Newton fallback if a usable bracket end can't be found.
        for _ in range(60):
            if hlo is not None:
                break
            lo *= 0.5
            hlo = h(lo)
        for _ in range(60):
            if hhi is not None:
                break
            hi *= 0.5
            hhi = h(hi)
        if hlo is None or hhi is None:
            return None
        if hlo * hhi > 0:  # root beyond the trust region
            if (
                nested
            ):  # number-pinned <E> is monotone decreasing -> the near bracket end is optimal
                return lo if hlo < 0 else hi
            return max(lo, min(hi, newton_step(h0)))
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
    def _fermion_number_solve(self, inv_q, g, f, t, bracket=20.0, iters=60):
        # solve N(delta) = sum(g_new/q) = Nt with g_new = g*a/(1-f+a*f), a = exp(delta). N is monotone
        # non-decreasing in delta, so safeguarded bisection is exact (the fermion analog of the boson
        # closed-form pin). Bounds: N(-inf) -> 0, N(+inf) -> sum(y^2/q) (the Pauli ceiling). None with
        # no target or no leverage (all samples Pauli-saturated); clamp when Nt is beyond the ceiling.
        one_f = 1.0 - f
        Nt = float((inv_q * t).sum())
        if Nt <= self.eps:
            return None
        if float((inv_q * g * one_f).sum()) <= self.eps:  # no scale leverage (f -> 1 everywhere)
            return None

        def N_of(delta):
            a = math.exp(delta)
            return float((inv_q * g * a / (one_f + a * f).clamp(min=self.eps)).sum())

        lo, hi = -bracket, bracket
        N_lo, N_hi = N_of(lo), N_of(hi)
        if Nt <= N_lo:  # target below the reachable floor
            return lo
        if Nt >= N_hi:  # target at/above the Pauli ceiling -> clamp to the bracket
            return hi
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            if N_of(mid) < Nt:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def _eta_batch(self, rho_s, ys, g_targets, weights_list):
        # Per-species GN batch items, extended (when factor-out is on) with the (Ns, k) directions of
        # the factored-out coordinates Schur-eliminated from the shape solve. Both bools off -> the
        # 5th element is None.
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
    def _apply_eta_scale(self, rho_s, ys, g_targets, pre_gn=None):
        # Master-only post-shape-step: the exact 1-D factor-out solve. Callers gate on flag/is_master.
        if self._factor_out_on:
            self._factor_out_solve(rho_s, ys, g_targets, pre_gn)

    def _sync_factor_out_diag(self):
        """Broadcast the master-only-computed per-species factor-out diagnostics (pin shift/reweight +
        checkpoint deltas) to worker ranks in one packed call. No-op single-process; called
        unconditionally on every rank (worker input is ignored, only rank-0's content matters)."""
        n = len(self.particles)
        flat = broadcast_floats(
            self._eta_dcorr + self._eta_dbeta + self._gn_n + self._gn_E + self._pin_n + self._pin_E
        )
        (self._eta_dcorr, self._eta_dbeta, self._gn_n, self._gn_E, self._pin_n, self._pin_E) = (
            flat[0:n],
            flat[n : 2 * n],
            flat[2 * n : 3 * n],
            flat[3 * n : 4 * n],
            flat[4 * n : 5 * n],
            flat[5 * n : 6 * n],
        )

    @torch.no_grad()
    def _eta_telemetry(
        self,
        rho_s,
        ys,
        g_targets,
        gn_n=None,
        gn_E=None,
        pin_n=None,
        pin_E=None,
        gn_n_joint=None,
        gn_E_joint=None,
        pin_n_joint=None,
        pin_E_joint=None,
    ):
        """Per-step factor-out diagnostics at the accepted state (primary species). Reports the applied
        corr shift (pin_shift_n) and energy-reweight b (pin_shift_E) and skip flag, the fraction of the
        fit residual lying in the number/scale direction u in the W-metric (res_frac = cos angle; large
        -> the shape solve left number/scale on the table for the factor-out solve), the RELATIVE
        number/energy moments of the post-fit residual (t - g)/g, and the checkpoint-decomposition
        moment deltas (gn_*/pin_*, per species + totals-joint, summed over this step's Picard
        iterations by the caller). None when factor-out is off."""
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
            "gn_n": gn_n,  # GN-motion of the fit IS-moments (solve meter), per species
            "gn_E": gn_E,
            "pin_n": pin_n,  # pin-motion (post-pin - post-GN), per species
            "pin_E": pin_E,
            "gn_n_joint": gn_n_joint,  # totals-based joint (normalized like dn/dE)
            "gn_E_joint": gn_E_joint,
            "pin_n_joint": pin_n_joint,
            "pin_E_joint": pin_E_joint,
            "pin_shift_n": self._eta_dcorr[j],  # applied number-pin corr shift
            "pin_shift_E": self._eta_dbeta[
                j
            ],  # applied energy reweight b (factor_temperature; 0 else)
            "skipped": self._eta_skipped[j],
            "pin_frac": res_frac,  # residual overlap with the scale direction (W-metric cosine)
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
        # Returns the WRMS err (the PI control signal + accuracy gate); None for 1st-order schemes.
        if any(e is None for e in errs):
            return None
        err = torch.cat(errs)
        g_minus = torch.cat(g_minuses)
        std = torch.cat(stds)  # CN: target std == error-estimate std (same propagation)
        sc = self.atol + self.rtol * g_minus.abs() + self.c_mc * std
        return float(((err / sc) ** 2).mean().sqrt())

    def _fold_em_err(self, err):
        # Fold the EM sector's (noise-free) Milne local-error into the WRMS signal via max, so the
        # step controller sees whichever sector (neutrino or T_EM) is less converged. No-op without
        # a BDF2 predictor (self-start / neutrino-only).
        if self._em_update is None:
            return err
        last = getattr(self.bath, "_em_last", None)
        pred = last.get("rho_EM_pred") if last else None
        if pred is None:
            return err
        rho_em = last["rho_EM"]
        err_em = abs(rho_em - pred) / (self.atol + self.rtol * abs(rho_em))
        return err_em if err is None else max(err, err_em)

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
    def _median(values):
        s = sorted(values)
        m = len(s) // 2
        return s[m] if len(s) % 2 else 0.5 * (s[m - 1] + s[m])

    @classmethod
    def _mad(cls, values, center):
        return cls._median([abs(v - center) for v in values])

    def _scale(self, delta, hist, *, zero_centered, noise_floor=0.0):
        # z-like outlier statistic of this step's delta vs its own recent committed history; None
        # during warm-up. Numerator and MAD share the SAME center (0 for a conserved invariant, the
        # running median otherwise) -- centering only the MAD would let a steady secular drift (e.g.
        # n in 2<->3) blow up `scale` despite a tight history.
        # `noise_floor`: the MC standard error of `delta` (relative). Near equilibrium the committed
        # history collapses to ~1e-8 and MAD with it, so an unresolvable (noise-sized) delta scores as
        # a huge "jump"; flooring the MAD at the delta's own MC error means a delta below MC resolution
        # can never fire the gate. Floors at eps only when noise_floor is 0 (legacy/no-std path).
        if len(hist) < self._JUMP_WARMUP:
            return None
        values = list(hist)
        center = 0.0 if zero_centered else self._median(values)
        mad = max(self._mad(values, center), self.eps, noise_floor)
        return abs(delta - center) / mad

    @staticmethod
    def _share(contrib):
        # max|single-sample contribution| / sum|contribution| of a (Ns,) per-sample batch --
        # single-MC-draw dominance of the applied target-increment.
        absval = contrib.abs()
        total = float(absval.sum())
        return float(absval.max()) / total if total > 0.0 else 0.0

    def _jump_fires(self, scale, share):
        # Rejects an increment dominated by a single heavy-tailed MC draw (`share`), gated by a mild
        # `scale` MAD-outlier floor so it never fires on well-resolved noise. A large MAD-outlier that
        # is NOT single-draw-dominated is real physics (e.g. a secular onset spread across samples)
        # and must not fire here -- a standalone `scale` trigger can never adapt since the reference
        # history only updates on accepted steps. cfl_guard/stall cover genuine solver overshoots.
        return (
            scale is not None
            and share > self._jump_share_thr
            and scale > self._JUMP_SHARE_MIN_SCALE
        )

    @torch.no_grad()
    def _jump_gate(self, ys, g_targets, g_minuses, dn, dE, dn_joint, dE_joint, qs=None, stds=None):
        """Moment-jump gate scan. Computed independent of self.telemetry and of whether the guard
        itself is enabled -- the diagnostic and its rolling history must stay live regardless. Two
        statistics per channel (species x {n,E}, plus joint): `scale` (MAD-outlier vs recent
        committed history, see _scale) and `share` (single-MC-draw dominance, see _share). `qs`:
        optional precomputed per-species sampling density (None -> compute fresh at the live state).
        `stds`: per-species target per-sample std (from scheme.build); when given, each channel's
        `scale` MAD is floored at the relative MC standard error of that channel's committed moment
        increment, so a delta below MC resolution never registers as a jump (near-equilibrium fix).
        Returns (fired, culprit, diag) -- culprit names the first channel over threshold."""
        J = len(self.particles)
        scale_n, scale_E, share_n, share_E = [None] * J, [None] * J, [None] * J, [None] * J
        contrib_n_all, contrib_E_all = [], []
        se_n_all, se_E_all, nsc_all, esc_all = [], [], 0.0, 0.0
        fired, culprit = False, None
        for j, p in enumerate(self.particles):
            y = ys[j].reshape(-1)
            q = qs[j] if qs is not None else self._sampling_density(p, y)
            t, gm = g_targets[j].reshape(-1), g_minuses[j].reshape(-1)
            E = p.get_energy(y).reshape(-1)
            c_n = (t - gm) / q
            c_E = E * c_n
            contrib_n_all.append(c_n)
            contrib_E_all.append(c_E)
            share_n[j], share_E[j] = self._share(c_n), self._share(c_E)
            # relative MC standard error of this channel's number/energy increment: the target t
            # carries per-sample std -> Var(sum(std/q)) for number, Var(sum(E std/q)) for energy;
            # normalized by the IS moment scale (sum(gm/q)) so the floor is comparable to dn/dE.
            fn_n = fn_E = 0.0
            if stds is not None:
                s = stds[j].reshape(-1)
                se_n = float(((s / q) ** 2).sum()) ** 0.5
                se_E = float(((E * s / q) ** 2).sum()) ** 0.5
                nsc = abs(float((gm / q).sum()))
                esc = abs(float((E * gm / q).sum()))
                fn_n = se_n / max(nsc, self.eps)
                fn_E = se_E / max(esc, self.eps)
                se_n_all.append(se_n)
                se_E_all.append(se_E)
                nsc_all += nsc
                esc_all += esc
            scale_n[j] = self._scale(dn[j], self._dn_hist[j], zero_centered=False, noise_floor=fn_n)
            scale_E[j] = self._scale(dE[j], self._dE_hist[j], zero_centered=True, noise_floor=fn_E)
            if not fired and self._jump_fires(scale_n[j], share_n[j]):
                fired, culprit = True, f"n_{j}"
            if not fired and self._jump_fires(scale_E[j], share_E[j]):
                fired, culprit = True, f"E_{j}"
        fn_nj = fn_Ej = 0.0
        if stds is not None and se_n_all:
            # joint floor: species-summed increments add in quadrature (independent MC draws).
            fn_nj = sum(v * v for v in se_n_all) ** 0.5 / max(nsc_all, self.eps)
            fn_Ej = sum(v * v for v in se_E_all) ** 0.5 / max(esc_all, self.eps)
        scale_n_joint = self._scale(
            dn_joint, self._dn_hist_joint, zero_centered=False, noise_floor=fn_nj
        )
        scale_E_joint = self._scale(
            dE_joint, self._dE_hist_joint, zero_centered=True, noise_floor=fn_Ej
        )
        share_n_joint = self._share(torch.cat(contrib_n_all))
        share_E_joint = self._share(torch.cat(contrib_E_all))
        if not fired and self._jump_fires(scale_n_joint, share_n_joint):
            fired, culprit = True, "n_joint"
        if not fired and self._jump_fires(scale_E_joint, share_E_joint):
            fired, culprit = True, "E_joint"
        diag = {
            "scale_n": scale_n,
            "scale_E": scale_E,
            "share_n": share_n,
            "share_E": share_E,
            "scale_n_joint": scale_n_joint,
            "scale_E_joint": scale_E_joint,
            "share_n_joint": share_n_joint,
            "share_E_joint": share_E_joint,
            "fired": fired,
            "culprit": culprit,
        }
        return fired, culprit, diag

    def _jump_commit(self, dn, dE, dn_joint, dE_joint):
        # push this accepted step's deltas into the rolling history (never for a rejected step --
        # the reference must not include the outliers it's judged against).
        for j in range(len(self.particles)):
            self._dn_hist[j].append(dn[j])
            self._dE_hist[j].append(dE[j])
        self._dn_hist_joint.append(dn_joint)
        self._dE_hist_joint.append(dE_joint)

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
        # O(1/B) self-normalized ratio bias (delta method). Returns (a_full, bias estimate
        # mean-of-halves-minus-full, |a_h1 - a_h2|/2 as its SE).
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

        Two scopes: species-0 (flux_*/inj_*; exactly 0 for same-species elastic) and joint_* (numerator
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
            rec[f"flux_{c}"], rec[f"flux_{c}_se"], rec[f"flux_{c}_z"] = (
                F,
                se,
                (F / se if se > 0 else 0.0),
            )
            inj, ise = self._ratio_flux(h, (t - gm) / q, gm / q)  # applied integrator increment
            rec[f"inj_{c}"], rec[f"inj_{c}_se"] = inj, ise
        if self.scheme.needs_old_node and old_node is not None:  # multistep old-stage audit
            so = old_node[j].query(y).step_term.reshape(-1)
            for c, h in (("n", one), ("E", E)):
                oc, ose = self._ratio_flux(h, so / q, gm / q)
                rec[f"old_{c}"], rec[f"old_{c}_se"] = oc, ose
        # jackknife ratio-bias, reported as a RELATIVE bias (bias / |a_full|) so jack_n/jack_E are
        # both dimensionless O(fraction) like flux/inj/gn/pin (jack_E's a_full carries energy units
        # otherwise).
        a_n, jack, jse = self._jackknife_ratio(t / q, gm / q)  # eta-ratio jackknife bias (number)
        d_n = max(abs(a_n), self.eps)
        rec["jack_n"], rec["jack_n_se"] = jack / d_n, jse / d_n
        # same half-vs-full jackknife bias estimate as jack_n, mirrored for the energy ratio.
        a_E, jackE, jseE = self._jackknife_ratio(E * t / q, t / q)
        d_E = max(abs(a_E), self.eps)
        rec["jack_E"], rec["jack_E_se"] = jackE / d_E, jseE / d_E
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
            rec[f"joint_flux_{c}"], rec[f"joint_flux_{c}_se"], rec[f"joint_flux_{c}_z"] = (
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
            rec[f"shadow_{c}"], rec[f"shadow_{c}_se"] = F, se

    @staticmethod
    def _fold(info, key, reduce):
        # collapse a per-species optimizer-info list to one scalar; None if absent/empty
        vals = [v for v in (info.get(key) or []) if v is not None]
        return reduce(vals) if vals else None

    @staticmethod
    def _fold_madnis(diag_by_proc, key, reduce):
        # like _fold, but over bath.madnis_training_step's dict-of-dicts {repr(proc): diag_or_None};
        # filters both the per-proc None (no trainer / skipped batch) and per-key None (gd branch)
        vals = [
            d[key]
            for d in (diag_by_proc or {}).values()
            if d is not None and d.get(key) is not None
        ]
        return reduce(vals) if vals else None

    def _history_entry(
        self,
        info,
        val,
        used,
        snr,
        dn_iter,
        mse,
        gn_n=None,
        gn_E=None,
        pin_n=None,
        pin_E=None,
        madnis_diag=None,
    ):
        # one per-Picard-iteration record for stepping.pdf. gn_n/gn_E/pin_n/pin_E: species-0's
        # checkpoint deltas for this iteration (None when factor-out didn't run, e.g. the final
        # accepting/rejecting iteration). madnis_diag: bath.madnis_training_step()'s per-proc dict for
        # this iteration (None when madnis training is off), folded across procs below.
        mns = [v for v in (info.get("metric_norm_sq") or []) if v is not None]
        grad_norm = math.sqrt(float(sum(mns))) if mns and len(mns) == len(self.particles) else None
        return {
            "iter": used,
            "redchi2": val,
            "snr": snr,
            "dn_iter": dn_iter,
            "fres": mse,  # normalized fit residual (stepping.pdf per-iter curve)
            "loss": self._fold(info, "loss", lambda v: float(sum(v))),
            "grad_norm": grad_norm,
            "step_scale": self._fold(info, "step_scale", lambda v: float(sum(v) / len(v))),
            "sigma_min": self._fold(info, "sigma_min", lambda v: float(min(v))),
            "sigma_max": self._fold(info, "sigma_max", lambda v: float(max(v))),
            "rank": self._fold(info, "rank", lambda v: int(min(v))),
            "gn_n": gn_n,
            "gn_E": gn_E,
            "pin_n": pin_n,
            "pin_E": pin_E,
            "madnis_loss_pre": self._fold_madnis(
                madnis_diag, "loss_pre", lambda v: float(sum(v) / len(v))
            ),
            "madnis_loss_post": self._fold_madnis(
                madnis_diag, "loss_post", lambda v: float(sum(v) / len(v))
            ),
            "madnis_step_scale": self._fold_madnis(
                madnis_diag, "step_scale", lambda v: float(sum(v) / len(v))
            ),
            "madnis_rank": self._fold_madnis(madnis_diag, "rank", lambda v: int(min(v))),
        }

    # exit-flag/reason <-> int codes for the defensive cross-rank broadcast (no-op single-process)
    _FLAG_CODES = {None: 0, "noop": 1, "healthy": 2, "stall": 3, "cap": 4}
    _FLAG_BY_CODE = {v: k for k, v in _FLAG_CODES.items()}
    _REASON_CODES = {
        None: 0,
        "drift": 1,
        "n-conv": 2,
        "mc-floor": 3,
        "plateau": 4,
        "diverged": 5,
        "max-iters": 6,
        "jump": 7,
        "cfl": 8,
    }
    _REASON_BY_CODE = {v: k for k, v in _REASON_CODES.items()}

    def _sync_flag(self, flag, reason=None):
        # all ranks adopt the master's exit decision (flag AND reason) so the Picard loop breaks in
        # lockstep and every rank's telemetry agrees (the inputs are already identical via all-reduce,
        # but this guards against any rank-dependent drift)
        flag = self._FLAG_BY_CODE[broadcast_int(self._FLAG_CODES[flag])]
        reason = self._REASON_BY_CODE[broadcast_int(self._REASON_CODES[reason])]
        return flag, reason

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
        multistep schemes (BDF2). Returns {flag, reason, converged, iters, fres, sval, drift_z, err,
        cfl, dn, dE, budget_n, budget_E, node, solution_carry, history, telemetry, eta_diag,
        jump_diag}; converged when the inner Picard loop accepts (flag healthy/noop) and -- when an
        embedded estimate is available and tol is set -- the local error is within tolerance.
        `reason` names which criterion fired (drift | n-conv | mc-floor | plateau | diverged |
        max-iters | jump | cfl); `dn`/`dE` are this step's per-species relative moment deltas (exact
        quadrature, no MC); `budget_n`/`budget_E` are the closure residual dn - (gn_frac + pin_frac)
        (None when factor-out is off); the gn_*/pin_* checkpoint moments themselves live in
        `eta_diag` and per-iteration `history`. `jump_diag` carries the moment-jump gate's
        scale/share statistics per species + joint for n and E; `reason="jump"` when the gate fired
        and the guard is enabled."""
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
        # exact quadrature moments of the frozen previous solution (no MC) -- the dn/dE baseline
        n_old = [float(p.get_number_density().mean()) for p in self.particles]
        e_old = [float(p.get_energy_density().mean()) for p in self.particles]
        params_minus = [
            {n: t.detach().clone() for n, t in p.named_parameters()} for p in self.particles
        ]
        consts_minus = [
            tuple(c.reshape(-1)[0].detach() for c in p.natgrad_constants(rho_s))
            for p in self.particles
        ]
        if self._em_freeze is not None:  # capture the EM sector's committed old-endpoint state
            self._em_freeze(logx_minus, logx_new)
        # Picard iterations at logx_new
        for p in (*self.particles, *self._extra_particles):
            p.set_logx(logx_new)
        flag, reason, used, val, snr, sval, mse = None, None, 0, math.inf, 0.0, math.inf, math.inf
        best, bad, sval0 = (
            math.inf,
            0,
            None,
        )  # plateau tracker (best-so-far solve loss + stall counter)
        n_prev, n_conv, dn_iter = None, 0, None  # n-movement tracker (convergence + stepping.pdf)
        history = []
        # per-species sums over Picard iterations of this step's gn (true solve motion) / pin
        # (pin transmission) IS-moment deltas
        gn_n_sum = [0.0] * len(self.particles)
        gn_E_sum = [0.0] * len(self.particles)
        pin_n_sum = [0.0] * len(self.particles)
        pin_E_sum = [0.0] * len(self.particles)
        # pre-loop defaults for the post-loop FSAL/err reads (rebound each iteration below)
        ys, g_minuses, stds, errs, live_steps = [], [], [], [], []
        it = 0
        while True:
            if it >= self.max_iters:
                flag, reason = "cap", "max-iters"
                break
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
            pre_gn = []  # per-species (n, E) pre-GN IS-moment pair
            ess_list = []  # per-species effective sample size of the fit weights (diagnostic)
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
                w_j, g_pre_j, q_j = self._weights_and_pre_gn(p, rho_s, y_j)
                ess_list.append(self._ess_last)
                weights_list.append(w_j)
                stds.append(std)
                errs.append(err)
                g_minuses.append(g_minus)
                live_steps.append(live)
                if self._factor_out_on and getattr(getattr(p, "net", None), "learn_eta", False):
                    E_j = p.get_energy(y_j).reshape(-1)
                    pre_gn.append(
                        (float((g_pre_j / q_j).sum()), float((E_j * g_pre_j / q_j).sum()))
                    )
                else:
                    pre_gn.append(None)

            snr = self._snr(live_steps)  # per-sample median z (reported)
            # noop discriminant = the LARGER of the per-sample and batch-integrated drift significance,
            # so a small systematic net drift (sub-resolution per sample but real once integrated) is NOT
            # skipped. Computed BEFORE the EM solve so the coupling can be noop-gated.
            noop_z = max(snr, self._integrated_drift_z(live_steps))

            if self._em_update is not None:  # solve the shared T_EM at this iterate (neff)
                src = 0.0
                # A noop leaves the neutrino fit unmoved, so the EM sink must not draw coupling energy
                # the neutrino never absorbed: gate the sink (not the nu fit) to zero when flux_E is
                # pure MC noise. Never touches the neutrino update.
                if self._em_coupling and noop_z >= self.snr_min:
                    p0, y0 = self.particles[0], ys[0]
                    q0 = self._sampling_density(p0, y0)
                    E0 = p0.get_energy(y0).reshape(-1)
                    flux_E, _ = self._ratio_flux(
                        E0, live_steps[0].step_term / q0, g_minuses[0] / q0
                    )
                    src = flux_E * float(p0.get_energy_density().mean())
                has_old = self.scheme.needs_old_node and old_node is not None
                has_prev = self.scheme.needs_prev_solution and old_solution is not None
                coeffs = self.scheme.em_balance(
                    has_old=has_old, has_prev=has_prev, dlogx=dlogx, dlogx_prev=dlogx_prev
                )
                self._em_update(logx_minus, logx_new, coeffs, src, tol=self._em_tol)

            madnis_diag = (
                self.bath.madnis_training_step()
            )  # score-fit at the SAME state samples were drawn under

            val = self._reduced_chi2(rho_s, ys, g_targets, stds)  # reported; chi2_acc noop floor
            sval = self._solve_loss(rho_s, ys, g_targets, weights_list)  # smooth convergence metric
            mse = self._solve_loss_norm(
                rho_s, ys, g_targets, g_minuses, stds
            )  # reported (normalized)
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
            if noop_z < self.snr_min:  # neither per-sample nor integrated drift resolvable -> noop
                flag, reason = ("noop" if it == 0 else "healthy"), "drift"
            elif self.n_tol is not None and n_conv >= self.patience:
                # the abundance stopped moving between iterates -> converged in the physical observable
                # (robust to the per-sample redchi2/solve-loss noise that spuriously rejects good steps)
                flag, reason = "healthy", "n-conv"
            elif val <= self.chi2_acc:  # residual reached the MC noise floor -> converged
                flag, reason = ("noop" if it == 0 else "healthy"), "mc-floor"
            elif it >= 1 and mse > self.div_fres and sval > self.div_factor * sval0:
                # non-contractive -> dlogx too large. The fres floor (mse > div_fres) gates the
                # RELATIVE sval growth: a warm start already at the fixed point has sval0 at the
                # MC/machine floor, so noise trivially exceeds div_factor*sval0 -- but its residual is
                # below the noise scale (fres << 1), so it is a converged step, not divergence.
                flag, reason = "stall", "diverged"
            elif bad >= self.patience:
                # residual plateaued without reaching the MC floor: accept as the expressivity floor
                # (the model genuinely can't do better -- see div_factor above for the non-contractive
                # case, which rejects instead).
                flag, reason = "healthy", "plateau"
            else:
                flag, reason = None, None  # still descending: take a step

            flag, reason = self._sync_flag(flag, reason)  # multi-GPU: every rank agrees

            # The natural-gradient solve (Jacobian + eigh/SVD) runs on the master rank only; the workers
            # then receive the updated theta. apply=True only when stepping (flag None); an accepting
            # iteration (flag "healthy"/"noop") leaves theta at the converged fit. The batch carries the
            # factored-out coordinate directions (number/temperature deflation) in its 5th element.
            batch = self._eta_batch(rho_s, ys, g_targets, weights_list)
            apply_now = flag is None
            info = (
                (self.optimizer.step(lambda b=batch: b, apply=apply_now) or {})
                if is_master()
                else {}
            )
            # factor-out solve: exact 1-D pins after the shape GN (any applied step -- stepping or the
            # pure-commit final one), master-only; the broadcast below propagates both the GN update and
            # the corr/reweight shifts to workers.
            did_factor_out = apply_now and self._factor_out_on
            if apply_now and is_master():
                self._apply_eta_scale(rho_s, ys, g_targets, pre_gn=pre_gn)
            broadcast_module_(
                self.particles
            )  # propagate the master update + eta scale-solve to workers
            if self._factor_out_on:
                self._sync_factor_out_diag()  # sync pin_shift_n/E + this iteration's gn_*/pin_* to workers
            if did_factor_out:  # only iterations that actually ran factor-out have fresh gn_*/pin_*
                for j in range(len(self.particles)):
                    gn_n_sum[j] += self._gn_n[j]
                    gn_E_sum[j] += self._gn_E[j]
                    pin_n_sum[j] += self._pin_n[j]
                    pin_E_sum[j] += self._pin_E[j]
            history.append(
                self._history_entry(
                    info,
                    val,
                    used,
                    snr,
                    dn_iter,
                    mse,
                    self._gn_n[0] if did_factor_out else None,
                    self._gn_E[0] if did_factor_out else None,
                    self._pin_n[0] if did_factor_out else None,
                    self._pin_E[0] if did_factor_out else None,
                    madnis_diag,
                )
            )
            if flag is not None:  # accepted (noop/healthy) or rejected (stall): theta left in place
                break
            it += 1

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
        err = None
        accepted = flag in ("healthy", "noop")
        cfl = None
        dn = dE = dn_joint = dE_joint = None
        jump_fired_raw, jump_diag = False, None
        if ys:
            if flag == "cap":  # the terminal GN step moved theta past the snapshot this iteration
                # prepared at (cap applied on the prior iter, never re-prepared). Refresh prepare()
                # before any fit_quantity/get_*_density read below.
                for p in (*self.particles, *self._extra_particles):
                    p.prepare(rho_s)
            # Fisher-Rao step length: a low-noise scalar bounding the step three ways at once -- rejects
            # runaways (large jumps), caps accumulation creep in the stiff tail (keeps the relic plateau
            # flat), and still allows large steps where the solution is genuinely frozen (cfl ~ 0). A
            # generic n-free "big jump" bound. Cheap (no collision MC), so computed on every usable exit
            # (including a reject) as a diagnostic even when the guard is off.
            cfl = self._cfl_step(rho_s, ys, g_minuses, weights_list)
            n_new = [float(p.get_number_density().mean()) for p in self.particles]
            e_new = [float(p.get_energy_density().mean()) for p in self.particles]
            dn = [(a - b) / max(abs(b), self.eps) for a, b in zip(n_new, n_old, strict=True)]
            dE = [(a - b) / max(abs(b), self.eps) for a, b in zip(e_new, e_old, strict=True)]
            dn_joint = (sum(n_new) - sum(n_old)) / max(sum(abs(v) for v in n_old), self.eps)
            dE_joint = (sum(e_new) - sum(e_old)) / max(sum(abs(v) for v in e_old), self.eps)
            jump_fired_raw, _, jump_diag = self._jump_gate(
                ys, g_targets, g_minuses, dn, dE, dn_joint, dE_joint, stds=stds
            )
        # budget closure: dn/dE (exact quadrature) vs the accumulated gn+pin motion. gn_*_sum/pin_*_sum
        # are already dimensionless per-species fractions (relative IS-moment motion normalized in
        # _factor_out_solve), so the per-species frac IS the sum and dn == gn_frac + pin_frac + budget
        # by construction (the residual is the IS-transmission error). The joint (total) frac weights
        # each species' relative motion by its number/energy share, matching dn_joint's total convention.
        budget_n = budget_E = None
        gn_n_frac = gn_E_frac = pin_n_frac = pin_E_frac = None
        gn_n_joint = gn_E_joint = pin_n_joint = pin_E_joint = None
        if self._factor_out_on and ys:
            gn_n_frac, gn_E_frac = list(gn_n_sum), list(gn_E_sum)
            pin_n_frac, pin_E_frac = list(pin_n_sum), list(pin_E_sum)
            budget_n = [dn[j] - (gn_n_frac[j] + pin_n_frac[j]) for j in range(len(self.particles))]
            budget_E = [dE[j] - (gn_E_frac[j] + pin_E_frac[j]) for j in range(len(self.particles))]
            n_tot0 = sum(abs(v) for v in n_old) or self.eps
            e_tot0 = sum(abs(v) for v in e_old) or self.eps
            rng = range(len(self.particles))
            gn_n_joint = sum(abs(n_old[j]) * gn_n_sum[j] for j in rng) / n_tot0
            gn_E_joint = sum(abs(e_old[j]) * gn_E_sum[j] for j in rng) / e_tot0
            pin_n_joint = sum(abs(n_old[j]) * pin_n_sum[j] for j in rng) / n_tot0
            pin_E_joint = sum(abs(e_old[j]) * pin_E_sum[j] for j in rng) / e_tot0
        if accepted:
            err = self._fold_em_err(self._error_norm(errs, g_minuses, stds))
            # A noop (drift below MC resolution) is trivially accurate -- never reject it on a noisy err.
            if (
                flag != "noop" and self.tol is not None and err is not None
            ):  # accuracy floor (CN err)
                accepted = err <= self.tol
            # The guard applies even to a noop: in the deep stiff tail the per-sample SNR can dip below
            # snr_min on MC noise while the solution is genuinely still moving, so a "noop" with
            # cfl > cfl_guard is a misfire -> reject it (the march retries at a smaller dlogx).
            if self.cfl_guard is not None and cfl is not None and cfl > self.cfl_guard:
                accepted = False
                reason = "cfl"  # whatever criterion accepted the flag was not what killed it
            elif self._jump_guard_on and jump_fired_raw:
                accepted = False
                reason = "jump"
            if reason in ("cfl", "jump"):
                flag, reason = self._sync_flag(flag, reason)  # multi-GPU: every rank agrees
            if accepted:
                self._jump_commit(dn, dE, dn_joint, dE_joint)
        telem = (
            self._telemetry(rho_s, ys, live_steps, g_targets, g_minuses, old_node) if ys else None
        )
        eta_diag = (
            self._eta_telemetry(
                rho_s,
                ys,
                g_targets,
                gn_n_frac,
                gn_E_frac,
                pin_n_frac,
                pin_E_frac,
                gn_n_joint,
                gn_E_joint,
                pin_n_joint,
                pin_E_joint,
            )
            if ys
            else None
        )
        return {
            "flag": flag,
            "reason": reason,
            "converged": accepted,
            "iters": used,
            "fres": mse,  # normalized fit residual at exit (the reported stepping metric)
            "sval": sval,  # raw Fisher solve loss (internal plateau/divergence classifier)
            "drift_z": snr,
            "err": err,
            "cfl": cfl,
            "dn": dn,  # per-species relative moment deltas this step (exact quadrature, no MC)
            "dE": dE,
            "budget_n": budget_n,  # closure residual: dn - (gn_n_frac + pin_n_frac)
            "budget_E": budget_E,
            "ess": ess_list,  # per-species effective sample size of the exit iter (diagnostic)
            "node": node,
            "solution_carry": solution_carry,
            "history": history,
            "telemetry": telem,
            "eta_diag": eta_diag,
            "jump_diag": jump_diag,  # moment-jump gate scale/share statistics
        }

    def _run_step_explicit(self, logx_minus, logx_new, old_node=None, dlogx_prev=None):
        """Explicit one-collision/one-GN-step x-step (explicit_euler / ab2).

        The warm-start params at entry ARE the previous solution g_n, so the stage s(g_n, x_n) is
        computed once at logx_minus -- no functional_call, no Picard loop. The scheme builds a frozen
        target; a single natural-gradient fit (+ the closed-form eta block step) moves the network to it
        at logx_new. AB2 carries the fresh stage s_n forward as the next step's old node (FSAL). Returns
        the SAME result-dict shape run_step does (iters=1, one history entry), including jump_diag
        (the sampling density used for `share` is `qs`, the logx_minus density, matching
        `_weights_and_pre_gn`'s own q= convention for this path)."""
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
        # exact quadrature moments of g_n (no MC) -- the dn/dE baseline
        n_old = [float(p.get_number_density().mean()) for p in self.particles]
        e_old = [float(p.get_energy_density().mean()) for p in self.particles]
        if self._em_freeze is not None:  # capture the EM sector's committed old-endpoint state
            self._em_freeze(logx_minus, logx_new)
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

        # score-fit the flow while particles are still at logx_minus -- the SAME state samples were
        # drawn under (get_madnis_score reads the live particle maps, which set_logx below would move).
        madnis_diag = self.bath.madnis_training_step()

        # Fit at logx_new: weights use the live Fisher factor g here but the sampling density q from
        # logx_minus (see _weights); the warm-start params are still g_n (unmoved).
        for p in (*self.particles, *self._extra_particles):
            p.set_logx(logx_new)
            p.prepare(rho_s)
        # noop discriminant = the LARGER of the per-sample and batch-integrated drift significance of the
        # stage (mirrors the implicit fast path). Computed BEFORE the EM solve so the coupling can be
        # noop-gated. Below resolution -> the warm-started net is already correct.
        snr = self._snr(stages)
        noop_z = max(snr, self._integrated_drift_z(stages))
        if self._em_update is not None:  # solve the shared T_EM from the frozen stage (neff)
            src = 0.0
            # A noop leaves the neutrino fit unmoved, so the EM sink must not draw coupling energy the
            # neutrino never absorbed: gate the sink (not the nu fit) to zero when flux_E is pure MC
            # noise. Never touches the neutrino update.
            if self._em_coupling and noop_z >= self.snr_min:
                p0 = self.particles[0]
                # NOTE: E0 is read after set_logx(logx_new) above -- exact only because the neutrino is
                # massless (E == |y|, x-independent). A massive marched species would need E0 at the
                # stage endpoint the explicit scheme evaluates the source at (logx_minus).
                E0 = p0.get_energy(ys[0]).reshape(-1)
                flux_E, _ = self._ratio_flux(E0, stages[0].step_term / qs[0], g_minuses[0] / qs[0])
                src = flux_E * float(p0.get_energy_density().mean())
            coeffs = self.scheme.em_balance(
                has_old=self.scheme.needs_old_node and old_node is not None,
                has_prev=False,  # explicit schemes carry no previous solution
                dlogx=dlogx,
                dlogx_prev=dlogx_prev,
            )
            self._em_update(logx_minus, logx_new, coeffs, src, tol=self._em_tol)
        weights_list, pre_gn, ess_list = [], [], []
        for j, p in enumerate(self.particles):
            w_j, g_pre_j, q_j = self._weights_and_pre_gn(p, rho_s, ys[j], q=qs[j])
            ess_list.append(self._ess_last)
            weights_list.append(w_j)
            if self._factor_out_on and getattr(getattr(p, "net", None), "learn_eta", False):
                E_j = p.get_energy(ys[j]).reshape(-1)
                pre_gn.append((float((g_pre_j / q_j).sum()), float((E_j * g_pre_j / q_j).sum())))
            else:
                pre_gn.append(None)

        # noop gate (drift significance computed above, before the EM solve).
        noop = noop_z < self.snr_min
        flag, reason = self._sync_flag("noop" if noop else "healthy", "drift" if noop else None)

        # exactly ONE GN shape step + the factor-out solve, master-only (skipped entirely on a noop)
        info = {}
        gn_n_sum = [0.0] * len(self.particles)
        gn_E_sum = [0.0] * len(self.particles)
        pin_n_sum = [0.0] * len(self.particles)
        pin_E_sum = [0.0] * len(self.particles)
        if flag != "noop":
            # the single committed GN step
            batch = self._eta_batch(rho_s, ys, g_targets, weights_list)
            info = (self.optimizer.step(lambda b=batch: b, apply=True) or {}) if is_master() else {}
            if is_master():
                self._apply_eta_scale(rho_s, ys, g_targets, pre_gn=pre_gn)
            broadcast_module_(self.particles)  # propagate the master update + factor-out shifts
            if self._factor_out_on:
                self._sync_factor_out_diag()  # sync pin_shift_n/E + this step's gn_*/pin_* to workers
                gn_n_sum, gn_E_sum, pin_n_sum, pin_E_sum = (
                    list(self._gn_n),
                    list(self._gn_E),
                    list(self._pin_n),
                    list(self._pin_E),
                )
            for p in (
                *self.particles,
                *self._extra_particles,
            ):  # refresh prepare() at the fitted params
                p.prepare(rho_s)

        # exact quadrature moments at the terminal state (unmoved params on a noop, fitted otherwise)
        n_new = [float(p.get_number_density().mean()) for p in self.particles]
        e_new = [float(p.get_energy_density().mean()) for p in self.particles]
        dn = [(a - b) / max(abs(b), self.eps) for a, b in zip(n_new, n_old, strict=True)]
        dE = [(a - b) / max(abs(b), self.eps) for a, b in zip(e_new, e_old, strict=True)]
        dn_joint = (sum(n_new) - sum(n_old)) / max(sum(abs(v) for v in n_old), self.eps)
        dE_joint = (sum(e_new) - sum(e_old)) / max(sum(abs(v) for v in e_old), self.eps)
        # qs (logx_minus sampling density) -- the correct density for this path, matching
        # _weights_and_pre_gn's own q=qs[j] convention; NOT a fresh recompute at the post-fit state.
        jump_fired_raw, _, jump_diag = self._jump_gate(
            ys, g_targets, g_minuses, dn, dE, dn_joint, dE_joint, qs=qs, stds=stds
        )

        # budget closure (see run_step for the full design note)
        budget_n = budget_E = None
        gn_n_frac = gn_E_frac = pin_n_frac = pin_E_frac = None
        gn_n_joint = gn_E_joint = pin_n_joint = pin_E_joint = None
        if self._factor_out_on:
            gn_n_frac, gn_E_frac = list(gn_n_sum), list(gn_E_sum)
            pin_n_frac, pin_E_frac = list(pin_n_sum), list(pin_E_sum)
            budget_n = [dn[j] - (gn_n_frac[j] + pin_n_frac[j]) for j in range(len(self.particles))]
            budget_E = [dE[j] - (gn_E_frac[j] + pin_E_frac[j]) for j in range(len(self.particles))]
            n_tot0 = sum(abs(v) for v in n_old) or self.eps
            e_tot0 = sum(abs(v) for v in e_old) or self.eps
            rng = range(len(self.particles))
            gn_n_joint = sum(abs(n_old[j]) * gn_n_sum[j] for j in rng) / n_tot0
            gn_E_joint = sum(abs(e_old[j]) * gn_E_sum[j] for j in rng) / e_tot0
            pin_n_joint = sum(abs(n_old[j]) * pin_n_sum[j] for j in rng) / n_tot0
            pin_E_joint = sum(abs(e_old[j]) * pin_E_sum[j] for j in rng) / e_tot0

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
        err = self._fold_em_err(self._error_norm(errs, g_minuses, stds))  # + EM local error (neff)
        cfl = self._cfl_step(rho_s, ys, g_minuses, weights_list, p_hats)  # Fisher-Rao step length

        # Acceptance mirrors the implicit post-loop: accept the flag, then (pi only) the err gate -- never
        # on a noop -- and the cfl guard (applies even to a noop, catching a mis-fired below-resolution step).
        accepted = flag in ("healthy", "noop")
        if flag != "noop" and self.tol is not None and err is not None:
            accepted = err <= self.tol
        if self.cfl_guard is not None and cfl > self.cfl_guard:
            accepted = False
            reason = "cfl"  # whatever criterion accepted the flag was not what killed it
        elif self._jump_guard_on and jump_fired_raw:
            accepted = False
            reason = "jump"
        if reason in ("cfl", "jump"):
            flag, reason = self._sync_flag(flag, reason)
        if accepted:
            self._jump_commit(dn, dE, dn_joint, dE_joint)

        # FSAL: the fresh stage s_n becomes next step's old node s_{n-1} (built even on a noop -- the
        # stage exists). Explicit schemes keep no previous-solution carry.
        node = (
            [NodeCollision(ys[j], stages[j].step_term, stages[j].std) for j in range(len(ys))]
            if self.scheme.needs_old_node
            else None
        )
        history = [
            self._history_entry(
                info,
                val,
                1,
                snr,
                None,
                mse,
                gn_n_sum[0] if flag != "noop" else None,
                gn_E_sum[0] if flag != "noop" else None,
                pin_n_sum[0] if flag != "noop" else None,
                pin_E_sum[0] if flag != "noop" else None,
                madnis_diag,
            )
        ]
        telem = self._telemetry(rho_s, ys, stages, g_targets, g_minuses, old_node)
        eta_diag = self._eta_telemetry(
            rho_s,
            ys,
            g_targets,
            gn_n_frac,
            gn_E_frac,
            pin_n_frac,
            pin_E_frac,
            gn_n_joint,
            gn_E_joint,
            pin_n_joint,
            pin_E_joint,
        )
        return {
            "flag": flag,
            "reason": reason,
            "converged": accepted,
            "iters": 1,
            "fres": mse,
            "sval": sval,
            "drift_z": snr,
            "err": err,
            "cfl": cfl,
            "dn": dn,
            "dE": dE,
            "budget_n": budget_n,
            "budget_E": budget_E,
            "ess": ess_list,  # per-species effective sample size (diagnostic)
            "node": node,
            "solution_carry": None,
            "history": history,
            "telemetry": telem,
            "eta_diag": eta_diag,
            "jump_diag": jump_diag,
        }
