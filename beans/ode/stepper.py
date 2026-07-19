"""Implicit x-step solved by a Picard loop of natural-gradient iterations.

The collision is re-evaluated at the live iterate each Picard pass; the integrator scheme
(implicit Euler / Crank-Nicolson) sets how the live + frozen-old-node terms assemble the target.
Couples N species jointly (shared Hubble + each leg's f); a single particle is treated as N=1.

Explicit schemes (explicit_euler / ab2) instead take `_run_step_explicit`: one collision integral
and one GN fit to a frozen target built from the previous solution, no Picard loop.

Each Picard iteration is classified on a robust reduced chi^2 (see `_reduced_chi2`) into one of
four exit flags: `noop` (already at the MC floor), `healthy` (reached the floor or plateaued),
`stall` (grew past `div_factor` with residual still above noise -> reject, non-contractive),
`cap` (hit `max_iters` -> reject). In freeze-out the mixture can't fit the collision to full MC
precision, so the solve plateaus above the noise floor rather than reaching chi2_acc; that plateau
is accepted. SNR is an advisory drift-below-resolution hint, not an acceptance gate."""

import logging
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

from ..bath import CollisionStepTerm
from ..particle import G_MEASURE_POWERS
from ..stratified import sample_stratified
from .nodes import FrozenSolution, NodeCollision

LOGGER = logging.getLogger(__name__)

# Below this fraction of the outer batch, the Fisher-Rao GN weights are single-draw-dominated: the
# IS collision-flux estimator is effectively one sample, so a heavy-tailed outer draw can bias a
# committed step. Advisory only -- raise batchsize to fix it.
_ESS_WARN_FRAC = 0.1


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
        accumulate_nsamples=1,
        accumulate_batchsize=1,
        n_tol=None,
        chi2_acc=1.2,
        eta_plateau=0.05,
        patience=3,
        div_factor=5.0,
        div_fres=1.0,
        snr_min=1.0,
        weight_rel_floor=1e-4,
        pin_number=True,
        pin_energy=True,
        tol=None,
        atol=1e-6,
        rtol=1e-3,
        c_mc=1.0,
        cfl_guard=None,
        telemetry=False,
        telemetry_stride=0,
        stratified=False,
        use_patankar=True,
        hk_freeze=None,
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
        # use_patankar: semi-implicit (Patankar) rearrangement using the collision's own-leg rate
        # kappa -- same fixed point as plain Picard but contractive at any h*kappa. See schemes.py.
        self.use_patankar = use_patankar
        # hk_freeze: species with stiffness h*kappa above this are held out of the shape GN (mixture
        # can't represent local equilibrium) while (T, mu) pins stay live. None -> off.
        self.hk_freeze = hk_freeze
        self.rho0 = rho0  # (1, num_rho) single control point
        self.batchsize = batchsize  # Ns outer samples
        self.nsamples = nsamples  # inner MC samples for the collision integral
        self.accumulate_nsamples = (
            accumulate_nsamples  # inner-MC chunks averaged per collision (noise/sqrt)
        )
        # accumulate_batchsize: independent outer batches drawn per step and concatenated into one GN
        # solve (effective outer batch = batchsize*accumulate_batchsize), an unbiased variance reducer
        # at fixed inner-MC memory. Prefer raising batchsize directly; use this when the fit/GN step
        # itself is the memory bottleneck. 1 = single-draw path.
        self._accumulate_batchsize = max(1, int(accumulate_batchsize))
        self._ess_warned = (
            False  # rate-limit the low-ESS "raise batchsize" advisory to once per march
        )
        # n_tol: convergence on the physical abundance n (an integral, so well-determined even when
        # the per-sample shape residual stays noisy). Accept once |dn|/n < n_tol for `patience` iters.
        # None -> off (shape-based exit only).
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
        # pin_number / pin_energy: Schur-deflate n and/or <E> from the shape GN (see _pin_dirs) and
        # resolve each by an exact 1-D solve at the post-step state (see _pin_solve), instead of
        # letting a naive joint fit distort these weak, near-degenerate directions. Both on -> rank-2
        # deflation, jointly solved for fermions via Pauli blocking (_energy_shift_root).
        self._do_number = pin_number
        self._do_energy = pin_energy
        self._pin_on = pin_number or pin_energy

        # embedded-error acceptance (CN); tol=None -> accept on the exit flag alone (Euler/fixed/adaptive)
        self.tol = tol
        self.atol = atol
        self.rtol = rtol
        self.c_mc = c_mc  # noise-interlock factor on the L-inf scale
        # CFL guard: reject a step whose Fisher-Rao length (relative move of the fitted g=y^2 f in the
        # solver's own metric) exceeds this (None -> off). See _cfl_step.
        self.cfl_guard = cfl_guard
        # conservation telemetry: per-step invariant-flux probes returned in the result dict (None when
        # off). telemetry_stride>0 additionally runs strided extra-eval probes (Richardson inner-MC
        # bias, fresh-batch shadow) every that-many telemetry calls.
        self.telemetry = telemetry
        self.telemetry_stride = telemetry_stride
        self._telem_step = 0
        # The outer-batch importance density follows each particle's own g_measure (eta draws
        # q propto y^2 f; number/energy draw the matching E^(p-1)-tilted q_power), so the IS-moment
        # estimate is unbiased with machine-zero variance at the fitted moment.
        # stratified: draw the outer batch by exact stratified inverse-CDF (beans.stratified) instead
        # of iid, same density but lower variance at equal B; falls back to iid without a stratified_law().
        self._stratified = stratified
        # per-species pin diagnostics (applied corr scale shift, energy-reweight b, skip flag),
        # refreshed by _pin_solve each stepping iteration; read by _eta_telemetry per step.
        self._eta_dcorr = [0.0] * len(self.particles)
        self._eta_dbeta = [0.0] * len(self.particles)
        self._eta_skipped = [False] * len(self.particles)
        # per-species IS-moment deltas of the current/last Picard iteration: gn = post-GN - pre-GN
        # (true solve motion), pin = post-pin - post-GN (pin transmission). Set by _pin_solve.
        self._gn_n = [0.0] * len(self.particles)
        self._gn_E = [0.0] * len(self.particles)
        self._pin_n = [0.0] * len(self.particles)
        self._pin_E = [0.0] * len(self.particles)

        self.eps = self.particles[0].eps
        self.n_params = sum(
            p.numel() for part in self.particles for p in part.parameters() if p.requires_grad
        )

        # un-marched equilibrium partners (e.g. neff photon): enter the collision + shared Hubble, so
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

    def _resolve_measure(self, particle):
        # the OUTER measure is the particle's own g_measure (toy doubles without one default to "number")
        return getattr(particle, "g_measure", "number")

    @torch.no_grad()
    def _draw_outer(self, particle, nsamples):
        # one outer momentum batch per species slot, from the resolved measure. Both paths are pure
        # functions of the live state, so _sampling_density recomputes the matching density -- no
        # draw-time log_q threading needed. sample_stratified dispatches on measure itself and falls
        # back to plain iid when the particle declares no stratified_law (e.g. EMParticle).
        measure = self._resolve_measure(particle)
        if self._stratified:
            return sample_stratified(particle, nsamples, measure=measure)[0]
        power = G_MEASURE_POWERS[measure]
        if power == 0:
            return particle.sample(nsamples)[0]
        return particle.sample_outer(nsamples, power=power)[0]

    @torch.no_grad()
    def _sampling_density(self, particle, y):
        # q: sampling density per outer point (the density y were DRAWN from). get_log_prob pairs a
        # 1-D y diagonally (each y_i at its own control point). Under a power-tilted measure
        # (q_power propto y^2 E^(power-1) f), outer_log_prob applies the exact E^power/<E^power> factor.
        power = G_MEASURE_POWERS[self._resolve_measure(particle)]
        lp = particle.get_log_prob(y) if power == 0 else particle.outer_log_prob(y, power=power)
        return lp.reshape(-1).exp().detach()

    @torch.no_grad()
    def _fisher_weight(self, m):
        # Fisher-Rao GN weight w = 1/(q*g), shared by the shape GN and the pins: the eta-channel
        # stationarity sum_i w_i g_i r_i = 0 reads sum_i r_i/q_i = 0, the unbiased IS-moment match.
        # ess is a logged robustness diagnostic (effective sample size), not an applied correction.
        w = 1.0 / m.clamp(min=self.eps)
        sw = w.sum()
        ess = float(sw * sw / (w * w).sum().clamp(min=self.eps))
        return w, ess

    def _warn_low_ess(self, ess_list):
        # Advisory (rate-limited to once per march): when the effective sample size of the fit weights
        # collapses far below the outer batch, the collision-flux IS estimator is single-draw-dominated
        # and a heavy-tailed draw can bias a committed step. The unbiased cure is more outer samples.
        if self._ess_warned or not ess_list:
            return
        batch = self.batchsize * self._accumulate_batchsize
        min_ess = min(ess_list)
        if min_ess < _ESS_WARN_FRAC * batch:
            self._ess_warned = True
            LOGGER.warning(
                "Low collision-flux ESS: min ess=%.1f over %d outer samples (%.1f%%). The IS "
                "estimator is single-draw-dominated; increase training.batchsize to reduce per-step "
                "variance (this is the unbiased fix for a seed-fragile moment/energy leak).",
                min_ess,
                batch,
                100.0 * min_ess / max(batch, 1),
            )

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
        # The eta-channel stationarity sum_i w_i g_i r_i = 0 then reads sum_i r_i/q_i = 0, so the
        # converged fit matches the model's IS-number to the target's IS-number exactly (dn flows
        # through the flux channel only, not the shape step).
        # q: sampling density y was drawn from. None -> read it at the live prepared state (implicit
        # path). The explicit path draws y at logx_minus but weights at logx_new, so it precomputes q
        # at logx_minus and passes it in; using the live q would bias the metric estimate.
        return self._weights_and_pre_gn(particle, rho_s, y, q)[0]

    # median of a chi^2_1 variable: normalizes the robust reduced chi^2 to ~1 at the MC noise floor
    _CHI2_1_MEDIAN = 0.454936
    # convergence tol for a noise-free species (std ~ 0): with no MC floor to stop at, a per-step
    # residual of only rtol is one-signed and accumulates over the march. Tight enough that the
    # accumulated bias stays below the MC/EoS floor; the GN reaches it in a few iterations.
    _NOISEFREE_RTOL = 1e-8
    _BLOWUP_LOGCAP = (
        2.0  # |log(moment_new/moment_old)| beyond this (~7x in one step) = a blown state
    )

    @torch.no_grad()
    def _z2(self, particle, rho_s, y_s, g_target, std, p_hat=None):
        # per-sample standardized squared residuals; std floored as in _weights
        r = (particle.fit_quantity(rho_s, y_s) if p_hat is None else p_hat) - g_target
        floor = self.weight_rel_floor * std.max().clamp(min=self.eps)
        z = r / std.clamp(min=floor)
        return z * z  # (Ns,)

    def _reduced_chi2_by_species(self, rho_s, ys, g_targets, stds, p_hats=None):
        # per-species robust reduced chi^2 = median per-sample z^2 / median(chi^2_1). A noise-free
        # species (std ~ 0, e.g. the EM sector) has no MC floor to divide by: judge convergence by the
        # fit residual against the noise-free tol scale sc = atol + rtol|g| instead.
        out = []
        for j, p in enumerate(self.particles):
            if float(stds[j].reshape(-1).abs().max()) <= self.eps:
                p_hat = (p.fit_quantity(rho_s, ys[j]) if p_hats is None else p_hats[j]).reshape(-1)
                r = p_hat - g_targets[j].reshape(-1)
                sc = self.atol + self._NOISEFREE_RTOL * g_targets[j].reshape(-1).abs()
                out.append(float(((r / sc.clamp(min=self.eps)) ** 2).mean()))
                continue
            z2 = self._z2(
                p, rho_s, ys[j], g_targets[j], stds[j], None if p_hats is None else p_hats[j]
            )
            out.append(float(z2.median()) / self._CHI2_1_MEDIAN)
        return out

    def _reduced_chi2(self, rho_s, ys, g_targets, stds, p_hats=None, live_idx=None):
        # worst-species reduced chi^2 over the LIVE (non-frozen) species: the joint mc-floor exit requires
        # EVERY live species at its floor. live_idx None -> all species (unfrozen default).
        by = self._reduced_chi2_by_species(rho_s, ys, g_targets, stds, p_hats)
        idx = range(len(by)) if live_idx is None else live_idx
        vals = [by[j] for j in idx]
        return max(vals) if vals else 0.0

    @torch.no_grad()
    def _solve_loss(self, rho_s, ys, g_targets, weights, p_hats=None, live_idx=None):
        # Smooth convergence metric: the fisher-weighted mean squared residual Sum w_i r_i^2, exactly
        # the optimizer's own objective. Unlike redchi2 (noisy at the expressivity-limited tail) it
        # descends smoothly and flattens at the fixed point, giving a reliable plateau/divergence signal.
        # Worst-species over the live species so the slowest horse sets the pace. live_idx None -> all.
        idx = range(len(self.particles)) if live_idx is None else live_idx
        worst = 0.0
        for j in idx:
            p = self.particles[j]
            p_hat = p.fit_quantity(rho_s, ys[j]) if p_hats is None else p_hats[j]
            r = p_hat - g_targets[j]
            worst = max(worst, float((r * r * weights[j]).sum()) / max(r.numel(), 1))
        return worst

    @torch.no_grad()
    def _solve_loss_norm(self, rho_s, ys, g_targets, g_minuses, stds, p_hats=None, live_idx=None):
        # Reported stepping metric `fres`: the fit residual in err's noise scale, mean((r/sc)^2) with
        # r = fit - target, sc = atol + rtol*|g| + c_mc*sigma. Dimensionless and comparable across x;
        # <1 the fit beats the local noise/tol scale, >1 the pointwise fit is expressivity-limited
        # (though the integral n can still conserve). live_idx None -> all species.
        idx = range(len(self.particles)) if live_idx is None else live_idx
        worst = 0.0
        for j in idx:
            p_hat = self.particles[j].fit_quantity(rho_s, ys[j]) if p_hats is None else p_hats[j]
            r = p_hat.reshape(-1) - g_targets[j].reshape(-1)
            sc = (
                self.atol
                + self.rtol * g_minuses[j].reshape(-1).abs()
                + self.c_mc * stds[j].reshape(-1)
            )
            worst = max(worst, float(((r / sc) ** 2).sum()) / max(r.numel(), 1))
        return worst

    @torch.no_grad()
    def _pin_dirs(self, p, rho_s, y):
        """W-metric directions passed to the GN solver for Schur deflation of the pinned
        coordinates, evaluated at the current (pre-step) iterate. One column per enabled coordinate:
          number      -> dg/dcorr = g (boson), g*(1-f) (fermion)
          energy      -> dg/db = z*g (boson), z*g*(1-f) (fermion); z = (E-m)/T, the reweight direction.
            The fermion column's z-independent piece lies in the number column's span, so z*g*(1-f) is
            an adequate deflation direction (the exact 1-D solve owns the moment either way).
        Deflating these near-degenerate shape-Jacobian directions from the joint GN lets the exact 1-D
        post-step solve own the moment. None when the particle has no eta channel or nothing is
        pinned. Returns (Ns, k)."""
        if not getattr(getattr(p, "net", None), "learn_eta", False):
            return None
        y = y.reshape(-1)
        g = p.fit_quantity(rho_s, y).reshape(-1).detach()
        boson = getattr(p, "is_boson", False)
        # f_from_g (not g/y^2) so the fermion occupation reads correctly at any g_measure; == g/y^2
        # bit-identical at the default g_measure="number" (g_weight(y)==y^2 there).
        one_f = None if boson else 1.0 - p.f_from_g(g, y).clamp(0.0, 1.0)
        cols = []
        if self._do_number:
            cols.append(g if boson else g * one_f)
        if self._do_energy:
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
    def _to_number_units(self, p, y, g):
        # boundary-convert a NATIVE g_measure quantity (g_p = y^2*E^(p-1)*f) to NUMBER units
        # (g_n = g_p*E^(1-p)), so the pin/telemetry moment sums (sum(g/q)==n, sum(E*g/q)==e) stay
        # correct at any g_measure -- the number pin must pin the PHYSICAL n, not whatever p fits.
        # p=1 (default) is an exact no-op.
        e_power = getattr(p, "e_power", 1)
        if e_power == 1:
            return g
        E = p.get_energy(y.reshape(-1)).reshape(-1).clamp(min=self.eps)
        return g * E ** (1 - e_power)

    @torch.no_grad()
    def _pin_solve(self, rho_s, ys, g_targets, pre_gn=None, frozen=None):
        """Exact post-step solve for the pinned coordinate(s) (Schur-deflation partner of the shape
        GN), at the post-GN state with fresh Fisher weights. Energy first (exp(-b*E) reweight, pins
        <E>), then number (corr scale). Boson: the two decouple exactly. Fermion: coupled through
        Pauli blocking, but both are affine shifts of logit f, so the energy root nests the number
        solve (_energy_shift_root) and stays jointly exact in one pass.

        `pre_gn`: per-species (n, E) IS-moment pair before this GN step, the same-batch baseline for
        self._gn_n/_gn_E (post-GN - pre-GN) and self._pin_n/_pin_E (post-pin - post-GN), reported as
        dimensionless fractions of that baseline."""
        for j, p in enumerate(self.particles):
            self._eta_dcorr[j], self._eta_dbeta[j], self._eta_skipped[j] = 0.0, 0.0, False
            self._gn_n[j] = self._gn_E[j] = self._pin_n[j] = self._pin_E[j] = 0.0
            if frozen is not None and frozen[j]:  # held species: no pins on unmoved params
                continue
            if not getattr(getattr(p, "net", None), "learn_eta", False):
                continue
            y = ys[j].reshape(-1)
            t = self._to_number_units(p, y, g_targets[j].reshape(-1))
            q = self._sampling_density(p, y)
            E = p.get_energy(y).reshape(-1)
            g = self._to_number_units(
                p, y, p.fit_quantity(rho_s, y).reshape(-1).detach()
            )  # post-GN, pre-pin, NUMBER units
            post_gn_n, post_gn_E = float((g / q).sum()), float((E * g / q).sum())
            # Divide by the same-batch pre-GN IS baseline so the raw sums' Ns/2pi^2/dofs/eta
            # conventions cancel and gn_*/pin_* become fractions comparable to dn/dE, telescoping to
            # (post_pin - pre)/pre.
            base = pre_gn[j] if (pre_gn is not None and pre_gn[j] is not None) else (None, None)
            base_n = base[0] if base[0] is not None and abs(base[0]) > self.eps else None
            base_E = base[1] if base[1] is not None and abs(base[1]) > self.eps else None
            if base_n is not None:
                self._gn_n[j] = (post_gn_n - base[0]) / base_n
            if base_E is not None:
                self._gn_E[j] = (post_gn_E - base[1]) / base_E
            boson = getattr(p, "is_boson", False)
            pinned = self._do_energy or self._do_number
            if self._do_energy:
                g = self._pin_energy(p, rho_s, y, g, t, q, j)  # reshapes + re-evals g
            if self._do_number:
                self._pin_number(p, y, g, t, q, j, boson)
            if pinned:
                g_post = self._to_number_units(
                    p, y, p.fit_quantity(rho_s, y).reshape(-1).detach()
                )  # definitive post-pin re-eval, NUMBER units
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
    def _pin_energy(self, p, rho_s, y, g, t, q, j):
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
            g = self._to_number_units(
                p, y, p.fit_quantity(rho_s, y).reshape(-1).detach()
            )  # re-eval at the reweighted shape (new Z), NUMBER units
        return g

    @torch.no_grad()
    def _energy_shift_root(self, rho_s, y, E, g, inv_q, Ebar_t, p, t=None, bmax=2.0, iters=40):
        """Safeguarded root of h(b) = <E>_model(b) - Ebar_t, b the energy reweight fed to
        apply_energy_shift. Boson: <E>_model(b) = sum(E e^{-b z} g/q)/sum(e^{-b z} g/q), z = (E-m)/T,
        monotone decreasing in b (h'(0) = -var0). Fermion with `t` given (number pin also on): each h
        evaluation runs the exact number solve on the reweight response first, so the root is the
        joint (n, <E>) pin, still monotone and uniquely solvable by bisection. Fermion without `t`:
        raw response mean, same bracket bisection with a finite-difference Newton fallback.
        Returns None with no leverage (energy variance/response ~0 -> degenerate spectrum)."""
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

    def _eta_batch(self, rho_s, ys, g_targets, weights_list, qs_list):
        """Per-species GN batch items, extended (when pin is on) with the (Ns, k) directions of
        the pinned coordinates Schur-eliminated from the shape solve (5th element; both bools
        off -> None). The 7th element is a fresh-Fisher-weight closure w_fn(g) = 1/(q*g): the line
        search re-evaluates it at each backtracking candidate instead of the `weights` frozen at the
        pre-step state, fixing the stale-weight bias during a fast transient (q is theta-independent
        within the iteration, so this is free). The 6th element (w_grad) is unused here."""
        deflate = (
            [self._pin_dirs(p, rho_s, ys[j]) for j, p in enumerate(self.particles)]
            if self._pin_on
            else [None] * len(self.particles)
        )

        def w_fn(q):
            return lambda g_: 1.0 / (q * g_).clamp(min=self.eps)

        return [
            (
                rho_s,
                ys[j],
                g_targets[j].detach(),
                weights_list[j],
                deflate[j],
                None,
                w_fn(qs_list[j]),
            )
            for j in range(len(self.particles))
        ]

    @torch.no_grad()
    def _apply_eta_scale(self, rho_s, ys, g_targets, pre_gn=None, frozen=None):
        # Master-only post-shape-step: the exact 1-D pin solve, always run (even with both pins
        # off) so the gn/pin checkpoint telemetry -- the pins-off "shadow pin" diagnostics -- stays
        # fresh (with both pins off, _pin_solve only records the checkpoint, never mutates theta).
        # Callers gate on flag/is_master. Frozen species are skipped (held params).
        self._pin_solve(rho_s, ys, g_targets, pre_gn, frozen=frozen)

    def _sync_pin_diag(self):
        """Broadcast the master-only-computed per-species pin diagnostics (pin shift/reweight +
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
        """Per-step pin diagnostics at the accepted state (primary species). Reports the applied
        corr shift (pin_shift_n) and energy-reweight b (pin_shift_E) and skip flag, the fraction of the
        fit residual lying in the number/energy direction u in the W-metric (res_frac = cos angle; large
        -> the shape solve left number/energy on the table), the RELATIVE number/energy moments of the
        post-fit residual (t - g)/g -- the "shadow pin" magnitude even when the pins are off -- and the
        checkpoint-decomposition moment deltas (gn_*/pin_*, per species + totals-joint). Computed
        whenever the species has an eta channel, independent of pin_number/pin_energy."""
        j, p = 0, self.particles[0]
        if not getattr(getattr(p, "net", None), "learn_eta", False):
            return None
        y = ys[j].reshape(-1)
        g_native = p.fit_quantity(rho_s, y).reshape(-1).detach()
        q = self._sampling_density(p, y)
        w = self._fresh_fisher(q, g_native)  # NATIVE Fisher weight (stays pure at any g_measure)
        # NUMBER-units g/t for the pin-moment diagnostics (p=1 default: exact no-op; at p!=1 the
        # res_frac/res_n/res_E numbers are diagnostic-only since w stays native while u/r are number-units).
        g = self._to_number_units(p, y, g_native)
        t = self._to_number_units(p, y, g_targets[j].reshape(-1))
        boson = getattr(p, "is_boson", False)
        one_f = None if boson else 1.0 - (g / y**2).clamp(0.0, 1.0)
        u_n = g if boson else g * one_f
        E = p.get_energy(y).reshape(-1)
        z = (E - float(p.mass.reshape(-1)[0])) / p.temperature
        u_E = z * g if boson else z * g * one_f
        r = t - g
        rr = float((w * r * r).sum())
        uu_n = float((w * u_n * u_n).sum())
        res_frac = float((w * u_n * r).sum()) / math.sqrt(max(uu_n, self.eps) * max(rr, self.eps))
        uu_E = float((w * u_E * u_E).sum())
        res_frac_E = float((w * u_E * r).sum()) / math.sqrt(max(uu_E, self.eps) * max(rr, self.eps))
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
            "pin_shift_E": self._eta_dbeta[j],  # applied energy reweight b (pin_energy; 0 else)
            "skipped": self._eta_skipped[j],
            "pin_frac": res_frac,  # residual overlap with the number direction (W-metric cosine)
            "pin_frac_E": res_frac_E,  # residual overlap with the energy direction (W-metric cosine)
            "res_n": float(((t - g) / q).sum()) / max(abs(gn), self.eps),  # rel. number residual
            "res_E": float((E * (t - g) / q).sum())
            / max(abs(ge), self.eps),  # rel. energy residual
        }

    @torch.no_grad()
    def _snr_by_species(self, live_steps):
        # per-species median per-sample z-score of C/H vs 0 (|step_term|/std; the y^2 factor cancels).
        # Under detailed balance the mean is consistent with zero -> median ~ 0.67; under real drift >> 1.
        # Kept per-species (not species-pooled) so one resolvable species is never outvoted by another.
        return [float((s.step_term.abs() / s.std.clamp(min=self.eps)).median()) for s in live_steps]

    @torch.no_grad()
    def _snr(self, live_steps):
        # reported SNR = the least-resolved species (the slowest horse sets the pace).
        by = self._snr_by_species(live_steps)
        return min(by) if by else float("inf")

    @torch.no_grad()
    def _integrated_drift_z_by_species(self, live_steps):
        # per-species significance of the batch-INTEGRATED collision drift: |mean(step_term)| / SE(mean),
        # SE from the independent per-sample inner-MC errors (Var(mean)=Sum sigma_i^2 / N^2). Complements
        # the per-sample median SNR: as the mass grows the equilibrium shifts slowly, so the net drift can
        # be sub-resolution PER SAMPLE yet significant once integrated over the N outer samples. Kept
        # per-species so opposite-sign drifts in different species cannot cancel into a spurious no-op.
        out = []
        for s in live_steps:
            terms = s.step_term
            se = (s.std**2).sum().clamp(min=self.eps).sqrt() / max(terms.numel(), 1)
            out.append(float(terms.mean().abs() / se.clamp(min=self.eps)))
        return out

    @torch.no_grad()
    def _integrated_drift_z(self, live_steps):
        # reported drift significance = the MOST-significant species (telemetry/tests). The joint
        # noop discriminant uses the per-species values directly (all-or-none), never this scalar.
        by = self._integrated_drift_z_by_species(live_steps)
        return max(by) if by else 0.0

    @torch.no_grad()
    def _subgate_flux_by_species(self, steps, g_minuses, ys, dlogx):
        # Per-species SIGNED fractional n/E flux this step: (fn*dlogx, fe*dlogx), the fractional dn/dE
        # that WOULD be committed at lambda=1 (== dn/dE for a live species, the held-back drift for a
        # frozen one). Signed (unlike an abs flux) for the D0/gate-bias shadow meters.
        out = []
        for j in range(len(steps)):
            p = self.particles[j]
            y = ys[j].reshape(-1)
            q = self._sampling_density(p, y)
            E = p.get_energy(y).reshape(-1)
            s = steps[j].step_term.reshape(-1) / q
            gm = g_minuses[j].reshape(-1) / q
            fn, _ = self._ratio_flux(torch.ones_like(E), s, gm)
            fe, _ = self._ratio_flux(E, s, gm)
            out.append((fn * abs(dlogx), fe * abs(dlogx)))
        return out

    def _is_noop(self, snr, driftz):
        # per-species freeze predicate: below MC resolution (drift significance < snr_min). Factored so
        # the freeze mask and the EM-sink freeze push (assembled mid-loop, before the full mask exists)
        # agree exactly.
        return max(snr, driftz) < self.snr_min

    @torch.no_grad()
    def _shape_freeze_bit(self, step, dlogx):
        # True when this species' representative stiffness h*kappa exceeds hk_freeze: it is deep
        # in collisional equilibrium (net flux -> 0, damped by Patankar 1/(1+h*kappa)). A STABLE
        # detailed-balance detector -- h*kappa ~ 1e4 does not flicker like the per-sample snr/drift_z.
        if self.hk_freeze is None or getattr(step, "kappa", None) is None:
            return False
        return float((dlogx * step.kappa).median()) > self.hk_freeze

    def _push_em_frozen(self, it, frozen, nu_steps, dlogx):
        # Tell the EM sink which neutrinos to DROP from Q = sum_j flux_j before it assembles the source:
        # a neutrino below MC resolution or shape-frozen has RAW MC flux that is noise and must not
        # random-walk T_EM. EM is marched last, so nu_* hold exactly the neutrino entries. At it==0 the
        # freeze mask isn't computed yet, so derive the bits here; on it>=1 reuse the held mask.
        n = len(nu_steps)
        if frozen is None:  # it == 0: mask not yet computed
            snr = self._snr_by_species(nu_steps)
            driftz = self._integrated_drift_z_by_species(nu_steps)
            res_bits = [self._is_noop(snr[k], driftz[k]) for k in range(n)]
        else:
            res_bits = [
                bool(frozen[k]) for k in range(n)
            ]  # held mask (neutrinos = marched idx 0..n-1)
        bits = [res_bits[k] or self._shape_freeze_bit(nu_steps[k], dlogx) for k in range(n)]
        self.bath.set_frozen_neutrinos({self.ips[k] for k in range(n) if bits[k]})

    @torch.no_grad()
    def _error_norm(self, errs, g_minuses, stds, live_idx=None):
        # Embedded per-sample error e_s vs a noise-interlocked tolerance scale
        # sc_s = atol + rtol*|g| + c_mc*sigma_e (sigma_e == the target std for CN): a noise-dominated
        # estimate (e_s ~ sigma_e, e.g. at detailed balance) lands at err ~ 1/c_mc, not a blow-up.
        # WRMS taken per species and combined by MAX (not pooled over all samples), else a small
        # heterogeneous block (e.g. the 1-DOF EM sector) gets diluted by 1/sqrt(N_total) and an
        # under-resolved step hides behind well-fit samples elsewhere. Frozen species excluded via
        # live_idx. Returns None for 1st-order schemes.
        idx = range(len(errs)) if live_idx is None else live_idx
        if any(errs[j] is None for j in idx):
            return None
        worst = 0.0
        for j in idx:
            g_minus, std = g_minuses[j], stds[j]
            sc = self.atol + self.rtol * g_minus.reshape(-1).abs() + self.c_mc * std.reshape(-1)
            worst = max(worst, float(((errs[j].reshape(-1) / sc) ** 2).mean().sqrt()))
        return worst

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
    def _telemetry(self, rho_s, ys, stages, g_targets, g_minuses, old_node, frozen=None):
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
        # frozen species inject nothing this step (their held params leave g at g_minus while the
        # collision target t still carries the below-resolution drift); pooling their (t-gm)/q into
        # the joint/inj channels is the Sum-inj=0.49 / cusum=130sigma artifact. Exclude them here (the
        # hard-drop = the lambda->0 limit; Stage D reweights by lambda instead).
        live = [jj for jj in range(len(self.particles)) if not (frozen and frozen[jj])]
        rec = {}

        # primary species-0 probes (kept for single-species-march parity / backward compat)
        j, p = 0, self.particles[0]
        y, q, E = ys[j].reshape(-1), qs[j], Es[j]
        gm = g_minuses[j].reshape(-1)
        s = stages[j].step_term.reshape(-1)
        t = g_targets[j].reshape(-1)
        one = torch.ones_like(E)
        s0_live = 0 in live
        for c, h in (("n", one), ("E", E)):
            F, se = self._ratio_flux(h, s / q, gm / q)  # fresh-stage flux (true 0)
            rec[f"flux_{c}"], rec[f"flux_{c}_se"], rec[f"flux_{c}_z"] = (
                F,
                se,
                (F / se if se > 0 else 0.0),
            )
            if s0_live:  # applied integrator increment (0 for a frozen species -> nothing applied)
                inj, ise = self._ratio_flux(h, (t - gm) / q, gm / q)
            else:
                inj, ise = 0.0, 0.0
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
        # the ratio -- the mean-zero cancellation of an A<->B transfer only holds jointly. Only LIVE
        # species pool in (frozen ones apply no increment; see `live` above).
        if not live:
            return rec
        s_over_q = torch.cat([stages[jj].step_term.reshape(-1) / qs[jj] for jj in live])
        g_over_q = torch.cat([g_minuses[jj].reshape(-1) / qs[jj] for jj in live])
        inj_over_q = torch.cat(
            [(g_targets[jj].reshape(-1) - g_minuses[jj].reshape(-1)) / qs[jj] for jj in live]
        )
        E_all = torch.cat([Es[jj] for jj in live])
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
        # Inner-MC Richardson (skip if doubling nsamples would blow the phase-space budget) + a
        # fresh-batch shadow probe. Both need extra collision evals -> strided, opt-in.
        if self.batchsize * self.nsamples * self.accumulate_nsamples * 2 < 4_000_000:
            s2 = self.bath.get_collision_step_term(
                y, self.nsamples, ip=self.ips[j], accumulate=2 * self.accumulate_nsamples
            ).step_term.reshape(-1)
            rc, rse = self._ratio_flux(one, (s - s2) / q, g / q)
            rec["rich_n"], rec["rich_n_se"] = rc, rse
        y2 = (
            self._draw_outer(p, 1).reshape(-1).detach()
        )  # independent outer batch at the same state
        q2 = self._sampling_density(p, y2)
        g2 = p.fit_quantity(rho_s, y2).reshape(-1).detach()
        s2 = self.bath.get_collision_step_term(
            y2, self.nsamples, ip=self.ips[j], accumulate=self.accumulate_nsamples
        ).step_term.reshape(-1)
        E2 = p.get_energy(y2).reshape(-1)
        for c, h in (("n", torch.ones_like(E2)), ("E", E2)):
            F, se = self._ratio_flux(h, s2 / q2, g2 / q2)
            rec[f"shadow_{c}"], rec[f"shadow_{c}_se"] = F, se

    @staticmethod
    def _windowed_plateau(sval_hist, patience, eta_plateau):
        # True once the solve loss has stopped falling: TOTAL relative improvement over the last
        # `patience` iterations is <= eta_plateau. Windowed (not per-iteration best-so-far), so a
        # steady sub-eta-per-iter descent whose cumulative drop clears the bar keeps iterating, and
        # per-iter resampling noise cannot spuriously reset the counter. Needs > patience samples.
        if len(sval_hist) <= patience:
            return False
        ref = sval_hist[-1 - patience]
        return (ref - sval_hist[-1]) <= eta_plateau * ref

    @staticmethod
    def _fold(info, key, reduce):
        # collapse a per-species optimizer-info list to one scalar; None if absent/empty
        vals = [v for v in (info.get(key) or []) if v is not None]
        return reduce(vals) if vals else None

    @staticmethod
    def _by_species(info, key):
        # the raw index-aligned per-species list (None for frozen/absent species); [] if the key
        # was never emitted. Kept next to the folded scalar so plots can split neutrino vs EM.
        lst = info.get(key)
        return list(lst) if lst is not None else []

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
        # checkpoint deltas for this iteration (None when pin didn't run, e.g. the final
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
            # per-species lists (None-padded, index-aligned to self.particles), so plots can split the
            # neutrino/EM panel instead of reading only the folded scalars below.
            "step_scale_by": self._by_species(info, "step_scale"),
            "rank_by": self._by_species(info, "rank"),
            "sigma_min_by": self._by_species(info, "sigma_min"),
            "sigma_max_by": self._by_species(info, "sigma_max"),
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
                self._draw_outer(p, 1).reshape(-1).detach()
            )  # shared outer momentum across ranks
            step = self.bath.get_collision_step_term(
                y, self.nsamples, ip=self.ips[j], accumulate=self.accumulate_nsamples
            )
            nodes.append(NodeCollision(y, step.step_term, step.std))
        return nodes

    def run_step(self, logx_minus, logx_new, old_node=None, old_solution=None, dlogx_prev=None):
        """One logx-step. Warm-starts from the live (logx_minus) params; on exit they are the logx_new
        solution. `old_node` is the FSAL field s_n for schemes that need it (None otherwise);
        `old_solution` is the FrozenSolution g_{n-1} + `dlogx_prev` the previous step size, for
        multistep schemes (BDF2). Returns {flag, reason, converged, iters, fres, sval, drift_z, err,
        cfl, dn, dE, budget_n, budget_E, node, solution_carry, history, telemetry, eta_diag};
        converged when the inner Picard loop accepts (flag healthy/noop) and -- when an
        embedded estimate is available and tol is set -- the local error is within tolerance.
        `reason` names which criterion fired (drift | n-conv | mc-floor | plateau | diverged |
        max-iters | cfl); `dn`/`dE` are this step's per-species relative moment deltas (exact
        quadrature, no MC); `budget_n`/`budget_E` are the closure residual dn - (gn_frac + pin_frac)
        (None when pin is off); the gn_*/pin_* checkpoint moments themselves live in
        `eta_diag` and per-iteration `history`."""
        if self.scheme.is_explicit:
            return self._run_step_explicit(
                logx_minus, logx_new, old_node=old_node, dlogx_prev=dlogx_prev
            )
        rho_coll = self._rho(
            self.batchsize
        )  # per-chunk collision batch (B=Ns; the collision requires it)
        rho_s = self._rho(
            self.batchsize * self._accumulate_batchsize
        )  # widened fit/GN/pin/telemetry batch (== rho_coll at accumulate_batchsize=1)
        dlogx = logx_new - logx_minus

        broadcast_module_(
            self.particles
        )  # multi-GPU: sync warm-start/restored params before freezing

        # freeze the previous solution at logx_minus for every species + capture theta-independent consts
        for p in (*self.particles, *self._extra_particles):
            p.set_logx(logx_minus)
            p.prepare(rho_coll)
        # exact quadrature moments of the frozen previous solution (no MC) -- the dn/dE baseline
        n_old = [float(p.get_number_density().mean()) for p in self.particles]
        e_old = [float(p.get_energy_density().mean()) for p in self.particles]
        params_minus = [
            {n: t.detach().clone() for n, t in p.named_parameters()} for p in self.particles
        ]
        consts_minus = [
            tuple(c.reshape(-1)[0].detach() for c in p.natgrad_constants(rho_coll))
            for p in self.particles
        ]
        # Picard iterations at logx_new
        for p in (*self.particles, *self._extra_particles):
            p.set_logx(logx_new)
        flag, reason, used, val, snr, sval, mse = None, None, 0, math.inf, 0.0, math.inf, math.inf
        sval_hist, sval0 = [], None  # windowed plateau tracker (see the exit block)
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
        # freeze masks (set at it==0, held for the step): frozen = below MC resolution (held entirely);
        # shape_frozen = deep-coupling shape held, pins live; gn_frozen = frozen OR shape_frozen (GN skip)
        frozen, shape_frozen, gn_frozen, live_idx = None, None, None, None
        snr_by = []  # per-species diagnostics (last iterate; surfaced for the step log)
        it = 0
        while True:
            if it >= self.max_iters:
                flag, reason = "cap", "max-iters"
                break
            used = it + 1
            # prepare ALL species at the live iterate before assembling any step term (each collision
            # reads every species' f), else species 0's target would use species 1's stale distribution.
            # Collision-time prepare stays at B=Ns (rho_coll); the fit is re-prepared at accumulate_batchsize*Ns below.
            for p in (*self.particles, *self._extra_particles):
                p.prepare(rho_coll)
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
            # Per species, gather `self._accumulate_batchsize` independent outer batches at B=Ns and concatenate them
            # into one (accumulate_batchsize*Ns) fit batch. Each chunk's collision runs at rho_coll (fixed inner-MC
            # memory); the concatenated per-sample vectors ARE the batch of a single accumulate_batchsize*Ns draw, so
            # the one GN solve below is unbiased with ~1/accumulate_batchsize the single-draw moment-jump share.
            ys, g_targets, stds, errs, g_minuses, live_steps = [], [], [], [], [], []
            for j, p in enumerate(self.particles):
                # EM-sink energy consistency: before the EM species' source subtracts Q over the
                # neutrinos, drop any FROZEN neutrino's held flux (it absorbs 0). EM is marched last,
                # so live_steps/g_minuses/ys here hold exactly the neutrino entries assembled so far.
                if getattr(self.bath, "em_marched", False) and self.ips[j] == self.bath._em_ip:
                    self._push_em_frozen(it, frozen, live_steps, dlogx)
                yc, gtc, stdc, errc, gmc, livec = [], [], [], [], [], []
                for _ in range(self._accumulate_batchsize):
                    y_c = (
                        self._draw_outer(p, 1).reshape(-1).detach()
                    )  # (Ns,) one outer momentum per slot
                    broadcast_(y_c)  # multi-GPU: all ranks integrate the SAME outer points
                    live = self.bath.get_collision_step_term(
                        y_c, self.nsamples, ip=self.ips[j], accumulate=self.accumulate_nsamples
                    )
                    g_minus = self._g_minus(p, rho_coll, y_c, params_minus[j], consts_minus[j])
                    old = (
                        old_node[j].query(y_c)
                        if (self.scheme.needs_old_node and old_node)
                        else None
                    )
                    # BDF2: g_{n-1} at the resampled y from the carried previous solution (params + consts)
                    g_minus2 = (
                        self._g_minus(
                            p, rho_coll, y_c, old_solution[j].params, old_solution[j].consts
                        )
                        if (self.scheme.needs_prev_solution and old_solution is not None)
                        else None
                    )
                    # Semi-implicit (Patankar) solve: hand the scheme the own-leg relaxation rate kappa
                    # and g_live = the fit value the live collision was evaluated at (current iterate,
                    # same g_p units as g_minus/step_term), so it can rearrange to the contractive point.
                    if self.use_patankar and not self.scheme.is_explicit:
                        kappa = live.kappa
                        g_live = p.fit_quantity(rho_coll, y_c).reshape(-1).detach()
                    else:
                        kappa = g_live = None
                    g_target, std, err = self.scheme.build(
                        g_minus,
                        live,
                        old,
                        dlogx=dlogx,
                        g_minus2=g_minus2,
                        dlogx_prev=dlogx_prev,
                        kappa=kappa,
                        g_live=g_live,
                    )
                    yc.append(y_c)
                    gtc.append(g_target)
                    stdc.append(std)
                    errc.append(err)
                    gmc.append(g_minus)
                    livec.append(live)
                ys.append(torch.cat(yc))
                g_targets.append(torch.cat(gtc))
                stds.append(torch.cat(stdc))
                errs.append(None if errc[0] is None else torch.cat(errc))
                g_minuses.append(torch.cat(gmc))
                live_steps.append(CollisionStepTerm.cat(livec))

            # Widen the fit: re-prepare every species at accumulate_batchsize*Ns so fit_quantity / natgrad_constants /
            # the GN solve and the pins all see the concatenated batch (the collision above stayed at
            # B=Ns). No-op at accumulate_batchsize=1 (rho_s == rho_coll, particles already prepared there).
            if self._accumulate_batchsize > 1:
                for p in (*self.particles, *self._extra_particles):
                    p.prepare(rho_s)
            weights_list, qs_list, ess_list, pre_gn = [], [], [], []
            for j, p in enumerate(self.particles):
                w_j, g_pre_j, q_j = self._weights_and_pre_gn(p, rho_s, ys[j])
                ess_list.append(self._ess_last)
                weights_list.append(w_j)
                qs_list.append(q_j)
                if getattr(getattr(p, "net", None), "learn_eta", False):
                    E_j = p.get_energy(ys[j]).reshape(-1)
                    # NUMBER units, matching _pin_solve's post_gn_n/post_gn_E baseline
                    g_pre_n = self._to_number_units(p, ys[j], g_pre_j)
                    pre_gn.append(
                        (float((g_pre_n / q_j).sum()), float((E_j * g_pre_n / q_j).sum()))
                    )
                else:
                    pre_gn.append(None)
            self._warn_low_ess(ess_list)

            # noop is decided PER SPECIES and joined ALL-OR-NONE (slowest horse): a noop only when every
            # marched species is individually below resolution (see _is_noop), so opposite-sign drifts
            # in different species can't cancel into a spurious no-op.
            snr_by = self._snr_by_species(live_steps)
            driftz_by = self._integrated_drift_z_by_species(live_steps)
            snr = min(snr_by) if snr_by else float("inf")  # reported: the least-resolved species

            def _species_noop(j, snr_by=snr_by, driftz_by=driftz_by):
                return self._is_noop(snr_by[j], driftz_by[j])

            noop = all(_species_noop(j) for j in range(len(self.particles)))
            # FREEZE: a species below MC resolution is HELD for the whole step -- excluded from the GN
            # solve, pins, exit classification and error norm, so the solver never force-fits
            # sub-resolution MC noise. Decided once at it==0 and held.
            if it == 0:
                frozen = [_species_noop(j) for j in range(len(self.particles))]
                # SHAPE-FREEZE (fit_equilibrium mode): a LIVE species past hk_freeze is deep in
                # equilibrium -- the mixture can't represent its local g_eq, so the shape GN would thrash.
                # Hold its shape (excluded from gn_frozen/live_idx below) but keep its (T, mu) pins live.
                shape_frozen = [
                    (not frozen[j]) and self._shape_freeze_bit(live_steps[j], dlogx)
                    for j in range(len(self.particles))
                ]
                gn_frozen = [frozen[j] or shape_frozen[j] for j in range(len(self.particles))]
                live_idx = [
                    j for j in range(len(self.particles)) if not gn_frozen[j]
                ]  # shape metrics judge only species whose shape is actually being fit
            madnis_diag = (
                self.bath.madnis_training_step()
            )  # score-fit at the SAME state samples were drawn under

            # metric species set. live_idx already excludes frozen AND shape_frozen. Empty live_idx:
            # all shape_frozen (pins-only) -> the un-representable shape residual must not enter the
            # metrics (val=inf blocks a false mc-floor accept, sval=mse=0 blocks divergence), so the
            # pins drive the exit via plateau/n_tol; all frozen -> noop accepts anyway, metrics cosmetic.
            if live_idx:
                val = self._reduced_chi2(rho_s, ys, g_targets, stds, live_idx=live_idx)
                sval = self._solve_loss(rho_s, ys, g_targets, weights_list, live_idx=live_idx)
                mse = self._solve_loss_norm(
                    rho_s, ys, g_targets, g_minuses, stds, live_idx=live_idx
                )
            elif shape_frozen is not None and any(shape_frozen):
                val, sval, mse = float("inf"), 0.0, 0.0  # pins-only step: no shape residual to fit
            else:  # all frozen: cosmetic all-species metrics (noop skips the step anyway)
                val = self._reduced_chi2(rho_s, ys, g_targets, stds, live_idx=None)
                sval = self._solve_loss(rho_s, ys, g_targets, weights_list, live_idx=None)
                mse = self._solve_loss_norm(rho_s, ys, g_targets, g_minuses, stds, live_idx=None)
            if sval0 is None:
                sval0 = sval
            sval_hist.append(sval)
            plateaued = self._windowed_plateau(sval_hist, self.patience, self.eta_plateau)

            # Classify the exit on the smooth solve loss `sval` (descends cleanly, flattens at the
            # fixed point); redchi2 (`val`) stays noisy at the expressivity floor in freeze-out, so
            # it's only used for the deep-relativistic noop check below. Reject only on divergence
            # (non-contractive Picard -> sval grows past div_factor*sval0) or the iteration cap.
            #
            # SNR fast path: when per-sample collision drift is below MC resolution (median |C/H|/std
            # < snr_min), the warm-started equilibrium net is already correct -- accept immediately.
            # Near equilibrium the MC std -> 0 pointwise, so redchi2's denominator collapses and it
            # never reaches chi2_acc even on a true no-op; this catches that case.
            if noop:  # drift not resolvable (below MC significance) -> noop
                flag, reason = ("noop" if it == 0 else "healthy"), "drift"
            elif self.n_tol is not None and n_conv >= self.patience:
                # abundance stopped moving between iterates -> converged, robust to shape-residual noise
                flag, reason = "healthy", "n-conv"
            elif val <= self.chi2_acc:  # residual reached the MC noise floor -> converged
                flag, reason = ("noop" if it == 0 else "healthy"), "mc-floor"
            elif it >= 1 and mse > self.div_fres and sval > self.div_factor * sval0:
                # non-contractive; the fres floor excludes a warm start already at the fixed point
                # (sval0 at the MC/machine floor makes relative growth spurious there)
                flag, reason = "stall", "diverged"
            elif plateaued:
                # plateaued without reaching the MC floor: accept as the expressivity floor
                flag, reason = "healthy", "plateau"
            else:
                flag, reason = None, None  # still descending: take a step

            flag, reason = self._sync_flag(flag, reason)  # multi-GPU: every rank agrees

            # Natural-gradient solve runs on the master rank only; workers receive the updated theta.
            # apply=True only when stepping (flag None). Batch carries the pinned coordinate
            # directions (number/energy deflation) in its 5th element.
            batch = self._eta_batch(rho_s, ys, g_targets, weights_list, qs_list)
            apply_now = flag is None
            info = (
                (self.optimizer.step(lambda b=batch: b, apply=apply_now, frozen=gn_frozen) or {})
                if is_master()
                else {}
            )
            # pin solve: exact 1-D pins after the shape GN (any applied step), master-only; the
            # broadcast below propagates both the GN update and the corr/reweight shifts to workers.
            # Always runs (even with both pins off) to keep the gn/pin checkpoint telemetry fresh.
            # Frozen species are skipped (held params -> no pins).
            did_pin = apply_now
            if apply_now and is_master():
                self._apply_eta_scale(rho_s, ys, g_targets, pre_gn=pre_gn, frozen=frozen)
            broadcast_module_(
                self.particles
            )  # propagate the master update + eta scale-solve to workers
            self._sync_pin_diag()  # sync pin_shift_n/E + this iteration's gn_*/pin_* to workers
            if did_pin:  # only iterations that actually ran pin have fresh gn_*/pin_*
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
                    self._gn_n[0] if did_pin else None,
                    self._gn_E[0] if did_pin else None,
                    self._pin_n[0] if did_pin else None,
                    self._pin_E[0] if did_pin else None,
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
        dn = dE = None
        raw_dn = raw_dE = None
        if ys:
            if flag == "cap":  # the terminal GN step moved theta past the snapshot this iteration
                # prepared at (cap applied on the prior iter, never re-prepared). Refresh prepare()
                # before any fit_quantity/get_*_density read below.
                for p in (*self.particles, *self._extra_particles):
                    p.prepare(rho_s)
            # Fisher-Rao step length: a generic "big jump" bound that rejects runaways, caps accumulation
            # creep in the stiff tail, and still allows large steps where the solution is genuinely
            # frozen (cfl ~ 0). Cheap (no collision MC), computed on every usable exit as a diagnostic
            # even when the guard is off.
            cfl = self._cfl_step(rho_s, ys, g_minuses, weights_list)
            n_new = [float(p.get_number_density().mean()) for p in self.particles]
            e_new = [float(p.get_energy_density().mean()) for p in self.particles]
            dn = [(a - b) / max(abs(b), self.eps) for a, b in zip(n_new, n_old, strict=True)]
            dE = [(a - b) / max(abs(b), self.eps) for a, b in zip(e_new, e_old, strict=True)]
            # SIGNED sub-gate flux at the exit iterate: the fractional n/E the collision WOULD commit
            # at lambda=1 (raw, ungated). == dn/dE for live species; the held-back drift for frozen
            # ones. D0 diagnostic + the input to the per-channel gate / shadow bias meter.
            subgate = self._subgate_flux_by_species(live_steps, g_minuses, ys, dlogx)
            raw_dn = [f[0] for f in subgate]
            raw_dE = [f[1] for f in subgate]
        # budget closure: dn/dE (exact quadrature) vs the accumulated gn+pin motion. gn_*_sum/pin_*_sum
        # are already dimensionless per-species fractions, so dn == gn_frac + pin_frac + budget by
        # construction (budget is the IS-transmission error). The joint frac weights each species'
        # relative motion by its number/energy share, matching dn_joint's total convention.
        budget_n = budget_E = None
        gn_n_frac = gn_E_frac = pin_n_frac = pin_E_frac = None
        gn_n_joint = gn_E_joint = pin_n_joint = pin_E_joint = None
        if ys:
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
            err = self._error_norm(errs, g_minuses, stds, live_idx=live_idx or None)
            # A noop (drift below MC resolution) is trivially accurate -- never reject it on a noisy err.
            if (
                flag != "noop" and self.tol is not None and err is not None
            ):  # accuracy floor (CN err)
                accepted = err <= self.tol
            # Blown-state guard (all exits, incl. noop): reject any committed step whose LIVE-species
            # number/energy moment is non-finite or moved implausibly far in one step -- a coarse
            # catastrophic backstop for BDF2 compounding a bad iterate that the noisy mc-floor test would
            # otherwise accept. Frozen species are exempt (near-zero-n species read noisy ratios).
            g_idx = range(len(self.particles)) if live_idx is None else (live_idx or [])
            blown = any(
                (not math.isfinite(n_new[j]))
                or (not math.isfinite(e_new[j]))
                or abs(math.log(max(abs(n_new[j]), self.eps) / max(abs(n_old[j]), self.eps)))
                > self._BLOWUP_LOGCAP
                or abs(math.log(max(abs(e_new[j]), self.eps) / max(abs(e_old[j]), self.eps)))
                > self._BLOWUP_LOGCAP
                for j in g_idx
            )
            # The guard applies even to a noop: in the deep stiff tail the per-sample SNR can dip below
            # snr_min on MC noise while the solution is genuinely still moving, so a "noop" with
            # cfl > cfl_guard is a misfire -> reject it (the march retries at a smaller dlogx).
            if blown:
                accepted = False
                flag, reason = "stall", "diverged"  # route to the shrink-and-retry path
            elif self.cfl_guard is not None and cfl is not None and cfl > self.cfl_guard:
                accepted = False
                reason = "cfl"  # whatever criterion accepted the flag was not what killed it
            if reason == "cfl" or blown:
                flag, reason = self._sync_flag(flag, reason)  # multi-GPU: every rank agrees
        telem = (
            self._telemetry(rho_s, ys, live_steps, g_targets, g_minuses, old_node, frozen=frozen)
            if ys
            else None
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
            "raw_dn": raw_dn,  # per-species SIGNED sub-gate fractional flux (dn/dE at lambda=1); the
            "raw_dE": raw_dE,  # held-back drift on frozen species. D0 + gate-bias shadow meter input.
            # per-species freeze/gate diagnostics (surface what the pooled drift_z hides): which
            # species were held below resolution, and each species' per-sample SNR.
            "frozen": frozen,
            "shape_frozen": shape_frozen,  # deep-coupling shape-freeze mask (fit_equilibrium mode)
            "hkappa": (  # per-species representative stiffness h*kappa at exit (Patankar diagnostic)
                [
                    float((dlogx * s.kappa).median())
                    if getattr(s, "kappa", None) is not None
                    else None
                    for s in live_steps
                ]
                if live_steps
                else None
            ),
            "snr_by": snr_by,
            "budget_n": budget_n,  # closure residual: dn - (gn_n_frac + pin_n_frac)
            "budget_E": budget_E,
            "ess": ess_list,  # per-species effective sample size of the exit iter (diagnostic)
            "node": node,
            "solution_carry": solution_carry,
            "history": history,
            "telemetry": telem,
            "eta_diag": eta_diag,
        }

    def _run_step_explicit(self, logx_minus, logx_new, old_node=None, dlogx_prev=None):
        """Explicit one-collision/one-GN-step x-step (explicit_euler / ab2).

        The warm-start params at entry are the previous solution g_n, so the stage s(g_n, x_n) is
        computed once at logx_minus -- no Picard loop. The scheme builds a frozen target; a single
        natural-gradient fit (+ closed-form eta block step) moves the network to it at logx_new. AB2
        carries the fresh stage s_n forward as the next step's old node (FSAL). Returns the same
        result-dict shape as run_step (iters=1, one history entry)."""
        rho_coll = self._rho(
            self.batchsize
        )  # per-chunk collision batch (B=Ns; the collision requires it)
        rho_s = self._rho(
            self.batchsize * self._accumulate_batchsize
        )  # widened fit/GN/pin/telemetry batch (== rho_coll at accumulate_batchsize=1)
        dlogx = logx_new - logx_minus

        broadcast_module_(
            self.particles
        )  # multi-GPU: sync warm-start (== g_n) params before staging

        # Stage at g_n, x_n: prepare every species (incl. equilibrium partners) at logx_minus, then per
        # marched species sample y, capture the sampling density q HERE (the y are drawn at THIS state),
        # read g_minus = g_n(y) directly (params are g_n), and evaluate the single collision. With accumulate_batchsize>1
        # this gathers `self._accumulate_batchsize` independent outer batches at B=Ns and concatenates them per species.
        for p in (*self.particles, *self._extra_particles):
            p.set_logx(logx_minus)
            p.prepare(rho_coll)
        # exact quadrature moments of g_n (no MC) -- the dn/dE baseline
        n_old = [float(p.get_number_density().mean()) for p in self.particles]
        e_old = [float(p.get_energy_density().mean()) for p in self.particles]
        ys, qs, g_minuses, stages = [], [], [], []
        for j, p in enumerate(self.particles):
            yc, qc, gmc, stagec = [], [], [], []
            for _ in range(self._accumulate_batchsize):
                y_c = (
                    self._draw_outer(p, 1).reshape(-1).detach()
                )  # (Ns,) one outer momentum per slot
                broadcast_(y_c)  # multi-GPU: all ranks integrate the SAME outer points
                yc.append(y_c)
                qc.append(
                    self._sampling_density(p, y_c)
                )  # density y was drawn from (at logx_minus)
                gmc.append(p.fit_quantity(rho_coll, y_c).reshape(-1).detach())  # g_n at logx_minus
                stagec.append(
                    self.bath.get_collision_step_term(
                        y_c, self.nsamples, ip=self.ips[j], accumulate=self.accumulate_nsamples
                    )
                )
            ys.append(torch.cat(yc))
            qs.append(torch.cat(qc))
            g_minuses.append(torch.cat(gmc))
            stages.append(CollisionStepTerm.cat(stagec))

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
        # noop is decided PER SPECIES and joined ALL-OR-NONE, mirroring run_step (see _is_noop). Below
        # resolution for EVERY species -> the warm-started nets are already correct.
        snr_by = self._snr_by_species(stages)
        driftz_by = self._integrated_drift_z_by_species(stages)
        snr = min(snr_by) if snr_by else float("inf")

        def _species_noop(j):
            return self._is_noop(snr_by[j], driftz_by[j])

        noop = all(_species_noop(j) for j in range(len(self.particles)))
        weights_list, pre_gn, ess_list = [], [], []
        for j, p in enumerate(self.particles):
            w_j, g_pre_j, q_j = self._weights_and_pre_gn(p, rho_s, ys[j], q=qs[j])
            ess_list.append(self._ess_last)
            weights_list.append(w_j)
            if getattr(getattr(p, "net", None), "learn_eta", False):
                E_j = p.get_energy(ys[j]).reshape(-1)
                g_pre_n = self._to_number_units(
                    p, ys[j], g_pre_j
                )  # NUMBER units, see run_step's twin
                pre_gn.append((float((g_pre_n / q_j).sum()), float((E_j * g_pre_n / q_j).sum())))
            else:
                pre_gn.append(None)
        self._warn_low_ess(ess_list)

        # noop gate (drift significance computed above).
        flag, reason = self._sync_flag("noop" if noop else "healthy", "drift" if noop else None)

        # exactly ONE GN shape step + the pin solve, master-only (skipped entirely on a noop)
        info = {}
        gn_n_sum = [0.0] * len(self.particles)
        gn_E_sum = [0.0] * len(self.particles)
        pin_n_sum = [0.0] * len(self.particles)
        pin_E_sum = [0.0] * len(self.particles)
        if flag != "noop":
            # the single committed GN step
            batch = self._eta_batch(rho_s, ys, g_targets, weights_list, qs)
            info = (self.optimizer.step(lambda b=batch: b, apply=True) or {}) if is_master() else {}
            if is_master():
                self._apply_eta_scale(rho_s, ys, g_targets, pre_gn=pre_gn)
            broadcast_module_(self.particles)  # propagate the master update + pin shifts
            self._sync_pin_diag()  # sync pin_shift_n/E + this step's gn_*/pin_* to workers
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

        # budget closure (see run_step for the full design note)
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
        err = self._error_norm(errs, g_minuses, stds)
        cfl = self._cfl_step(rho_s, ys, g_minuses, weights_list, p_hats)  # Fisher-Rao step length

        # Acceptance mirrors the implicit post-loop: accept the flag, then (pi only) the err gate -- never
        # on a noop -- and the cfl guard (applies even to a noop, catching a mis-fired below-resolution step).
        accepted = flag in ("healthy", "noop")
        if flag != "noop" and self.tol is not None and err is not None:
            accepted = err <= self.tol
        if self.cfl_guard is not None and cfl > self.cfl_guard:
            accepted = False
            reason = "cfl"  # whatever criterion accepted the flag was not what killed it
            flag, reason = self._sync_flag(flag, reason)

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
            "frozen": None,  # explicit path takes one stage/step -- no per-species freeze
            "snr_by": snr_by,
            "budget_n": budget_n,
            "budget_E": budget_E,
            "ess": ess_list,  # per-species effective sample size (diagnostic)
            "node": node,
            "solution_carry": None,
            "history": history,
            "telemetry": telem,
            "eta_diag": eta_diag,
        }
