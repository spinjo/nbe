"""Implicit x-step solved by a Picard loop of natural-gradient iterations.

The collision is re-evaluated at the live iterate each Picard pass; the integrator scheme
(implicit Euler / Crank-Nicolson / BDF2) sets how the live + frozen-old-node terms assemble the
target. Couples N species jointly (shared Hubble + each leg's f); a single particle is treated as N=1.

Each Picard iteration is classified on a robust reduced chi^2 (see `_reduced_chi2`) into one of
four exit flags: `noop` (converged at the MC floor on the first iterate), `healthy` (reached the
floor or plateaued), `stall` (grew past `div_factor` with residual still above noise -> reject,
non-contractive), `cap` (hit `max_iters` -> reject). In freeze-out the mixture can't fit the
collision to full MC precision, so the solve plateaus above the noise floor rather than reaching
chi2_acc; that plateau is accepted. SNR (|C/H|/std) is a reported diagnostic, not an acceptance gate."""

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

from ..particle import G_MEASURE_POWERS
from ..stratified import sample_stratified
from ..telemetry import Telemetry, max_share, pareto_k
from .nodes import FrozenSolution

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
        n_tol=None,
        chi2_acc=1.2,
        eta_plateau=0.05,
        patience=3,
        div_factor=5.0,
        div_fres=1.0,
        weight_rel_floor=1e-4,
        pin_number=True,
        pin_energy=True,
        debias_pin=False,
        tol=None,
        atol=1e-6,
        rtol=1e-3,
        noisefree_atol=1e-12,
        noisefree_rtol=1e-10,
        c_mc=1.0,
        cfl_guard=None,
        telemetry=None,
        stratified=False,
        use_patankar=True,
        shape_freeze_hk=None,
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
        # shape_freeze_hk: species with stiffness h*kappa above this are held out of the shape GN (mixture
        # can't represent local equilibrium) while (T, mu) pins stay live. None -> off.
        self.shape_freeze_hk = shape_freeze_hk
        self.rho0 = rho0  # (1, num_rho) single control point
        self.batchsize = batchsize  # Ns outer samples
        self.nsamples = nsamples  # inner MC samples for the collision integral
        self.accumulate_nsamples = (
            accumulate_nsamples  # inner-MC chunks averaged per collision (noise/sqrt)
        )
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
        # debias_pin: subtract the leading O(1/B) self-normalized ratio bias from the energy pin target
        # <E>_t (delete-half jackknife). Off by default.
        self._debias_pin = debias_pin

        # embedded-error acceptance (CN); tol=None -> accept on the exit flag alone (Euler/fixed/adaptive)
        self.tol = tol
        self.atol = atol
        self.rtol = rtol
        # noise-free convergence scale (std ~ 0 species, e.g. the neff EM sector): sc = noisefree_atol
        # + noisefree_rtol*|g|. Kept OFF the global atol=1e-6, which is ~|g| for the EM energy density
        # and would floor the exit residual there, letting a one-signed per-step GN-inversion bias
        # accumulate over the march into a T_EM asymptote lag. Tight -> the scalar EM GN is driven to
        # ~machine each step. Only touches noise-free species (none in phi4/best).
        self.noisefree_atol = noisefree_atol
        self.noisefree_rtol = noisefree_rtol
        self.c_mc = c_mc  # noise-interlock factor on the L-inf scale
        # CFL guard: reject a step whose Fisher-Rao length (relative move of the fitted g=y^2 f in the
        # solver's own metric) exceeds this (None -> off). See _cfl_step.
        self.cfl_guard = cfl_guard
        # Single-run telemetry collector (always present; the experiment owns and persists it). Each
        # run_step opens a slot (begin_step) and records its per-step / per-Picard curves into it; a
        # direct-construction test gets a throwaway instance.
        self.tel = telemetry if telemetry is not None else Telemetry(len(self.particles))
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
        batch = self.batchsize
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
        # fit residual against the noise-free tol scale sc = noisefree_atol + noisefree_rtol|g| instead.
        out = []
        for j, p in enumerate(self.particles):
            if float(stds[j].reshape(-1).abs().max()) <= self.eps:
                p_hat = (p.fit_quantity(rho_s, ys[j]) if p_hats is None else p_hats[j]).reshape(-1)
                r = p_hat - g_targets[j].reshape(-1)
                sc = self.noisefree_atol + self.noisefree_rtol * g_targets[j].reshape(-1).abs()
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
        if not getattr(p, "supports_pins", False):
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
        g_power = getattr(p, "g_power", 1)
        if g_power == 1:
            return g
        E = p.get_energy(y.reshape(-1)).reshape(-1).clamp(min=self.eps)
        return g * E ** (1 - g_power)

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
            if not getattr(p, "supports_pins", False):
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
        if self._debias_pin:
            # <E>_t is a self-normalized IS ratio sum(E t/q)/sum(t/q); its leading O(1/B) delta-method
            # bias is one-signed and, pinned every near-equilibrium step, accumulates into a slow e/e0
            # walk. Subtract the delete-half jackknife estimate of that bias (Ebar_t is exactly the
            # a_full the estimator returns) -> residual O(1/B^2). Pure estimator accuracy.
            _, bias, _ = self._jackknife_ratio(inv_q * E * t, inv_q * t)
            Ebar_t = Ebar_t - bias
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
        off -> None). The 6th element is a fresh-Fisher-weight closure w_fn(g) = 1/(q*g): the line
        search re-evaluates it at each backtracking candidate instead of the `weights` frozen at the
        pre-step state, fixing the stale-weight bias during a fast transient (q is theta-independent
        within the iteration, so this is free)."""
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
    def _pin_load(self, rho_s, ys, g_targets):
        """Species-0 pin-load: the fraction of the fit residual lying along the number / energy pin
        direction u in the W-metric (a cosine; large -> the shape solve left number/energy on the
        table for the exact 1-D pin to absorb). Returns (pin_load_n, pin_load_E), or (None, None)
        when the species has no eta channel. Computed independent of pin_number/pin_energy."""
        j, p = 0, self.particles[0]
        if not getattr(p, "supports_pins", False):
            return None, None
        y = ys[j].reshape(-1)
        g_native = p.fit_quantity(rho_s, y).reshape(-1).detach()
        q = self._sampling_density(p, y)
        w = self._fresh_fisher(q, g_native)  # NATIVE Fisher weight (stays pure at any g_measure)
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
        pin_load_n = float((w * u_n * r).sum()) / math.sqrt(max(uu_n, self.eps) * max(rr, self.eps))
        uu_E = float((w * u_E * u_E).sum())
        pin_load_E = float((w * u_E * r).sum()) / math.sqrt(max(uu_E, self.eps) * max(rr, self.eps))
        return pin_load_n, pin_load_E

    @torch.no_grad()
    def _snr_by_species(self, live_steps):
        # per-species median per-sample z-score of C/H vs 0 (|step_term|/std; the y^2 factor cancels).
        # Under detailed balance the mean is consistent with zero -> median ~ 0.67; under real drift >> 1.
        # Kept per-species (not species-pooled) so one resolvable species is never outvoted by another.
        return [float((s.step_term.abs() / s.std.clamp(min=self.eps)).median()) for s in live_steps]

    @torch.no_grad()
    def _shape_freeze_bit(self, step, dlogx):
        # True when this species' representative stiffness h*kappa exceeds shape_freeze_hk: it is deep
        # in collisional equilibrium (net flux -> 0, damped by Patankar 1/(1+h*kappa)). A STABLE
        # detailed-balance detector -- does not flicker like the per-sample snr diagnostic.
        if self.shape_freeze_hk is None or getattr(step, "kappa", None) is None:
            return False
        return float((dlogx * step.kappa).median()) > self.shape_freeze_hk

    def _push_em_frozen(self, nu_steps, dlogx):
        # Tell the EM sink which neutrinos to DROP from Q = sum_j flux_j before it assembles the source:
        # a shape-frozen neutrino (deep equilibrium) has RAW MC flux that is noise and must not
        # random-walk T_EM. EM is marched last, so nu_* hold exactly the neutrino entries. Keyed on the
        # STABLE h*kappa shape-freeze bit.
        bits = [self._shape_freeze_bit(s, dlogx) for s in nu_steps]
        self.bath.set_frozen_neutrinos({self.ips[k] for k in range(len(nu_steps)) if bits[k]})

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
    def _record_flux(self, rho_s, ys, stages, g_targets, g_minuses, frozen=None):
        """Record the per-step MC-flux telemetry (axes B/E) into self.tel and RETURN the species-0
        injected-moment tuple (inj_n, inj_n_se, inj_E, inj_E_se) for run_march's selection-bias
        accounting (this quantity is NOT itself a stored curve).

        `stages` are the fresh-stage CollisionStepTerm (s_n). Records: rate_n/E (+se, the raw
        collision-flux estimator, renamed from flux), jack_n/E, joint_rate_n/E (+se, num/den
        concatenated across LIVE species before the ratio -- the only channels that see cross-species
        transfer; recorded only for n_species>1), and shadow_n/E (+se, the rate recomputed on one
        independent outer redraw -- the sole extra collision eval per step, feeding the plot-time
        is_stable discriminator). No extra collision evals beyond the single shadow redraw."""
        tel = self.tel
        qs = [self._sampling_density(p, ys[jj].reshape(-1)) for jj, p in enumerate(self.particles)]
        Es = [p.get_energy(ys[jj].reshape(-1)).reshape(-1) for jj, p in enumerate(self.particles)]
        # A frozen species injects nothing this step (held params leave g at g_minus while the target
        # still carries the below-resolution drift), so pooling its (t-gm)/q into the joint channels is
        # a spurious drift artifact. Exclude frozen species from the joint pool.
        live = [jj for jj in range(len(self.particles)) if not (frozen and frozen[jj])]

        j, p = 0, self.particles[0]
        q, E = qs[j], Es[j]
        gm = g_minuses[j].reshape(-1)
        s = stages[j].step_term.reshape(-1)
        t = g_targets[j].reshape(-1)
        one = torch.ones_like(E)
        inj_tuple = {}
        for c, h in (("n", one), ("E", E)):
            F, se = self._ratio_flux(h, s / q, gm / q)  # fresh-stage collision flux (rate)
            tel.rec(f"rate_{c}", F)
            tel.rec(f"rate_{c}_se", se)
            if (
                0 in live
            ):  # applied integrator increment (0 for a frozen species -> nothing applied)
                inj, ise = self._ratio_flux(h, (t - gm) / q, gm / q)
            else:
                inj, ise = 0.0, 0.0
            inj_tuple[c] = (inj, ise)
        # jackknife ratio-bias, as a RELATIVE bias (bias/|a_full|) so jack_n/jack_E are dimensionless
        a_n, jack, jse = self._jackknife_ratio(t / q, gm / q)
        tel.rec("jack_n", jack / max(abs(a_n), self.eps))
        a_E, jackE, _ = self._jackknife_ratio(E * t / q, t / q)
        tel.rec("jack_E", jackE / max(abs(a_E), self.eps))

        # shadow: the rate recomputed on ONE independent outer draw at the same state (always on).
        y2 = self._draw_outer(p, 1).reshape(-1).detach()
        q2 = self._sampling_density(p, y2)
        g2 = p.fit_quantity(rho_s, y2).reshape(-1).detach()
        s2 = self.bath.get_collision_step_term(
            y2, self.nsamples, ip=self.ips[j], accumulate=self.accumulate_nsamples
        ).step_term.reshape(-1)
        E2 = p.get_energy(y2).reshape(-1)
        for c, h in (("n", torch.ones_like(E2)), ("E", E2)):
            F, se = self._ratio_flux(h, s2 / q2, g2 / q2)
            tel.rec(f"shadow_{c}", F)
            tel.rec(f"shadow_{c}_se", se)

        # joint cross-species rate: per-species num/den concatenated (not averaged) before the ratio;
        # for n_species==1 identical to rate_*, so recorded only when there is transfer to probe.
        if len(self.particles) > 1 and live:
            s_over_q = torch.cat([stages[jj].step_term.reshape(-1) / qs[jj] for jj in live])
            g_over_q = torch.cat([g_minuses[jj].reshape(-1) / qs[jj] for jj in live])
            E_all = torch.cat([Es[jj] for jj in live])
            for c, h in (("n", torch.ones_like(E_all)), ("E", E_all)):
                F, se = self._ratio_flux(h, s_over_q, g_over_q)
                tel.rec(f"joint_rate_{c}", F)
                tel.rec(f"joint_rate_{c}_se", se)

        return (inj_tuple["n"][0], inj_tuple["n"][1], inj_tuple["E"][0], inj_tuple["E"][1])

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

    def _rec_iter_diag(self, info, redchi2, fres, sval, madnis_diag):
        # Record this Picard iteration's fit/conditioning (axis D) into the telemetry slot's ragged
        # per-iteration trajectories. Optimizer diagnostics are folded worst-species; the *_s{j}
        # variants keep the per-species split for the neutrino/EM panels (n_species>1).
        tel = self.tel
        tel.rec_iter("redchi2", redchi2)
        tel.rec_iter("fres", fres)
        tel.rec_iter("sval", sval)
        tel.rec_iter("step_scale", self._fold(info, "step_scale", lambda v: float(sum(v) / len(v))))
        smax = self._fold(info, "sigma_max", max)
        smin = self._fold(info, "sigma_min", min)
        tel.rec_iter("cond", (smax / smin) if (smax and smin and smin > 0) else None)
        tel.rec_iter("rank_kept", self._fold(info, "rank", lambda v: int(min(v))))
        tel.rec_iter("rank_trunc", self._fold(info, "n_truncated", lambda v: int(max(v))))
        tel.rec_iter(
            "tr_norm",
            self._fold(info, "metric_norm_sq", lambda v: math.sqrt(float(sum(v)))),
        )
        tel.rec_iter("tr_scale", self._fold(info, "scale", lambda v: float(min(v))))
        tel.rec_iter("tr_capped", self._fold(info, "cap_active", lambda v: float(any(v))))
        for j, ss in enumerate(self._by_species(info, "step_scale")):
            tel.rec_iter(f"step_scale_s{j}", ss)
        for j, rk in enumerate(self._by_species(info, "rank")):
            tel.rec_iter(f"rank_kept_s{j}", rk)
        tel.rec_iter(
            "madnis_loss_pre",
            self._fold_madnis(madnis_diag, "loss_pre", lambda v: float(sum(v) / len(v))),
        )
        tel.rec_iter(
            "madnis_loss_post",
            self._fold_madnis(madnis_diag, "loss_post", lambda v: float(sum(v) / len(v))),
        )
        tel.rec_iter(
            "madnis_gnorm",
            self._fold_madnis(madnis_diag, "gnorm", lambda v: float(sum(v) / len(v))),
        )
        tel.rec_iter(
            "madnis_step_scale",
            self._fold_madnis(madnis_diag, "step_scale", lambda v: float(sum(v) / len(v))),
        )
        tel.rec_iter("madnis_rank", self._fold_madnis(madnis_diag, "rank", lambda v: int(min(v))))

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

    def run_step(self, logx_minus, logx_new, old_solutions=None, dlogx_prevs=None):
        """One logx-step. Warm-starts from the live (logx_minus) params; on exit they are the logx_new
        solution. `old_solutions` is `[FrozenSolution list at g_{n-1}, at g_{n-2}]` (newest first;
        missing/short -> self-start one rung lower) and `dlogx_prevs` the parallel `[h_n, h_{n-1}]`,
        for multistep schemes (BDF2, CrankNicolson). Returns a compact control-flow dict {flag,
        reason, converged, iters, fres, err, cfl, dn, dE, frozen, solution_carry, pin_skipped,
        telemetry_inj}; every metric curve is recorded into self.tel (opened here via begin_step).
        Converged when the inner Picard loop accepts (flag healthy/noop) and -- when an embedded
        estimate is available and tol is set -- the local error is within tolerance. `reason` names
        which criterion fired (drift | n-conv | mc-floor | plateau | diverged | max-iters | cfl);
        `dn`/`dE` are this step's per-species relative moment deltas (exact quadrature, no MC);
        `telemetry_inj` is the species-0 injected-moment tuple for run_march's selection-bias
        accounting (not itself a stored curve)."""
        self.tel.begin_step()  # a retry re-opens: only the committed attempt reaches the curves

        def _at(lst, k):
            return lst[k] if lst is not None and len(lst) > k else None

        old_solution, old_solution2 = _at(old_solutions, 0), _at(old_solutions, 1)
        dlogx_prev, dlogx_prev2 = _at(dlogx_prevs, 0), _at(dlogx_prevs, 1)
        rho_coll = self._rho(self.batchsize)  # collision batch (B=Ns; the collision requires it)
        rho_s = rho_coll  # fit/GN/pin/telemetry share the single outer batch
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
        flag, reason, used, val, sval, mse = None, None, 0, math.inf, math.inf, math.inf
        sval_hist, sval0 = [], None  # windowed plateau tracker (see the exit block)
        n_prev, n_conv, dn_iter = None, 0, None  # n-movement tracker (drives the n_tol exit)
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
            # One outer batch (B=Ns) per species, from the resolved measure.
            ys, g_targets, stds, errs, g_minuses, live_steps = [], [], [], [], [], []
            for j, p in enumerate(self.particles):
                # EM-sink energy consistency: before the EM species' source subtracts Q over the
                # neutrinos, drop any FROZEN neutrino's held flux (it absorbs 0). EM is marched last,
                # so live_steps/g_minuses/ys here hold exactly the neutrino entries assembled so far.
                if getattr(self.bath, "em_marched", False) and self.ips[j] == self.bath._em_ip:
                    self._push_em_frozen(live_steps, dlogx)
                y_c = self._draw_outer(p, 1).reshape(-1).detach()  # (Ns,) outer momenta
                broadcast_(y_c)  # multi-GPU: all ranks integrate the SAME outer points
                live = self.bath.get_collision_step_term(
                    y_c, self.nsamples, ip=self.ips[j], accumulate=self.accumulate_nsamples
                )
                g_minus = self._g_minus(p, rho_coll, y_c, params_minus[j], consts_minus[j])
                # solution-history: g_{n-1}/g_{n-2} at the resampled y, from the carried frozen
                # snapshots (params + consts) -- no old-time collision evaluation, no interpolation.
                g_minus2 = (
                    self._g_minus(p, rho_coll, y_c, old_solution[j].params, old_solution[j].consts)
                    if (self.scheme.n_prev_solutions >= 1 and old_solution is not None)
                    else None
                )
                g_minus3 = (
                    self._g_minus(
                        p, rho_coll, y_c, old_solution2[j].params, old_solution2[j].consts
                    )
                    if (self.scheme.n_prev_solutions >= 2 and old_solution2 is not None)
                    else None
                )
                # Semi-implicit (Patankar) solve: hand the scheme the own-leg relaxation rate kappa
                # and g_live = the fit value the live collision was evaluated at (current iterate,
                # same g_p units as g_minus/step_term), so it can rearrange to the contractive point.
                if self.use_patankar:
                    kappa = live.kappa
                    g_live = p.fit_quantity(rho_coll, y_c).reshape(-1).detach()
                else:
                    kappa = g_live = None
                g_target, std, err = self.scheme.build(
                    g_minus,
                    live,
                    dlogx=dlogx,
                    g_minus2=g_minus2,
                    dlogx_prev=dlogx_prev,
                    g_minus3=g_minus3,
                    dlogx_prev2=dlogx_prev2,
                    kappa=kappa,
                    g_live=g_live,
                )
                ys.append(y_c)
                g_targets.append(g_target)
                stds.append(std)
                errs.append(err)
                g_minuses.append(g_minus)
                live_steps.append(live)

            weights_list, qs_list, ess_list, pre_gn = [], [], [], []
            for j, p in enumerate(self.particles):
                w_j, g_pre_j, q_j = self._weights_and_pre_gn(p, rho_s, ys[j])
                ess_list.append(self._ess_last)
                weights_list.append(w_j)
                qs_list.append(q_j)
                if getattr(p, "supports_pins", False):
                    E_j = p.get_energy(ys[j]).reshape(-1)
                    # NUMBER units, matching _pin_solve's post_gn_n/post_gn_E baseline
                    g_pre_n = self._to_number_units(p, ys[j], g_pre_j)
                    pre_gn.append(
                        (float((g_pre_n / q_j).sum()), float((E_j * g_pre_n / q_j).sum()))
                    )
                else:
                    pre_gn.append(None)
            self._warn_low_ess(ess_list)

            # snr diagnostic: per-species median per-sample |C/H|/std (recorded per species at exit,
            # step log + stepping.pdf); does not gate a freeze.
            snr_by = self._snr_by_species(live_steps)

            # FREEZE: a species past shape_freeze_hk is deep in equilibrium (mixture can't represent
            # its local g_eq, so the shape GN would thrash). Hold its shape out of the GN/live_idx while
            # its (T, mu) pins stay live. Decided once at it==0 and held. `frozen` stays all-False (the
            # fitter reaches the MC floor on its own; see the mc-floor exit below).
            if it == 0:
                frozen = [False] * len(self.particles)
                shape_frozen = [
                    self._shape_freeze_bit(live_steps[j], dlogx) for j in range(len(self.particles))
                ]
                gn_frozen = list(shape_frozen)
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
            # fixed point); redchi2 (`val`) stays noisy at the expressivity floor in freeze-out. Reject
            # only on divergence (non-contractive Picard -> sval grows past div_factor*sval0) or the cap.
            if self.n_tol is not None and n_conv >= self.patience:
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
            self._rec_iter_diag(info, val, mse, sval, madnis_diag)
            if flag is not None:  # accepted (noop/healthy) or rejected (stall): theta left in place
                break
            it += 1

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
        if accepted:
            err = self._error_norm(errs, g_minuses, stds, live_idx=live_idx)
            # A noop (drift below MC resolution) is trivially accurate -- never reject it on a noisy err.
            if (
                flag != "noop" and self.tol is not None and err is not None
            ):  # accuracy floor (CN err)
                accepted = err <= self.tol
            # Fisher-Rao move-length cap (all exits, incl. noop): a runaway or stiff-tail creep shows
            # up as a huge relative move of g=y^2*f, which cfl already measures -- reject and retry at a
            # smaller dlogx.
            if self.cfl_guard is not None and cfl is not None and cfl > self.cfl_guard:
                accepted = False
                flag, reason = self._sync_flag(flag, "cfl")  # multi-GPU: every rank agrees

        # --- step-level telemetry (recorded into the open slot; not returned) ---------------------
        tel = self.tel
        inj_tuple = None
        if ys:
            # E-axis: per-species solve-motion (gn) + pin motion summed over the step's Picard
            # iterations, and their number/energy-share-weighted joint totals (only meaningful for
            # n_species>1, but cheap to always compute for the recording gate below).
            tel.rec_species("solve_mot_n", list(gn_n_sum))
            tel.rec_species("solve_mot_E", list(gn_E_sum))
            tel.rec_species("pin_n", list(pin_n_sum))
            tel.rec_species("pin_E", list(pin_E_sum))
            tel.rec_species("drift_n", dn)
            tel.rec_species("drift_E", dE)
            if len(self.particles) > 1:
                n_tot0 = sum(abs(v) for v in n_old) or self.eps
                e_tot0 = sum(abs(v) for v in e_old) or self.eps
                rng = range(len(self.particles))
                tel.rec("joint_solve_mot_n", sum(abs(n_old[j]) * gn_n_sum[j] for j in rng) / n_tot0)
                tel.rec("joint_solve_mot_E", sum(abs(e_old[j]) * gn_E_sum[j] for j in rng) / e_tot0)
                tel.rec("joint_pin_n", sum(abs(n_old[j]) * pin_n_sum[j] for j in rng) / n_tot0)
                tel.rec("joint_pin_E", sum(abs(e_old[j]) * pin_E_sum[j] for j in rng) / e_tot0)
            # B-axis reliability (from the exit-iterate Fisher weights) + snr, per species.
            tel.rec_species("ess", ess_list)
            tel.rec_species("tail_k", [pareto_k(w) for w in weights_list])
            tel.rec_species("max_share", [max_share(w) for w in weights_list])
            tel.rec_species("snr", snr_by)
            # B/E flux telemetry (rate/jack/joint_rate/shadow); returns the species-0 inj tuple.
            inj_tuple = self._record_flux(
                rho_s, ys, live_steps, g_targets, g_minuses, frozen=frozen
            )
            # E-axis pin load (residual overlap with the pin direction, species-0).
            pin_load_n, pin_load_E = self._pin_load(rho_s, ys, g_targets)
            tel.rec("pin_load_n", pin_load_n)
            tel.rec("pin_load_E", pin_load_E)
            # F-axis per-species freeze diagnostics.
            tel.rec_species("shape_frozen", shape_frozen)
            tel.rec_species(
                "hkappa",
                [
                    float((dlogx * s.kappa).median())
                    if getattr(s, "kappa", None) is not None
                    else None
                    for s in live_steps
                ],
            )
        # scalar step meters (axes C/D/F).
        tel.rec("fres", mse)
        tel.rec("sval", sval)
        tel.rec("err", err)
        tel.rec("cfl", cfl)
        tel.rec("iters", used)
        tel.rec("flag", flag)
        tel.rec("reason", reason)
        tel.rec("converged", accepted)

        pin_skipped = bool(self._eta_skipped[0]) if self.particles else False
        return {
            "flag": flag,
            "reason": reason,
            "converged": accepted,
            "iters": used,
            "fres": mse,  # normalized fit residual at exit (kept for control-flow tests/logging)
            "err": err,
            "cfl": cfl,
            "dn": dn,  # per-species relative moment deltas this step (exact quadrature, no MC)
            "dE": dE,
            "frozen": frozen,
            "solution_carry": solution_carry,
            "pin_skipped": pin_skipped,  # species-0 pin-skip flag (no leverage) for the event log
            "telemetry_inj": inj_tuple,  # species-0 (inj_n, se, inj_E, se) for selection-bias; not a curve
        }
