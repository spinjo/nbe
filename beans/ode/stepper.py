"""Implicit x-step solved by a Picard loop of natural-gradient iterations.

The collision is re-evaluated at the live iterate each Picard pass; the integrator scheme
(implicit Euler / Crank-Nicolson / BDF2) sets how the live + frozen-old-node terms assemble the
target. Couples N species jointly (shared Hubble + each leg's f); a single particle is treated as N=1.

Each Picard iteration exits into one of four flags: `noop` (converged on the first iterate),
`healthy` (accepted), `stall` (non-contractive -> reject), `cap` (hit `max_iters` -> reject); the
post-loop `err` and `cfl` gates can still turn an accepted iterate into a rejected step.
`min_iters` floors every accept except `fixed_iters`, which is unconditional by design. In
freeze-out the mixture can't fit the collision to full MC precision, so the solve plateaus above the
noise floor rather than reaching chi2_acc; that plateau is accepted. SNR (|C/H|/std) is a reported
diagnostic, not an acceptance gate.

THE THREE RESIDUAL METRICS. All three reduce the same per-sample residual r = fit - g_target,
maxed over species (the slowest horse sets the pace); they differ only in what they divide by, and
each one gates a different criterion. `_residual_metrics` builds all three in one pass.

  redchi2  ROBUST REDUCED CHI^2, r in MC-NOISE units. Noisy species: median_i(z_i^2)/median(chi^2_1)
           with z = r/max(err_std, weight_rel_floor*max err_std) and median(chi^2_1) = 0.454936, so
           a residual at the noise floor reads ~1. A noise-free species (max|err_std| <= eps) has no
           MC floor to divide by and takes mean_i((r/sc)^2) on the noise-free scale instead.
           GATES `mc-floor`: accept once redchi2 <= chi2_acc (1.2), i.e. the bulk residual has
           reached the MC noise -- "cannot do better with this many samples".
  sval     FISHER-WEIGHTED MEAN SQUARED RESIDUAL, sum_i w_i r_i^2 / Ns with w = 1/(q*g) -- the
           optimizer's own objective up to the reduction, and UNNORMALIZED (no tolerance scale), so
           only its RELATIVE motion is meaningful. Unlike redchi2 it descends smoothly and flattens
           at the fixed point.
           GATES `plateau`: accept once the TOTAL relative drop of sval over the last
           `plateau_patience` iterates is <= eta_plateau (0.05) -- "will not do better with this
           much capacity" (_windowed_plateau). Also gates the `diverged` reject via div_factor.
  fres     r in LOCAL-ERROR-TOLERANCE units: mean_i((r/sc)^2) with the per-species convergence scale
           sc = atol + rtol*|g_minus| + c_mc*err_std (_conv_scale). That is EXACTLY the scale
           _error_norm builds for the embedded truncation error, so sqrt(fres) and `err` are the
           same WRMS quantity and are directly comparable: sqrt(fres) is the solve's contribution to
           the step error, `err` the scheme's. Reported as the step meter `fres`; also the
           dimensionless "outside the tolerance band" half of the `diverged` reject (div_fres).
           GATES `tol-conv`: accept once sqrt(fres) <= inner_tol*err. Because both sides carry the
           same sc the scale cancels, leaving the scale-free ratio "solve residual / predictor
           error" -- the kappa*tol rule of SUNDIALS / DASSL / RADAU with the scheme's own error in
           place of the tolerance. Off (None) by default.

Measured on production runs, sqrt(fres) at exit is ~1e-3 (best/phi4) to ~1e-2 (neff) against
pi.tol = 1.0, and 1e-2 of `err` on neff -- i.e. wherever the step is accuracy-limited the Picard
loop drives the residual ~2 decades tighter than the step can use, because the shipped exits are
anchored to the MC noise floor (`mc-floor`) or the capacity floor (`plateau`), never to the error
being committed. `inner_tol` is the opt-in exit that closes that gap."""

import math
import time

import torch
import torch.func

from beans.distributed import (
    broadcast_,
    broadcast_floats,
    broadcast_int,
    broadcast_module_,
    is_master,
)
from beans.logger import LOGGER

from ..conditioning import legendre_features
from ..estimators import ess, jackknife_ratio, max_share, pareto_k, ratio_flux
from ..natgrad.moments import MomentChannel
from ..particle import G_MEASURE_POWERS
from ..stratified import sample_stratified
from ..telemetry import REASONS, Telemetry
from .schemes import FrozenSolution, SchemeInputs

# below this fraction of the outer batch a single heavy draw can swing a committed step; advisory
_ESS_WARN_FRAC = 0.1


class ODEStepper:
    # backtracking ladder of the moment solve: accept an alpha only if it halves max|r| outright,
    # else roll the whole move back (see _moment_solve)
    _MOMENT_BACKTRACKS = 12
    _MOMENT_MIN_DROP = 0.5
    _MEM_POLL_EVERY = (
        10  # committed steps between GPU-memory telemetry samples (mem_get_info syncs)
    )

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
        inner_tol=None,
        div_factor=5.0,
        div_fres=1.0,
        fixed_iters=None,
        min_iters=0,
        chi2_acc=1.2,
        eta_plateau=0.05,
        plateau_patience=3,
        conv_patience=1,
        weight_rel_floor=1e-4,
        pin_number=True,
        pin_energy=True,
        debias_pin=False,
        moment_iters=6,
        moment_tol=1e-8,
        moment_cfl=1.0,
        moment_rcond=1e-6,
        moment_on_noop=True,
        moment_on_exit=False,
        moment_rho_order=1,
        rho_sampler=None,
        tol=None,
        atol=1e-6,
        rtol=1e-3,
        noisefree_atol=1e-12,
        noisefree_rtol=1e-10,
        c_mc=2.0,
        cfl_guard=None,
        telemetry=None,
        stratified=False,
        use_patankar=True,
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
        self.rho0 = rho0  # (1, num_rho) reference control point
        # draws the step's outer control points instead of replicating rho0; a disabled sampler
        # normalizes to None so the single-control-point path stays free of its per-step overhead
        self.rho_sampler = rho_sampler if getattr(rho_sampler, "enabled", False) else None
        self.batchsize = batchsize  # Ns outer samples
        self.nsamples = nsamples  # inner MC samples for the collision integral
        self.accumulate_nsamples = (
            accumulate_nsamples  # inner-MC chunks averaged per collision (noise/sqrt)
        )
        self._ess_warned = False  # rate-limit the low-ESS advisory to once per march
        # inner_tol: INNER/OUTER TOLERANCE COUPLING. Accept once sqrt(fres) <= inner_tol * err for
        # `conv_patience` iterates -- the kappa*tol rule every production implicit-ODE code
        # (SUNDIALS, DASSL, RADAU) stops its Newton iteration on, with the SCHEME'S OWN embedded
        # error in place of the tolerance. Both sides go through _conv_scale, so atol, rtol AND the
        # c_mc*sigma noise term cancel per species: inner_tol is the pure, scale-free ratio
        # "solve residual / predictor error".
        #
        # Measuring against `err` rather than against pi.tol is what makes it safe. dt is capped by
        # dlogx_max on best/phi4, so err there is ~1e-3 of tol and a residual at 0.1*tol is 100x
        # LARGER than the truncation it is supposed to hide under -- measured, inner_tol=0.03..0.3
        # against pi.tol froze phi4_1 for 27/27 steps. Against `err` the ratio at iteration 0 is
        # ~0.6 (the residual is the step's whole motion, which is what the predictor missed too), so
        # no useful inner_tol can fire before a solve has happened.
        #
        # Its denominator is only a truncation meter while the history snapshots' own fit error is
        # negligible: err/sqrt(fres) at exit is 83x on neff runC (clean) but 1.5x on phi4_1, where
        # the extrapolation mostly differences the previous fits' residuals. Where that ratio is
        # O(1) the criterion declines to fire, which is the intended behaviour -- widening inner_tol
        # to buy savings there would be tuning against fit noise.
        # None -> off (the residual is driven to the MC noise floor or the expressivity floor).
        self.inner_tol = inner_tol
        # fixed_iters: deterministic budget -- exactly this many iterates, accepted unconditionally,
        # so no exit decision conditions on a noise realization. The post-loop err/cfl guards still apply.
        self.fixed_iters = fixed_iters
        # min_iters: APPLIED GN steps before ANY accept may fire (mc-floor/plateau/n-conv/
        # state-conv), so min_iters: 1 forces at least one real step and kills it == 0 noops; the
        # contraction settles before an exit decision is trusted.
        self.min_iters = min_iters
        self.max_iters = max_iters
        self.chi2_acc = (
            chi2_acc  # MC-noise-floor acceptance bound (~1 == bulk residual at MC noise)
        )
        self.eta_plateau = (
            eta_plateau  # min relative solve-loss improvement that counts as progress
        )
        # window length of the plateau test (iters without progress before declaring an
        # expressivity floor) -- note it is also a FLOOR on the iteration count whenever plateau is
        # the operative criterion, since _windowed_plateau needs more than this many samples
        # div_factor / div_fres: the divergence reject. NOT deletable -- _windowed_plateau's test is
        # one-sided (a GROWING solve loss trivially satisfies "improved by less than eta"), so with
        # this branch gone a non-contractive Picard is accepted as an expressivity plateau. Measured:
        # dlogx*lambda = 4 on the linear bath exits `healthy` instead of `cap`.
        self.div_factor = div_factor  # solve-loss growth vs its start that counts as diverging
        # ... AND the residual must be outside the local-error band. Despite the historical name this
        # is dimensionless: fres is already normalized by sc, so fres > 1 means "the fit is worse than
        # the tolerance the step is held to". It excludes a warm start sitting AT the fixed point,
        # where sval0 is at the machine floor and relative growth is meaningless.
        self.div_fres = div_fres
        self.plateau_patience = plateau_patience
        # consecutive confirmations a state-convergence criterion needs. Separate from
        # plateau_patience: a noise-conditioned window needs several samples to outvote the
        # draw-to-draw noise, a threshold on a noise-free movement needs none.
        self.conv_patience = conv_patience
        self.weight_rel_floor = (
            weight_rel_floor  # relative floor on the per-sample redchi2 std denom
        )
        # pin_number / pin_energy: constrain n and/or the intensive <E> to the target's, instead of
        # letting a naive joint fit distort these weak, near-degenerate directions. The shape GN step
        # is made exactly moment-free (MomentChannel.neutralize) and the moments are resolved by a
        # rank-k solve in theta-space (_moment_solve) built only from autodiff moment gradients --
        # so it is parametrization-agnostic (direct params, MLP head, equilibrium (T, mu) alike).
        self._do_number = pin_number
        self._do_energy = pin_energy
        self._pin_on = pin_number or pin_energy
        # debias_pin: subtract the leading O(1/B) self-normalized ratio bias from the energy pin target
        # <E>_t (delete-half jackknife). Off by default.
        self._debias_pin = debias_pin
        self.moment_iters = moment_iters  # chord-Newton residual refreshes (one forward each)
        self.moment_tol = moment_tol  # relative moment residual for early exit
        self.moment_cfl = moment_cfl  # Fisher-Rao cap on one moment move (see MomentChannel.step)
        self.moment_rcond = moment_rcond  # relative eigenfilter on the k x k moment Gram, NOT on F
        self.moment_on_noop = moment_on_noop  # run the moment solve on a noop exit too (see _step)
        # moment_on_exit: run the moment solve on the accepted TERMINAL iterate too, so the state
        # and the flux committed to the EM sink (_push_committed_flux) are from the same iterate.
        self.moment_on_exit = moment_on_exit
        # K Legendre coefficients of a moment's error curve over the prior that the pin matches; a
        # plain IS sum over many control points would pin only the prior average. K=1 == that sum.
        # A per-axis sequence builds the tensor-product basis (conditioning.legendre_features).
        ks = [moment_rho_order] if isinstance(moment_rho_order, int) else list(moment_rho_order)
        assert all(int(k) >= 1 for k in ks), "moment_rho_order must be >= 1"
        self.moment_rho_order = int(ks[0]) if len(ks) == 1 else [int(k) for k in ks]

        # embedded-error acceptance (CN); tol=None -> accept on the exit flag alone (Euler/fixed/adaptive)
        self.tol = tol
        self.atol = atol
        self.rtol = rtol
        # noise-free convergence scale (std ~ 0 species): sc = noisefree_atol + noisefree_rtol*|g|.
        # Separate from the global atol, which can be ~|g| for such a species; tight enough that the
        # fit is driven to ~machine precision each step. Only touches noise-free species.
        self.noisefree_atol = noisefree_atol
        self.noisefree_rtol = noisefree_rtol
        self.c_mc = c_mc  # noise-interlock factor on the L-inf scale
        # CFL guard: reject a step whose Fisher-Rao length (relative move of the fitted g=y^2 f in the
        # solver's own metric) exceeds this (None -> off). See _cfl_step.
        self.cfl_guard = cfl_guard
        # Single-run telemetry collector (always present; the experiment owns and persists it). Each
        # run_step opens a slot (begin_step) and records its per-step / per-Picard curves into it; a
        # direct-construction test gets a throwaway instance.
        self.tel = telemetry or Telemetry(len(self.particles), batchsize=batchsize)
        # The outer-batch importance density follows each particle's own g_measure (eta draws
        # q propto y^2 f; number/energy draw the matching E^(p-1)-tilted q_power), so the IS-moment
        # estimate is unbiased with machine-zero variance at the fitted moment.
        # stratified: draw the outer batch by exact stratified inverse-CDF (beans.stratified) instead
        # of iid, same density but lower variance at equal B; falls back to iid without a stratified_law().
        self._stratified = stratified
        # per-species moment-channel diagnostics (realized relative dn / d<E>, the move's Fisher-Rao
        # length, and the refusal flag), refreshed by _moment_solve each stepping iteration.
        self._mom_dn = [0.0] * len(self.particles)
        self._mom_dE = [0.0] * len(self.particles)
        self._mom_len = [0.0] * len(self.particles)
        self._mom_skipped = [False] * len(self.particles)
        # per-species IS-moment deltas of the current/last Picard iteration: gn = post-GN - pre-GN
        # (true solve motion), pin = post-moment - post-GN (moment transmission). Set by _moment_solve.
        self._gn_n = [0.0] * len(self.particles)
        self._gn_E = [0.0] * len(self.particles)
        self._pin_n = [0.0] * len(self.particles)
        self._pin_E = [0.0] * len(self.particles)

        self.eps = self.particles[0].eps
        self.n_params = sum(
            p.numel() for part in self.particles for p in part.parameters() if p.requires_grad
        )

        # un-marched equilibrium partners: enter the collision + shared Hubble, so
        # prepared at the resampled rho_s each step, but carry no trained params (kept out of the batch)
        bath_particles = bath.particles
        marched = {id(p) for p in self.particles}
        self._extra_particles = (
            [p for p in bath_particles if id(p) not in marched] if bath_particles else []
        )

    def _rho(self, n):
        if self.rho_sampler is None:
            return self.rho0.expand(n, -1)
        rho = self.rho_sampler.sample(n, device=self.rho0.device, dtype=self.rho0.dtype)
        broadcast_(rho)  # multi-GPU: every rank must condition on the SAME control points
        return rho

    def _rho_features(self, rho):
        # (Ns, K) moment-row weights; K=1 -> None, the unweighted rows
        if self.moment_rho_order == 1:
            return None
        return legendre_features(rho, self.moment_rho_order)

    def _g_minus(self, particle, rho, y, params_minus, consts_minus):
        # frozen previous solution y^2*f; functional_call substitutes params without touching the live ones
        def f(r, yy):
            return torch.func.functional_call(particle, params_minus, (r, yy, *consts_minus))

        return torch.func.vmap(f)(rho, y).detach()

    def _resolve_measure(self, particle):
        # the OUTER measure is the particle's own g_measure (toy doubles without one default to "number")
        return particle.g_measure

    @torch.no_grad()
    def _draw_outer(self, particle, n_per_row):
        # n_per_row outer momenta per control point (NOT self.nsamples, the inner-MC budget). Both
        # paths are pure functions of the live state, so _sampling_density recomputes the matching
        # density -- no draw-time log_q threading needed. sample_stratified dispatches on measure
        # itself and falls back to plain iid when the particle declares no stratified_law.
        measure = self._resolve_measure(particle)
        if self._stratified:
            return sample_stratified(particle, n_per_row, measure=measure, return_log_q=False)[0]
        power = G_MEASURE_POWERS[measure]
        if power == 0:
            return particle.sample(n_per_row)[0]
        return particle.sample_outer(n_per_row, power=power)[0]

    @torch.no_grad()
    def _sampling_density(self, particle, y):
        # q: sampling density per outer point (the density y were DRAWN from). get_log_prob pairs a
        # 1-D y diagonally (each y_i at its own control point). Under a power-tilted measure
        # (q_power propto y^2 E^(power-1) f), outer_log_prob applies the exact E^power/<E^power> factor.
        power = G_MEASURE_POWERS[self._resolve_measure(particle)]
        lp = particle.get_log_prob(y) if power == 0 else particle.outer_log_prob(y, power=power)
        return lp.reshape(-1).exp().detach()

    @staticmethod
    def _weight_quantity(particle, g, y):
        # the particle's POSITIVE weight quantity (AbstractParticle.weight_quantity)
        return particle.weight_quantity(g, y)

    @staticmethod
    def _limits_step(particle) -> bool:
        # does this species' error / move gate the step size? (AbstractParticle.limits_step)
        return bool(particle.limits_step())

    @staticmethod
    def _moment_floor(particle, kind: str) -> float:
        # positive floor for the relative n/E meters; 0 = unchanged |n| normalization
        return float(getattr(particle, f"{kind}_floor")())

    @torch.no_grad()
    def _fisher_weight(self, m):
        # Fisher-Rao GN weight w = 1/(q*g), shared by the shape GN and the pins: the eta-channel
        # stationarity sum_i w_i g_i r_i = 0 reads sum_i r_i/q_i = 0, the unbiased IS-moment match.
        return 1.0 / m.clamp(min=self.eps)

    def _warn_low_ess(self, ess_list, tail_k_list):
        if self._ess_warned or not ess_list:
            return
        batch = self.batchsize
        min_ess = min(ess_list)
        if min_ess < _ESS_WARN_FRAC * batch:
            self._ess_warned = True
            max_k = max((k for k in tail_k_list if math.isfinite(k)), default=float("nan"))
            LOGGER.warning(
                "Low collision-flux ESS: min ess=%.1f of %d outer samples (%.1f%%), max tail_k=%.2f; "
                "a few draws carry the committed step. Widen the proposal's tail coverage -- at "
                "tail_k>=1 the weight mean is infinite and ess does NOT grow with training.batchsize.",
                min_ess,
                batch,
                100.0 * min_ess / max(batch, 1),
                max_k,
            )

    @torch.no_grad()
    def _weights_and_pre_gn(self, particle, rho_s, y, q=None):
        # Fisher-Rao GN fit weights w = 1/(q*g), plus (g, q) -- the pre-GN IS-moment inputs -- from
        # the same forward pass, so the pre-GN checkpoint costs zero extra fit_quantity calls.
        # q: the density y was drawn from; None reads it at the live prepared state.
        # weight_quantity is a pure passthrough for every ordinary species; a SIGNED one substitutes
        # its positive envelope, keeping w = 1/(q*.) (and every downstream sum of it) positive.
        if q is None:
            q = self._sampling_density(particle, y)
        g = particle.fit_quantity(rho_s, y).reshape(-1).detach()
        return self._fisher_weight(q * self._weight_quantity(particle, g, y)), g, q

    # median of a chi^2_1 variable: normalizes the robust reduced chi^2 to ~1 at the MC noise floor
    _CHI2_1_MEDIAN = 0.454936

    def _conv_scale(self, g_ref, err_std, noisefree=False):
        """Per-species convergence scale for a tolerance-normalized residual (module docstring).

        Ordinary species: sc = atol + rtol*|g_ref| + c_mc*err_std -- exactly the band _error_norm
        builds for the embedded error, which is what makes sqrt(fres) and `err` comparable. err_std
        is the scheme's DAMPED noise (the plain std overstates it by 1+c*h*kappa and would let the
        chi2 gate accept at iteration 0 wherever the damping is strong).

        A NOISE-FREE species (max|err_std| <= eps, e.g. neff's EM sector) has no MC term to
        interlock against and would stall at ~atol on the global band, so it carries its own much
        tighter (noisefree_atol, noisefree_rtol)."""
        if noisefree:
            return (self.noisefree_atol + self.noisefree_rtol * g_ref.abs()).clamp(min=self.eps)
        return self.atol + self.rtol * g_ref.abs() + self.c_mc * err_std

    def _err_terms(self, errs, g_minuses, err_stds):
        """Per-species mean((err/sc)^2) device scalars for the embedded local-error estimate, or None
        when no estimate exists (a 1st-order scheme, or a multistep self-start rung: `errs` then
        carries a None and the accuracy gate is inactive for that step).

        Species that do not gate the step (limits_step() False) are dropped, so the list can be
        empty. Single-sourced so `err` and `fres` are guaranteed to be the same WRMS quantity in the
        same _conv_scale band -- the whole point of the inner/outer coupling is that their ratio is
        meaningful."""
        if any(e is None for e in errs):
            return None
        return [
            (
                (errs[j].reshape(-1) / self._conv_scale(g_minuses[j].reshape(-1), s.reshape(-1)))
                ** 2
            ).mean()
            for j, s in enumerate(err_stds)
            if self._limits_step(self.particles[j])
        ]

    @torch.no_grad()
    def _residual_metrics(
        self, rho_s, ys, g_targets, g_minuses, err_stds, weights, p_hats=None, errs=None
    ):
        """(redchi2, sval, fres, err, by_species) -- the three residual reductions defined in the
        module docstring, from ONE pass over r = fit - g_target, plus the embedded local error when
        `errs` is supplied. Each is maxed over species, so the slowest horse sets the pace and the
        joint mc-floor exit requires EVERY species at its floor. `by_species` is the (redchi2, fres)
        pair of per-species lists; sval is a bare progress signal, so only its max is recorded.
        `err` is None when no embedded estimate exists.

        Two device fetches (noise-free branch selection, then every metric of every species) rather
        than the four the three separate reductions used to cost -- and `err` rides along in the
        second one instead of paying a third."""
        ps = self.particles
        if not ps:
            return 0.0, 0.0, 0.0, None, ([], [])
        noisefree = [
            v <= self.eps
            for v in torch.stack([s.reshape(-1).abs().max() for s in err_stds]).tolist()
        ]
        chi, sv, fr, counts = [], [], [], []
        for j, p in enumerate(ps):
            p_hat = (p.fit_quantity(rho_s, ys[j]) if p_hats is None else p_hats[j]).reshape(-1)
            r = p_hat - g_targets[j].reshape(-1)
            std = err_stds[j].reshape(-1)
            counts.append(max(r.numel(), 1))
            sv.append((r * r * weights[j].reshape(-1)).sum())
            fr.append(((r / self._conv_scale(g_minuses[j].reshape(-1), std)) ** 2).sum())
            if noisefree[j]:
                sc = self._conv_scale(g_targets[j].reshape(-1), std, noisefree=True)
                chi.append(((r / sc) ** 2).mean())
            else:  # err_std floored relative to its own max
                floor = self.weight_rel_floor * std.max().clamp(min=self.eps)
                z = r / std.clamp(min=floor)
                chi.append((z * z).median())
        n = len(ps)
        et = None if errs is None else self._err_terms(errs, g_minuses, err_stds)
        got = torch.stack(chi + sv + fr + (et or [])).tolist()  # one fetch for everything
        # host arithmetic from here: a device divide differs from the host in the last ulp, and
        # these numbers drive the exit decision
        chi_by = [got[j] if noisefree[j] else got[j] / self._CHI2_1_MEDIAN for j in range(n)]
        fres_by = [got[2 * n + j] / counts[j] for j in range(n)]
        sval = max(got[n + j] / counts[j] for j in range(n))
        err = None if et is None else max((math.sqrt(v) for v in got[3 * n :]), default=0.0)
        return max(chi_by), sval, max(fres_by), err, (chi_by, fres_by)

    @torch.no_grad()
    def _fresh_fisher(self, p, q, g, y):
        # 1/(q*g) recomputed at the post-step g so the pin channel and the shape GN see one metric.
        return self._fisher_weight(q * self._weight_quantity(p, g, y))

    @torch.no_grad()
    def _to_number_units(self, p, y, g):
        # boundary-convert a NATIVE g_measure quantity (g_p = y^2*E^(p-1)*f) to NUMBER units
        # (g_n = g_p*E^(1-p)), so the pin/telemetry moment sums (sum(g/q)==n, sum(E*g/q)==e) stay
        # correct at any g_measure -- the number pin must pin the PHYSICAL n, not whatever p fits.
        # p=1 (default) is an exact no-op.
        g_power = p.g_power
        if g_power == 1:
            return g
        E = p.get_energy(y.reshape(-1)).reshape(-1).clamp(min=self.eps)
        return g * E ** (1 - g_power)

    @torch.no_grad()
    def _moment_functionals(self, p, y, q, h, targets, phi, number=None, energy=None):
        """(k,) row functionals m_k(h) of a NUMBER-units h, in _moment_rows' scaling and column order
        (base row outer, Legendre feature inner).

        number/energy override the configured pin bools exactly as in _moment_rows: the two must
        agree on which rows exist, or ch.step(r) gets a residual of the wrong length."""
        n_t, e_t, ebar_t = targets[0], targets[1], targets[2]
        do_number = self._do_number if number is None else number
        do_energy = self._do_energy if energy is None else energy
        hq = h / q
        base = []
        if do_number:
            base.append(hq / n_t)
        if do_energy and abs(e_t) > self.eps:
            base.append(hq * (p.get_energy(y).reshape(-1) - ebar_t) / e_t)
        if not base:
            return None
        return torch.stack([(b * phi[:, k]).sum() for b in base for k in range(phi.shape[1])])

    @torch.no_grad()
    def _moment_targets(self, p, y, q, t, phi=None):
        """Target IS moments (n_t, e_t, <E>_t, m_t) in NUMBER units, or None without leverage.

        m_t is the (k,) target row functionals for rho-resolved rows; None at K=1, where they are the
        closed pair (1, 0) that _moment_state substitutes directly.

        debias_pin: <E>_t is a self-normalized ratio and carries a leading O(1/B) bias, removed by a
        delete-half jackknife. n_t is a plain sum and must not be touched."""
        tn = self._to_number_units(p, y, t.reshape(-1))
        inv_q = 1.0 / q
        num = inv_q * p.get_energy(y).reshape(-1) * tn
        n_t, e_sum = torch.stack([(inv_q * tn).sum(), num.sum()]).tolist()  # one fetch for both
        if n_t <= self.eps:
            return None
        ebar_t = e_sum / n_t
        if self._debias_pin:
            ebar_t -= jackknife_ratio(num, inv_q * tn)[1]
        targets = (n_t, n_t * ebar_t, ebar_t, None)
        if phi is None:
            return targets
        return targets[:3] + (self._moment_functionals(p, y, q, tn, targets, phi),)

    @torch.no_grad()
    def _moment_rows(self, p, y, q, w, targets, number=None, energy=None, phi=None):
        """Whitened, scale-normalized moment rows c_k = d_k/(s_k*sqrt(w)), (Ns, k) or None.
        number/energy override the configured pin bools (the pin-load telemetry wants both rows).

        d_k acts on the NATIVE fitted g, so the g_power p folds into the row and the pinned
        functionals stay the physical n and <E> at any g_measure:
          number  d_n = E^(1-p)/q                       -> n = sum(g/q) in number units
          energy  d_E = (E^(2-p) - <E>_t*E^(1-p))/q     -> the INTENSIVE <E> = e/n
        The energy row is centered on the target's <E>, so a degenerate spectrum makes it vanish
        rather than turn collinear with the number row and the Gram filter drops it alone.

        phi (Ns, K) replicates each base row once per Legendre feature phi_k(rho), pinning the first
        K coefficients of that moment's error curve over the prior. phi=None is the plain pair."""
        n_t, e_t, ebar_t = targets[0], targets[1], targets[2]
        number = self._do_number if number is None else number
        energy = self._do_energy if energy is None else energy
        g_power = p.g_power
        E = p.get_energy(y).reshape(-1).clamp(min=self.eps)
        d_n = E ** (1 - g_power) / q
        sw = w.sqrt()
        cols = []
        if number:
            cols.append(d_n / (n_t * sw))
        if energy and abs(e_t) > self.eps:
            cols.append((E ** (2 - g_power) / q - ebar_t * d_n) / (e_t * sw))
        if not cols:
            return None
        if phi is None:
            return torch.stack(cols, dim=1)
        return torch.stack([c * phi[:, k] for c in cols for k in range(phi.shape[1])], dim=1)

    @torch.no_grad()
    def _moment_state(self, p, rho_s, y, q, targets, phi=None):
        """(relative residual (k,), n, e, max|residual|) at the live iterate, in the rows' own
        scaling. max|residual| rides along in the same fetch -- the Newton loop needs it every
        iterate and every backtrack."""
        n_t, e_t, ebar_t, m_t = targets
        g = self._to_number_units(p, y, p.fit_quantity(rho_s, y).reshape(-1).detach())
        inv_q = 1.0 / q
        n_dev = (inv_q * g).sum()
        e_dev = (inv_q * p.get_energy(y).reshape(-1) * g).sum()
        if phi is not None:
            if m_t is None:  # both pins off: no rows, so there is no residual to form
                n, e = torch.stack([n_dev, e_dev]).tolist()
                return torch.zeros(0, dtype=g.dtype, device=g.device), n, e, 0.0
            residual = m_t - self._moment_functionals(p, y, q, g, targets, phi)
            n, e, worst = torch.stack([n_dev, e_dev, residual.abs().max()]).tolist()
            return residual, n, e, worst
        n, e = torch.stack([n_dev, e_dev]).tolist()
        # r stays HOST arithmetic: the device divides by a scalar via reciprocal-multiply, which
        # differs from the host in the last ulp, and this residual drives the pin channel
        r = []
        if self._do_number:
            r.append((n_t - n) / n_t)
        if self._do_energy and abs(e_t) > self.eps:
            r.append((ebar_t * n - e) / e_t)  # target: e - <E>_t*n == 0, i.e. <E> == <E>_t
        worst = max((abs(v) for v in r), default=0.0)  # same floats, no extra fetch
        return torch.tensor(r, dtype=g.dtype, device=g.device), n, e, worst

    @torch.no_grad()
    def _relinearize(self, j, p, rho_s, y, q, targets):
        # Re-bind the channel on a fresh Jacobian + Fisher weight at the live theta. q is
        # theta-independent within the iteration (the draw is fixed), so only g and J move.
        g = p.fit_quantity(rho_s, y).reshape(-1).detach()
        w = self._fresh_fisher(p, q, g, y)
        rows = self._moment_rows(p, y, q, w, targets, phi=self._rho_features(rho_s))
        solver = self.optimizer.relinearize(j, rho_s, y, w)
        return MomentChannel(rows, (w * g * g).sum(), rcond=self.moment_rcond).bind(solver)

    @torch.no_grad()
    def _moment_solve(self, rho_s, ys, qs, channels, targets, pre_gn=None):
        """Match each species' (n, <E>) to the target's by a Newton iteration on the bound channel.

        The first iteration reuses the factorization the shape GN already paid for; later ones
        relinearize into a true Newton.

        Safeguards, in order: moment_cfl caps one move's Fisher-Rao length, then alpha is halved
        until max|r| clears _MOMENT_MIN_DROP. A move that never clears it is refused whole -- the
        Fisher-Rao length is blind to a large dtheta that barely moves g (saturation), so the drop
        requirement is what catches an unreachable ask.

        With both pins off there is no channel and theta is never touched; the loop still records
        the gn checkpoint, the pins-off shadow diagnostic.

        `pre_gn`: per-species (n, E) IS-moment pair before this GN step, the same-batch baseline for
        self._gn_n/_gn_E (shape-solve motion) and self._pin_n/_pin_E (moment transmission), reported
        as dimensionless fractions of that baseline."""
        phi = self._rho_features(rho_s)
        for j, p in enumerate(self.particles):
            self._mom_dn[j], self._mom_dE[j], self._mom_len[j] = 0.0, 0.0, 0.0
            self._mom_skipped[j] = False
            self._gn_n[j] = self._gn_E[j] = self._pin_n[j] = self._pin_E[j] = 0.0
            ch, tg = channels[j], targets[j]
            if tg is None:
                continue
            y, q = ys[j].reshape(-1), qs[j]
            r, gn_n, gn_E, r_worst = self._moment_state(p, rho_s, y, q, tg, phi=phi)
            # Divide by the same-batch pre-GN IS baseline so the raw sums' Ns/2pi^2/dofs/eta
            # conventions cancel and gn_*/pin_* become fractions comparable to dn/dE, telescoping to
            # (post_moment - pre)/pre.
            base = pre_gn[j] if (pre_gn is not None and pre_gn[j] is not None) else (None, None)
            base_n = base[0] if base[0] is not None and abs(base[0]) > self.eps else None
            base_E = base[1] if base[1] is not None and abs(base[1]) > self.eps else None
            if base_n is not None:
                self._gn_n[j] = (gn_n - base[0]) / base_n
            if base_E is not None:
                self._gn_E[j] = (gn_E - base[1]) / base_E
            if ch is None:  # nothing pinned: the gn checkpoint above is all this species wanted
                continue
            if not ch.rank:  # no leverage on any row (e.g. a flat spectrum with energy alone)
                self._mom_skipped[j] = True
                continue
            snap, worst, n2, e2 = self.optimizer.snapshot(j), r_worst, gn_n, gn_E
            for it in range(self.moment_iters):
                if worst <= self.moment_tol:
                    break
                if it:  # the chord's linearization went stale as theta moved: make it a true Newton
                    ch = self._relinearize(j, p, rho_s, y, q, tg)
                    if not ch.rank:
                        self._mom_skipped[j] = True
                        break
                dtheta, length = ch.step(r)
                scale = min(1.0, self.moment_cfl / length) if length > 0.0 else 1.0
                for _ in range(self._MOMENT_BACKTRACKS):
                    self.optimizer.restore(j, snap)
                    self.optimizer.add_flat(j, dtheta, alpha=scale)
                    r_try, n_try, e_try, new = self._moment_state(p, rho_s, y, q, tg, phi=phi)
                    if math.isfinite(new) and new <= self._MOMENT_MIN_DROP * worst:
                        break
                    scale *= 0.5
                else:  # no scale reduced the residual: unreachable target, keep the last good iterate
                    self.optimizer.restore(j, snap)
                    self._mom_skipped[j] = True
                    break
                snap, worst, r, n2, e2 = self.optimizer.snapshot(j), new, r_try, n_try, e_try
                self._mom_len[j] = max(self._mom_len[j], length * scale)
            self._mom_dn[j] = (n2 - gn_n) / max(abs(gn_n), self.eps)
            self._mom_dE[j] = (e2 - gn_E) / max(abs(gn_E), self.eps)
            if base_n is not None:
                self._pin_n[j] = (n2 - gn_n) / base_n
            if base_E is not None:
                self._pin_E[j] = (e2 - gn_E) / base_E

    def _moment_batch(self, rho_s, ys, g_targets, weights_list, qs_list, gs_list):
        """Per-species GN batch items, plus the per-species (channel, targets) the moment solve needs.

        The 5th item element is the species' MomentChannel (None with nothing to pin): the optimizer
        binds it to that species' factorization and returns an exactly moment-free shape step,
        leaving (n, <E>) to _moment_solve. The 6th is a fresh-Fisher-weight closure
        w_fn(g) = 1/(q*g), re-evaluated by the line search at each backtracking candidate rather than
        the `weights` frozen at the pre-step state (q is theta-independent within the iteration, so
        this costs nothing)."""

        def w_fn(p, q, y):
            return lambda g_: 1.0 / (q * self._weight_quantity(p, g_, y)).clamp(min=self.eps)

        batch, channels, targets = [], [], []
        phi = self._rho_features(rho_s)
        for j, p in enumerate(self.particles):
            y, q, w = ys[j].reshape(-1), qs_list[j], weights_list[j]
            # targets whenever the species has a channel at all (they also key the pins-off gn
            # checkpoint); rows only when something is actually pinned
            tg = self._moment_targets(p, y, q, g_targets[j], phi=phi) if p.supports_pins else None
            rows = (
                None
                if (tg is None or not self._pin_on)
                else self._moment_rows(p, y, q, w, tg, phi=phi)
            )
            ch = (
                None
                if rows is None
                else MomentChannel(rows, (w * gs_list[j] ** 2).sum(), rcond=self.moment_rcond)
            )
            channels.append(ch)
            targets.append(tg)
            batch.append((rho_s, ys[j], g_targets[j].detach(), w, ch, w_fn(p, q, y)))
        return batch, channels, targets

    def _sync_pin_diag(self):
        """Broadcast the master-only-computed per-species moment diagnostics (realized motion, move
        length, checkpoint deltas, the skip flag) to worker ranks in one packed call. No-op
        single-process; called unconditionally on every rank (worker input is ignored, only rank-0's
        content matters). _mom_skipped rides along as floats: the run_step caller's `pin_skipped`
        warning is rank-dependent otherwise."""
        n = len(self.particles)
        lists = (
            self._mom_dn,
            self._mom_dE,
            self._mom_len,
            self._gn_n,
            self._gn_E,
            self._pin_n,
            self._pin_E,
            [float(v) for v in self._mom_skipped],
        )
        flat = broadcast_floats([v for lst in lists for v in lst], device=self.rho0.device)
        (
            self._mom_dn,
            self._mom_dE,
            self._mom_len,
            self._gn_n,
            self._gn_E,
            self._pin_n,
            self._pin_E,
            skipped,
        ) = (flat[k * n : (k + 1) * n] for k in range(len(lists)))
        self._mom_skipped = [bool(v) for v in skipped]

    @torch.no_grad()
    def _pin_load(self, rho_s, ys, g_targets, qs_draw):
        """Species-0 pin-load: the fraction of the fit residual lying along the number / energy moment
        direction in the W-metric (a cosine; large -> the shape solve left number/energy on the table
        for the moment solve to absorb). In whitened coordinates the moment row IS that direction, so
        this is the cosine between the row and the whitened residual, and the row scaling drops out.
        Returns (None, None) without a moment channel. Computed independent of pin_number/pin_energy."""
        j, p = 0, self.particles[0]
        if not p.supports_pins:
            return None, None
        y = ys[j].reshape(-1)
        g_native = p.fit_quantity(rho_s, y).reshape(-1).detach()
        q = qs_draw[j].reshape(-1)  # the draw density, as _record_flux
        w = self._fresh_fisher(p, q, g_native, y)  # NATIVE Fisher weight (pure at any g_measure)
        targets = self._moment_targets(p, y, q, g_targets[j])
        if targets is None:
            return None, None
        rows = self._moment_rows(p, y, q, w, targets, number=True, energy=True)
        r = w.sqrt() * (g_native - g_targets[j].reshape(-1))  # fit - target, as everywhere else
        rr = float(r.norm())
        out = [None, None]  # the energy row is absent without an energy scale to normalize it by
        for k in range(rows.shape[1]):
            uu = float(rows[:, k].norm())
            out[k] = float(rows[:, k] @ r) / (max(uu, self.eps) * max(rr, self.eps))
        return out[0], out[1]

    @torch.no_grad()
    def _snr_by_species(self, live_steps):
        # per-species median per-sample z-score of C/H vs 0 (|step_term|/std; the y^2 factor cancels).
        # Under detailed balance the mean is consistent with zero -> median ~ 0.67; under real drift >> 1.
        # Kept per-species (not species-pooled) so one resolvable species is never outvoted by another.
        if not live_steps:
            return []
        return torch.stack(
            [(s.step_term.abs() / s.std.clamp(min=self.eps)).median() for s in live_steps]
        ).tolist()

    @torch.no_grad()
    def _densities(self, number_only=False, energy_only=False):
        """Per-species mean number / energy densities in ONE fetch. Returns a single list when
        restricted to one of the two, else the (number, energy) pair of lists."""
        ps = self.particles
        if not ps:
            return [] if (number_only or energy_only) else ([], [])
        vals = []
        if not energy_only:
            vals += [p.get_number_density() for p in ps]
        if not number_only:
            vals += [p.get_energy_density() for p in ps]
        out = torch.stack([v.mean() for v in vals]).tolist()
        if number_only or energy_only:
            return out
        return out[: len(ps)], out[len(ps) :]

    @torch.no_grad()
    def _push_committed_flux(self, ip, y, live, g_target, g_live, kappa):
        # Semi-implicit identity (g_target - history)/(c*h) = s - kappa*(g_target - g_live) = s_eff,
        # the flux the scheme COMMITS; == s at the fixed point and at kappa -> 0. A bath coupled
        # through this species' flux must integrate s_eff, not the live term (see schemes.py).
        if kappa is None:
            return
        s_eff = live.step_term.reshape(-1) - kappa.reshape(-1) * (
            g_target.reshape(-1) - g_live.reshape(-1)
        )
        self.bath.set_committed_step_term(ip, y, s_eff)

    @torch.no_grad()
    def _error_norm(self, errs, g_minuses, err_stds):
        # Embedded per-sample error e_s vs a noise-interlocked scale sc_s = atol + rtol*|g| +
        # c_mc*sigma_e, with sigma_e the scheme's DAMPED err_std (err's own noise scale): a
        # noise-dominated estimate lands at err ~ 1/c_mc rather than blowing up.
        # WRMS per species combined by MAX, not pooled: pooling dilutes a small heterogeneous block
        # by 1/sqrt(N_total) and hides an under-resolved step. None for 1st-order schemes.
        # e_s is the PREDICTOR's error (~h^2*|g''|), not the h^3 one the scheme commits, so this
        # runs ~1e2-1e3 above the true local error; rtol is calibrated against it (see march.yaml).
        # run_step takes this number off _residual_metrics instead (same _err_terms, one fewer
        # device fetch); this entry point is for direct callers.
        terms = self._err_terms(errs, g_minuses, err_stds)
        if terms is None:
            return None
        return max((math.sqrt(v) for v in torch.stack(terms).tolist()), default=0.0)

    @torch.no_grad()
    def _cfl_step(self, rho_s, ys, g_minuses, weights, p_hats=None):
        # Relative Fisher-Rao length of the step: sqrt(<dg,dg>_W / <g,g>_W) with dg = g_new - g_minus and
        # the solver's own metric <u,v>_W = sum w u v (w = 1/(q g)). <g,g>_W importance-estimates int g dy
        # ~ n, so this reduces to |dn/n| for a pure scale (corr) move but also sees shape motion -- a
        # generic, n-free "distance the fit moved". Max over species.
        worst = 0.0
        for j, p in enumerate(self.particles):
            if not self._limits_step(p):
                continue
            g_new = (p.fit_quantity(rho_s, ys[j]) if p_hats is None else p_hats[j]).reshape(-1)
            dg = g_new - g_minuses[j].reshape(-1)
            w = weights[j].reshape(-1)
            den = float((w * g_new * g_new).sum())
            if den > self.eps:
                worst = max(worst, math.sqrt(float((w * dg * dg).sum()) / den))
        return worst

    @torch.no_grad()
    def _record_flux(self, rho_s, ys, stages, g_targets, g_minuses, qs_draw):
        """Record the per-step MC-flux telemetry (axes B/E) into self.tel and RETURN the species-0
        injected-moment tuple (inj_n, inj_n_se, inj_E, inj_E_se) for run_march's selection-bias
        accounting (this quantity is NOT itself a stored curve).

        `stages` are the live-iterate CollisionStepTerm. Records rate_n/E (+se, the raw collision-flux
        estimator), jack_n/E, and joint_rate_n/E (+se, num/den concatenated across LIVE species before
        the ratio -- the only channels that see cross-species transfer, so recorded only for
        n_species>1). Costs no collision evaluations of its own.

        Everything here is converted to NUMBER units first: under g_measure=eta|energy the native
        g_p = y^2*E^(p-1)*f is not the physical flux, and inj_n/inj_E feed run_march's selection-bias
        accounting, not just a plot. Exact no-op at the default g_power == 1."""
        tel = self.tel
        # the density the batch was actually DRAWN from, not a re-evaluation at the current theta: a
        # noop exit resolves its moments after the loop, so recomputing here would reweight every
        # ratio below by q_draw/q'. Clamped like every other q consumer -- _sampling_density exp()s a
        # log-density, which underflows to 0 in the far tail and would divide by zero.
        qs = [q.reshape(-1).clamp(min=self.eps) for q in qs_draw]
        Es = [p.get_energy(ys[jj].reshape(-1)).reshape(-1) for jj, p in enumerate(self.particles)]

        j, p = 0, self.particles[0]
        q, E = qs[j], Es[j]
        yj = ys[j].reshape(-1)
        gm = self._to_number_units(p, yj, g_minuses[j].reshape(-1))
        s = self._to_number_units(p, yj, stages[j].step_term.reshape(-1))
        t = self._to_number_units(p, yj, g_targets[j].reshape(-1))
        one = torch.ones_like(E)
        inj_tuple = {}
        for c, h in (("n", one), ("E", E)):
            F, se = ratio_flux(h, s / q, gm / q)  # live-iterate collision flux (rate)
            tel.rec(f"rate_{c}", F)
            tel.rec(f"rate_{c}_se", se)
            inj_tuple[c] = ratio_flux(h, (t - gm) / q, gm / q)  # applied increment
        # jackknife ratio-bias, as a RELATIVE bias (bias/|a_full|) so jack_n/jack_E are dimensionless
        a_n, jack, _ = jackknife_ratio(t / q, gm / q)
        tel.rec("jack_n", jack / max(abs(a_n), self.eps))
        a_E, jackE, _ = jackknife_ratio(E * t / q, t / q)
        tel.rec("jack_E", jackE / max(abs(a_E), self.eps))

        # joint cross-species rate: per-species num/den concatenated (not averaged) before the ratio;
        # for n_species==1 identical to rate_*, so recorded only when there is transfer to probe.
        if len(self.particles) > 1:
            s_over_q = torch.cat(
                [
                    self._to_number_units(pp, ys[jj].reshape(-1), stages[jj].step_term.reshape(-1))
                    / qs[jj]
                    for jj, pp in enumerate(self.particles)
                ]
            )
            g_over_q = torch.cat(
                [
                    self._to_number_units(pp, ys[jj].reshape(-1), g_minuses[jj].reshape(-1))
                    / qs[jj]
                    for jj, pp in enumerate(self.particles)
                ]
            )
            E_all = torch.cat([Es[jj] for jj in range(len(self.particles))])
            for c, h in (("n", torch.ones_like(E_all)), ("E", E_all)):
                F, se = ratio_flux(h, s_over_q, g_over_q)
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
        # the raw index-aligned per-species list (None for absent species); [] if the key
        # was never emitted. Kept next to the folded scalar so plots can split by species.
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
        # per-iteration trajectories. Optimizer diagnostics are folded worst-species.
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
        # damped dof tr(F(F+lambda)^-1): unlike rank_kept it responds to diag_shift, which is
        # what actually suppresses the tail when rcond is null
        tel.rec_iter("dof", self._fold(info, "dof", lambda v: float(min(v))))
        tel.rec_iter(
            "tr_norm",
            self._fold(info, "metric_norm_sq", lambda v: math.sqrt(float(sum(v)))),
        )
        tel.rec_iter("tr_scale", self._fold(info, "cap_scale", lambda v: float(min(v))))
        tel.rec_iter("tr_capped", self._fold(info, "cap_active", lambda v: float(any(v))))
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
        tel.rec_iter(
            "madnis_loss_val",
            self._fold_madnis(madnis_diag, "loss_val_post", lambda v: float(sum(v) / len(v))),
        )
        tel.rec_iter(
            "madnis_diag_shift",
            self._fold_madnis(madnis_diag, "diag_shift", lambda v: float(sum(v) / len(v))),
        )
        tel.rec_iter(
            "madnis_cap_frac",
            self._fold_madnis(madnis_diag, "cap_active", lambda v: float(sum(v) / len(v))),
        )
        tel.rec_iter(
            "madnis_ess",
            self._fold_madnis(madnis_diag, "ess", lambda v: float(sum(v) / len(v))),
        )

    # exit-flag/reason <-> int codes for the defensive cross-rank broadcast (no-op single-process)
    _FLAG_CODES = {None: 0, "noop": 1, "healthy": 2, "stall": 3, "cap": 4}
    _FLAG_BY_CODE = {v: k for k, v in _FLAG_CODES.items()}
    _REASON_CODES = {None: 0, **{r: i for i, r in enumerate(REASONS, start=1)}}
    _REASON_BY_CODE = {v: k for k, v in _REASON_CODES.items()}

    def _sync_flag(self, flag, reason=None):
        # all ranks adopt the master's exit decision (flag AND reason) so the Picard loop breaks in
        # lockstep and every rank's telemetry agrees (the inputs are already identical via all-reduce,
        # but this guards against any rank-dependent drift)
        dev = self.rho0.device
        flag = self._FLAG_BY_CODE[broadcast_int(self._FLAG_CODES[flag], device=dev)]
        reason = self._REASON_BY_CODE[broadcast_int(self._REASON_CODES[reason], device=dev)]
        return flag, reason

    @torch.no_grad()
    def _freeze_previous(self, logx_minus, rho_coll):
        """Prepare every species at logx_minus and snapshot the previous solution.

        Returns (params_minus, consts_minus, n_old, e_old): the per-species theta snapshot and its
        theta-independent constants (what _g_minus replays), plus the exact-quadrature number and
        energy moments that are this step's dn/dE baseline.
        """
        for p in (*self.particles, *self._extra_particles):
            p.set_logx(logx_minus)
            p.prepare(rho_coll)
        n_old, e_old = self._densities()
        params_minus = [
            {n: t.detach().clone() for n, t in p.named_parameters()} for p in self.particles
        ]
        # the frozen-solution eval closes over row 0's constants, so they must not depend on rho
        consts_all = [p.natgrad_constants(rho_coll) for p in self.particles]
        if self.rho_sampler is not None:
            assert all(bool((c == c.reshape(-1)[0]).all()) for cs in consts_all for c in cs), (
                "natgrad_constants vary across control points; _g_minus cannot collapse them"
            )
        consts_minus = [tuple(c.reshape(-1)[0].detach() for c in cs) for cs in consts_all]
        return params_minus, consts_minus, n_old, e_old

    def run_step(self, logx_minus, logx_new, old_solutions=None, dlogx_prevs=None):
        """One logx-step. Warm-starts from the live (logx_minus) params; on exit they are the logx_new
        solution. `old_solutions` is `[FrozenSolution list at g_{n-1}, at g_{n-2}]` (newest first;
        missing/short -> self-start one rung lower) and `dlogx_prevs` the parallel `[h_n, h_{n-1}]`,
        for multistep schemes (BDF2, CrankNicolson). Returns a compact control-flow dict {flag,
        reason, converged, iters, fres, err, cfl, dn, dE, solution_carry, pin_skipped,
        telemetry_inj}; every metric curve is recorded into self.tel (opened here via begin_step).
        Converged when the inner Picard loop accepts (flag healthy/noop) and -- when an embedded
        estimate is available and tol is set -- the local error is within tolerance. `reason` names
        which criterion fired (one of beans.telemetry.REASONS);
        `dn`/`dE` are this step's per-species relative moment deltas (exact quadrature, no MC);
        `telemetry_inj` is the species-0 injected-moment tuple for run_march's selection-bias
        accounting (not itself a stored curve)."""
        self.tel.begin_step()  # a retry re-opens: only the committed attempt reaches the curves

        def _at(lst, k):
            return lst[k] if lst is not None and len(lst) > k else None

        old_solution, old_solution2 = _at(old_solutions, 0), _at(old_solutions, 1)
        dlogx_prev, dlogx_prev2 = _at(dlogx_prevs, 0), _at(dlogx_prevs, 1)
        # one outer batch for everything: the collision requires B=Ns, and the fit/GN/pin/telemetry
        # all read the same control points
        rho_s = self._rho(self.batchsize)
        dlogx = logx_new - logx_minus

        broadcast_module_(
            self.particles
        )  # multi-GPU: sync warm-start/restored params before freezing

        params_minus, consts_minus, n_old, e_old = self._freeze_previous(logx_minus, rho_s)
        # Picard iterations at logx_new
        for p in (*self.particles, *self._extra_particles):
            p.set_logx(logx_new)
        flag, reason, used, val, sval, mse = None, None, 0, math.inf, math.inf, math.inf
        sval_hist, sval0 = [], None  # windowed plateau tracker (see the exit block)
        theta_moved = False  # last iteration wrote theta -> the post-loop reads need a re-prepare
        tol_conv = 0  # consecutive iterates with sqrt(fres) <= inner_tol*err
        # per-species sums over Picard iterations of this step's gn (true solve motion) / pin
        # (pin transmission) IS-moment deltas
        gn_n_sum = [0.0] * len(self.particles)
        gn_E_sum = [0.0] * len(self.particles)
        pin_n_sum = [0.0] * len(self.particles)
        pin_E_sum = [0.0] * len(self.particles)
        # pre-loop defaults for the post-loop FSAL/err reads (rebound each iteration below)
        ys, g_minuses, errs, err_stds, live_steps = [], [], [], [], []
        res_by = ([], [])  # per-species (redchi2, fres) of the terminal iterate
        err_now = None  # terminal iterate's embedded local error (None until a scheme supplies one)
        snr_by = []  # per-species diagnostics (last iterate; surfaced for the step log)
        # per-attempt wall split: collision assembly (sampling+integrand; madspace syncs internally,
        # so monotonic() around the call is meaningful on CUDA) vs madnis flow training
        wall_coll = wall_train = 0.0
        it = 0
        while True:
            if it >= self.max_iters:
                flag, reason = "cap", "max-iters"
                break
            used = it + 1
            # prepare ALL species at the live iterate before assembling any step term (each collision
            # reads every species' f), else species 0's target would use species 1's stale distribution.
            for p in (*self.particles, *self._extra_particles):
                p.prepare(rho_s)
            # One outer batch (B=Ns) per species, from the resolved measure.
            ys, g_targets, errs, err_stds, g_minuses, live_steps = [], [], [], [], [], []
            for j, p in enumerate(self.particles):
                y_c = self._draw_outer(p, 1).reshape(-1).detach()  # (Ns,) outer momenta
                broadcast_(y_c)  # multi-GPU: all ranks integrate the SAME outer points
                t_coll = time.monotonic()
                live = self.bath.get_collision_step_term(
                    y_c, self.nsamples, ip=self.ips[j], accumulate=self.accumulate_nsamples
                )
                wall_coll += time.monotonic() - t_coll
                g_minus = self._g_minus(p, rho_s, y_c, params_minus[j], consts_minus[j])
                # solution-history: g_{n-1}/g_{n-2} at the resampled y, from the carried frozen
                # snapshots (params + consts) -- no old-time collision evaluation, no interpolation.
                g_minus2 = (
                    self._g_minus(p, rho_s, y_c, old_solution[j].params, old_solution[j].consts)
                    if (self.scheme.n_prev_solutions >= 1 and old_solution is not None)
                    else None
                )
                g_minus3 = (
                    self._g_minus(p, rho_s, y_c, old_solution2[j].params, old_solution2[j].consts)
                    if (self.scheme.n_prev_solutions >= 2 and old_solution2 is not None)
                    else None
                )
                # Semi-implicit (Patankar) solve: hand the scheme the own-leg relaxation rate kappa
                # and g_live = the fit value the live collision was evaluated at (current iterate,
                # same g_p units as g_minus/step_term), so it can rearrange to the contractive point.
                if self.use_patankar:
                    kappa = live.kappa
                    g_live = p.fit_quantity(rho_s, y_c).reshape(-1).detach()
                else:
                    kappa = g_live = None
                g_target, _std, err, err_std = self.scheme.build(
                    SchemeInputs(
                        g_minus,
                        live,
                        dlogx,
                        g_minus2=g_minus2,
                        dlogx_prev=dlogx_prev,
                        g_minus3=g_minus3,
                        dlogx_prev2=dlogx_prev2,
                        kappa=kappa,
                        g_live=g_live,
                    )
                )
                # before the next species is assembled (a coupled sink is marched last)
                self._push_committed_flux(self.ips[j], y_c, live, g_target, g_live, kappa)
                ys.append(y_c)
                g_targets.append(g_target)
                errs.append(err)
                err_stds.append(err_std)
                g_minuses.append(g_minus)
                live_steps.append(live)

            weights_list, qs_list, gs_list, pre_gn = [], [], [], []
            pinned, pre_dev = [], []  # collected first, fetched once below
            for j, p in enumerate(self.particles):
                q_draw = self._sampling_density(p, ys[j])
                w_j, g_pre_j, q_j = self._weights_and_pre_gn(p, rho_s, ys[j], q=q_draw)
                weights_list.append(w_j)
                qs_list.append(q_j)
                gs_list.append(g_pre_j.reshape(-1))
                pinned.append(p.supports_pins)
                if p.supports_pins:
                    E_j = p.get_energy(ys[j]).reshape(-1)
                    # NUMBER units, matching _moment_solve's post-GN baseline
                    g_pre_n = self._to_number_units(p, ys[j], g_pre_j)
                    pre_dev += [(g_pre_n / q_j).sum(), (E_j * g_pre_n / q_j).sum()]
            fetched = torch.stack(pre_dev).tolist() if pre_dev else []
            it_pre = iter(fetched)
            pre_gn = [(next(it_pre), next(it_pre)) if on else None for on in pinned]

            # snr diagnostic: per-species median per-sample |C/H|/std (recorded per species at exit,
            # step log + stepping.pdf); does not gate a freeze.
            snr_by = self._snr_by_species(live_steps)

            t_train = time.monotonic()
            madnis_diag = self.bath.madnis_training_step(
                during_march=True
            )  # score-fit at the SAME state samples were drawn under
            wall_train += time.monotonic() - t_train

            # gs_list is fit_quantity at this theta and this draw; reuse it instead of three more
            # vmapped forward passes (nothing writes theta since it was built)
            val, sval, mse, err_now, res_by = self._residual_metrics(
                rho_s, ys, g_targets, g_minuses, err_stds, weights_list, p_hats=gs_list, errs=errs
            )
            if sval0 is None:
                sval0 = sval
            sval_hist.append(sval)
            plateaued = self._windowed_plateau(sval_hist, self.plateau_patience, self.eta_plateau)
            # inner/outer coupling: the solve residual measured against the SCHEME'S OWN predictor
            # error, both in the same _conv_scale band so the scale cancels per species. No estimate
            # (1st-order scheme, or a multistep self-start rung) -> the criterion is simply inactive
            # for that step and the old exits govern.
            tol_conv = (
                tol_conv + 1
                if (
                    self.inner_tol is not None
                    and err_now is not None
                    and math.sqrt(mse) <= self.inner_tol * err_now
                )
                else 0
            )

            # Exit ladder. Every accept is gated on APPLIED GN steps (it, not used = it+1), so
            # min_iters: 1 kills an it == 0 accept as documented; the divergence reject is not gated.
            can_accept = it >= self.min_iters
            if self.fixed_iters is not None:
                # deterministic budget: the ONLY exit is the iteration count -- no decision ever
                # conditions on a noise realization (selection-bias-free control mode)
                flag, reason = (
                    ("healthy", "fixed-iters") if used >= self.fixed_iters else (None, None)
                )
            elif (
                self.inner_tol is not None
                and it >= max(1, self.min_iters)
                and tol_conv >= self.conv_patience
            ):
                # Residual is a small enough fraction of the error the scheme is committing anyway:
                # solving further buys accuracy this step size cannot use.
                #
                # The `it >= 1` floor is belt-and-braces (the err-relative ratio is ~0.6 at it == 0
                # and cannot fire there): against the ABSOLUTE form it was load-bearing, because
                # "do nothing" is inside atol + rtol*|g| on every step of a dlogx_max-limited march
                # and phi4_1 froze 27/27 steps, cfl == 0 throughout, reporting a perfect n/n0 = 1
                # because nothing moved. Keep it -- a frozen march is invisible to the leak meters.
                # Also NOT a `noop` exit: a converged solve says nothing about the step's TRUNCATION
                # error, so the err gate must still run.
                flag, reason = "healthy", "tol-conv"
            elif val <= self.chi2_acc and can_accept:  # residual reached the MC noise floor
                flag, reason = ("noop" if it == 0 else "healthy"), "mc-floor"
            elif it >= 1 and mse > self.div_fres and sval > self.div_factor * sval0:
                # Non-contractive. MUST come before the plateau branch: _windowed_plateau is
                # one-sided, so a growing sval reads as "stopped improving" and would be accepted.
                flag, reason = "stall", "diverged"
            elif plateaued and can_accept:
                # plateaued without reaching the MC floor: accept as the expressivity floor
                flag, reason = "healthy", "plateau"
            else:
                flag, reason = None, None  # still descending: take a step

            flag, reason = self._sync_flag(flag, reason)  # multi-GPU: every rank agrees

            # Natural-gradient solve runs on the master rank only; workers receive the updated theta.
            # apply=True only when stepping (flag None). The batch's 5th element is the species'
            # MomentChannel, which the optimizer binds and uses to make its step moment-free.
            apply_now = flag is None
            # a noop applies no shape step but still advances logx, so its moment drift is resolved
            # here; rejected exits (stall/cap) must not move theta at all.
            did_pin = (
                apply_now
                or (self.moment_on_noop and flag == "noop")
                or (self.moment_on_exit and flag == "healthy")
            )
            # A terminal iteration that neither applies nor pins would pay a full Gauss-Newton
            # factorization for one telemetry point (whose step_scale is None anyway) -- skip both it
            # and the batch build. `flag` is decided above, so did_pin never depends on `info`.
            info = {}
            if apply_now or did_pin:
                batch, channels, mom_targets = self._moment_batch(
                    rho_s, ys, g_targets, weights_list, qs_list, gs_list
                )
                if is_master():
                    info = self.optimizer.step_batch(batch, apply=apply_now) or {}
            # moment solve after the shape GN, master-only; the broadcast below propagates both.
            # Runs with both pins off too, to keep the gn checkpoint telemetry fresh.
            if did_pin and is_master():
                self._moment_solve(rho_s, ys, qs_list, channels, mom_targets, pre_gn=pre_gn)
            else:
                # no solve this iteration: clear the pin diagnostics rather than re-reporting the
                # previous iteration's. Under moment_on_exit=false this is the terminal iterate on
                # essentially every step, so its optimizer conditioning curves (cond/rank/dof/tr_*)
                # have no point there either -- stepping.pdf shows the LAST stepping iterate.
                self._mom_len = [0.0] * len(self.particles)
                self._mom_skipped = [False] * len(self.particles)
            theta_moved = did_pin
            broadcast_module_(
                self.particles
            )  # propagate the master update + moment solve to workers
            self._sync_pin_diag()  # sync this iteration's mom_*/gn_*/pin_* to workers
            if did_pin:  # only iterations that actually solved have fresh gn_*/pin_*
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
        err_trusted = True  # set with the accuracy gate below; rejected exits never reach it
        accepted = flag in ("healthy", "noop")
        cfl = None
        dn = dE = None
        if ys:
            if theta_moved:  # the terminal iteration wrote theta past the state it prepared at
                # (cap applies on the prior iter and never re-prepares; a noop solves its moments
                # after the exit). Refresh prepare() before any fit_quantity/get_*_density below.
                for p in (*self.particles, *self._extra_particles):
                    p.prepare(rho_s)
            # Fisher-Rao step length: a generic "big jump" bound that rejects runaways, caps accumulation
            # creep in the stiff tail, and still allows large steps where the solution is genuinely
            # frozen (cfl ~ 0). Cheap (no collision MC), computed on every usable exit as a diagnostic
            # even when the guard is off.
            cfl = self._cfl_step(rho_s, ys, g_minuses, weights_list)
            n_new, e_new = self._densities()
            n_fl = [self._moment_floor(p, "number") for p in self.particles]
            e_fl = [self._moment_floor(p, "energy") for p in self.particles]
            dn = [
                (a - b) / max(abs(b), fl, self.eps)
                for a, b, fl in zip(n_new, n_old, n_fl, strict=True)
            ]
            dE = [
                (a - b) / max(abs(b), fl, self.eps)
                for a, b, fl in zip(e_new, e_old, e_fl, strict=True)
            ]
        if accepted:
            # the terminal iterate already computed it (theta-independent, so nothing since then can
            # have changed it) -- and taking it from there is what guarantees the accuracy gate and
            # the inner_tol criterion are reading one and the same number
            err = err_now
            # A noop absorbed nothing, so err is the bare curvature ratio of a step the solve itself
            # called a no-op: trivially accurate, never rejected on it. THE one definition of that
            # exemption -- it rides out in the result so the step controller skips the same exits,
            # since an err too untrusted to reject a step shrinks dt just as hard through the
            # control law. `flag` is already rank-agreed here, so this is too.
            err_trusted = flag != "noop"
            if err_trusted and self.tol is not None and err is not None:  # accuracy floor (CN err)
                accepted = err <= self.tol
                if not accepted:
                    # OVERWRITES the Picard exit reason, as the cfl stamp below does: post-loop
                    # gates are the last writer, so a reason histogram cannot see what the inner
                    # loop exited on for a step that a post-loop gate then rejected.
                    reason = "err"
            # Fisher-Rao move-length cap (all exits, incl. noop): a runaway or stiff-tail creep shows
            # up as a huge relative move of g=y^2*f, which cfl already measures -- reject and retry at a
            # smaller dlogx.
            # unconditional collective: a rank-dependent cfl must not decide whether _sync_flag is
            # called, or disagreeing ranks deadlock instead of converging on one flag
            runaway = self.cfl_guard is not None and cfl is not None and cfl > self.cfl_guard
            flag, reason = self._sync_flag(flag, "cfl" if runaway else reason)
            if runaway:
                accepted = False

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
            # D-axis: the terminal iterate's residual split by species. The step scalars `redchi2`
            # and `fres` are maxes, so without this "which species is holding the exit up" (and
            # whether a noise-free species is setting chi2 against a 1e-10 scale) is unanswerable.
            tel.rec_species("redchi2", list(res_by[0]))
            tel.rec_species("fres", list(res_by[1]))
            if len(self.particles) > 1:
                n_tot0 = sum(abs(v) for v in n_old) or self.eps
                e_tot0 = sum(abs(v) for v in e_old) or self.eps
                rng = range(len(self.particles))
                tel.rec("joint_solve_mot_n", sum(abs(n_old[j]) * gn_n_sum[j] for j in rng) / n_tot0)
                tel.rec("joint_solve_mot_E", sum(abs(e_old[j]) * gn_E_sum[j] for j in rng) / e_tot0)
                tel.rec("joint_pin_n", sum(abs(n_old[j]) * pin_n_sum[j] for j in rng) / n_tot0)
                tel.rec("joint_pin_E", sum(abs(e_old[j]) * pin_E_sum[j] for j in rng) / e_tot0)
            # B-axis reliability on the collision-flux weights s/q: the per-sample terms of
            # rate_n = sum(s/q)/sum(g_minus/q), the flux this step commits.
            u_list = [
                s.step_term.reshape(-1) / q.clamp(min=self.eps)
                for s, q in zip(live_steps, qs_list, strict=True)
            ]
            ess_list = [ess(u) for u in u_list]
            tail_k_list = [pareto_k(u) for u in u_list]
            tel.rec_species("ess", ess_list)
            tel.rec_species("tail_k", tail_k_list)
            tel.rec_species("max_share", [max_share(u) for u in u_list])
            # how many draws set the fit: the per-sample terms of _solve_loss
            tel.rec_species(
                "fit_ess",
                [
                    ess(w * (g - t.reshape(-1)) ** 2)
                    for w, g, t in zip(weights_list, gs_list, g_targets, strict=True)
                ],
            )
            tel.rec_species("snr", snr_by)
            # IS-integrated relative MC sigma of the step term, sum(std/q)/sum(|s|/q): the in-march
            # analogue of the paper sigma_bar -- per-sample sampling quality, comparable across runs
            # at equal collision.nsamples (the madnis variance-reduction meter).
            tel.rec_species(
                "sigma_rel",
                [
                    float(
                        (s.std.reshape(-1) / q.clamp(min=self.eps)).sum()
                        / (s.step_term.reshape(-1).abs() / q.clamp(min=self.eps))
                        .sum()
                        .clamp(min=self.eps)
                    )
                    for s, q in zip(live_steps, qs_list, strict=True)
                ],
            )
            self._warn_low_ess(ess_list, tail_k_list)
            # B/E flux telemetry (rate/jack/joint_rate); returns the species-0 inj tuple.
            inj_tuple = self._record_flux(rho_s, ys, live_steps, g_targets, g_minuses, qs_list)
            # E-axis pin load (residual overlap with the moment direction, species-0) + the moment
            # move's Fisher-Rao length, which separates a physics-scale correction from a runaway.
            pin_load_n, pin_load_E = self._pin_load(rho_s, ys, g_targets, qs_list)
            tel.rec("pin_load_n", pin_load_n)
            tel.rec("pin_load_E", pin_load_E)
            tel.rec("mom_len", self._mom_len[0])
            # F-axis per-species stiffness diagnostic.
            tel.rec_species(
                "hkappa",
                [
                    float((dlogx * s.kappa).median()) if s.kappa is not None else None
                    for s in live_steps
                ],
            )
        # per-attempt wall split (committed attempt only; run_march's wall_dt covers the whole slot)
        tel.rec("wall_coll", wall_coll)
        if self.bath.madnis_cfg is not None:
            tel.rec("wall_train", wall_train)
        # GPU memory: device-wide used (mem_get_info; sees madspace's own allocations, which the
        # torch allocator misses) + torch peak (monotone; NOT reset, so base_experiment's end-of-run
        # report stays intact). Guarded on an initialized context so CPU runs never create one.
        # mem_get_info is a driver call (implies a sync), so sample it rather than poll every step
        self._mem_poll = getattr(self, "_mem_poll", 0) + 1
        if (
            torch.cuda.is_available()
            and torch.cuda.is_initialized()
            and self._mem_poll % self._MEM_POLL_EVERY == 1
        ):
            free_b, total_b = torch.cuda.mem_get_info()
            tel.rec("gpu_used_gb", (total_b - free_b) / 1024**3)
            tel.rec("gpu_peak_gb", torch.cuda.max_memory_allocated() / 1024**3)
        # sampling guards deferred off the Picard loop: one host read per step, here
        for p in (*self.particles, *self._extra_particles):
            flush = getattr(p, "flush_warnings", None)  # duck-typed species need not have guards
            if flush is not None:
                flush()
        # scalar step meters (axes C/D/F).
        tel.rec("fres", mse)
        tel.rec("sval", sval)
        tel.rec("err", err)
        tel.rec("cfl", cfl)
        tel.rec("iters", used)
        tel.rec("flag", flag)
        tel.rec("reason", reason)
        tel.rec("converged", accepted)

        pin_skipped = bool(self._mom_skipped[0]) if self.particles else False
        return {
            "flag": flag,
            "reason": reason,
            "converged": accepted,
            "iters": used,
            "fres": mse,  # normalized fit residual at exit (kept for control-flow tests/logging)
            "err": err,
            "err_trusted": err_trusted,  # False -> the accuracy gate skipped it, so must the controller
            "cfl": cfl,
            "dn": dn,  # per-species relative moment deltas this step (exact quadrature, no MC)
            "dE": dE,
            "solution_carry": solution_carry,
            "pin_skipped": pin_skipped,  # species-0 pin-skip flag (no leverage) for the event log
            "telemetry_inj": inj_tuple,  # species-0 (inj_n, se, inj_E, se) for selection-bias; not a curve
        }
