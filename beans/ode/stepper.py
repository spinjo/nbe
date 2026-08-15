"""Implicit x-step solved by a Picard loop of natural-gradient iterations.

The collision is re-evaluated at the live iterate on every Picard pass; the scheme (implicit Euler /
Crank-Nicolson / BDF2) assembles the target from the live and the frozen old-node terms. N species
are coupled jointly (shared Hubble + each leg's f); a single particle is treated as N=1.

EXITS. Each iteration ends in one of four flags: `noop` (converged on the first iterate), `healthy`
(accepted), `stall` (non-contractive -> reject), `cap` (hit `max_iters` -> reject); the post-loop
`err` and `cfl` gates can still turn an accepted iterate into a rejected step. In freeze-out the
mixture cannot fit the collision to full MC precision, so the solve plateaus above the noise floor
rather than reaching chi2_acc -- that plateau is accepted. `min_iters` floors every accept except
`fixed_iters`, which spends a deterministic budget and accepts unconditionally, so no exit decision
conditions on a noise realization. SNR (|C/H|/std) is a reported diagnostic, not a gate.

THE THREE RESIDUAL METRICS. All three reduce the same per-sample residual r = fit - g_target, maxed
over species (the slowest horse sets the pace); they differ only in what they divide by, and each
one gates a different criterion. `_residual_metrics` builds all three in one pass.

  redchi2  ROBUST REDUCED CHI^2, r in MC-NOISE units: median_i(z_i^2)/median(chi^2_1) with
           z = r/max(err_std, weight_rel_floor*max err_std), so a residual at the noise floor reads
           ~1. A noise-free species (max|err_std| <= eps) has no MC floor to divide by and takes
           mean_i((r/sc)^2) on the noise-free scale instead.
           GATES `mc-floor`: accept at redchi2 <= chi2_acc -- "cannot do better at this nsamples".
  sval     FISHER-WEIGHTED MEAN SQUARED RESIDUAL with w = 1/(q*g) -- the optimizer's own objective up
           to the reduction, and UNNORMALIZED (no tolerance scale), so only its RELATIVE motion is
           meaningful. Unlike redchi2 it descends smoothly and flattens at the fixed point.
           GATES `plateau`: accept once the TOTAL relative drop over the last `plateau_patience`
           iterates is <= eta_plateau (_windowed_plateau) -- "cannot do better with this capacity".
           Also gates the `diverged` reject (div_factor on its growth, div_fres on the residual).
  fres     r in LOCAL-ERROR-TOLERANCE units: mean_i((r/sc)^2) with the per-species convergence scale
           sc = atol + rtol*|g_minus| + c_mc*err_std (_conv_scale). That is EXACTLY the band
           _err_terms builds for the embedded truncation error, so sqrt(fres) and `err` are the same
           WRMS quantity: sqrt(fres) is the solve's contribution to the step error, `err` the
           scheme's.
           GATES `tol-conv`: accept at sqrt(fres) <= inner_tol*err. Both sides carry sc, so the scale
           cancels and inner_tol is the pure, scale-free ratio "solve residual / predictor error" --
           the kappa*tol rule of SUNDIALS / DASSL / RADAU with the scheme's own error in place of the
           tolerance. Off (None) by default: the shipped exits anchor to the MC noise floor or to the
           capacity floor, never to the error the step actually commits."""

import math
import time
from dataclasses import dataclass

import torch
import torch.func

from beans.distributed import (
    broadcast_,
    broadcast_list,
    broadcast_module_,
    is_master,
)
from beans.logger import LOGGER

from ..conditioning import ConditionPrior
from ..estimators import ess, jackknife_ratio, max_share, pareto_k, ratio_flux
from ..natgrad.pins import Pins
from ..stratified import sample_stratified
from ..telemetry import REASONS, Telemetry
from .schemes import FrozenSolution, SchemeInputs

# below this fraction of the outer batch a single heavy draw can swing a committed step; advisory
_ESS_WARN_FRAC = 0.1


def _slug(key):
    # a process key ("NeutrinoSelfInteraction:11<->11") becomes a telemetry curve name, which ends up
    # an npz array name
    return "".join(c if c.isalnum() else "_" for c in key).strip("_")


@dataclass
class _Iterate:
    """The per-species state one Picard iterate assembled, shared by the exit tests and the step
    telemetry. Every field but `condition` is an index-aligned list over self.particles."""

    condition: torch.Tensor  # (Ns, condition_dim) outer control points
    ys: list  # (Ns,) outer momenta
    g_targets: list  # the scheme's implicit target
    g_minuses: list  # frozen previous solution at the same y
    errs: list  # embedded local-error estimate (None on a 1st-order / self-start rung)
    err_stds: list  # the target's damped MC noise
    live: list  # CollisionStepTerm at this iterate
    weights: list  # Fisher-Rao GN weights 1/(q*g)
    qs: list  # density the batch was DRAWN from
    gs: list  # fit_quantity at this theta and this draw


class ODEStepper:
    _MEM_POLL_EVERY = 10  # committed steps between GPU-memory samples (mem_get_info syncs)

    def __init__(
        self,
        particles,
        bath,
        optimizer,
        scheme,
        *,
        condition0,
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
        pins=None,
        condition_prior=None,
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
        # semi-implicit (Patankar) rearrangement using the collision's own-leg rate kappa -- same
        # fixed point as plain Picard but contractive at any h*kappa. See schemes.py.
        self.use_patankar = use_patankar
        self.condition0 = condition0  # (1, condition_dim) reference control point
        # draws the step's outer control points instead of replicating condition0
        self.condition_prior = condition_prior or ConditionPrior()
        self.batchsize = batchsize  # Ns outer samples
        self.nsamples = nsamples  # inner MC samples for the collision integral
        # inner-MC chunks averaged per collision (noise / sqrt)
        self.accumulate_nsamples = accumulate_nsamples
        self._ess_warned = False  # rate-limit the low-ESS advisory to once per march
        # inner_tol: inner/outer tolerance coupling, measured against the SCHEME'S OWN embedded error
        # rather than against pi.tol. That is what makes it safe: dt is capped by dlogx_max on
        # best/phi4, so err there is decades below tol and a residual at a fraction of tol would be
        # far LARGER than the truncation it is supposed to hide under (against pi.tol it froze phi4
        # outright, cfl == 0 throughout). Its denominator is only a truncation meter while the
        # history snapshots' own fit error is negligible; where err/sqrt(fres) is O(1) the criterion
        # declines to fire, which is the intended behaviour. None -> off.
        self.inner_tol = inner_tol
        # fixed_iters: exactly this many iterates, accepted unconditionally (the post-loop err/cfl
        # guards still apply). min_iters: APPLIED GN steps before ANY accept may fire, so
        # min_iters=1 forces at least one real step and kills it == 0 noops.
        self.fixed_iters = fixed_iters
        self.min_iters = min_iters
        self.max_iters = max_iters
        self.chi2_acc = chi2_acc  # MC-noise-floor bound (~1 == bulk residual at MC noise)
        self.eta_plateau = eta_plateau  # min relative solve-loss improvement counting as progress
        # div_factor / div_fres: the divergence reject. NOT deletable -- _windowed_plateau's test is
        # one-sided (a GROWING solve loss trivially satisfies "improved by less than eta"), so with
        # this branch gone a non-contractive Picard is accepted as an expressivity plateau.
        self.div_factor = div_factor  # solve-loss growth vs its start that counts as diverging
        # ... AND the residual must be outside the local-error band. Dimensionless despite the name:
        # fres is already normalized by sc, so fres > 1 means "the fit is worse than the tolerance
        # the step is held to". Excludes a warm start sitting AT the fixed point, where sval0 is at
        # the machine floor and relative growth is meaningless.
        self.div_fres = div_fres
        # window of the plateau test -- also a FLOOR on the iteration count whenever plateau is the
        # operative criterion, since _windowed_plateau needs more than this many samples
        self.plateau_patience = plateau_patience
        # consecutive confirmations a state-convergence criterion needs. Separate from
        # plateau_patience: a noise-conditioned window needs several samples to outvote the
        # draw-to-draw noise, a threshold on a noise-free movement needs none.
        self.conv_patience = conv_patience
        self.weight_rel_floor = (
            weight_rel_floor  # relative floor on the per-sample redchi2 std denom
        )
        # beans/natgrad/pins.py owns the whole mechanism (`pins` is its keyword-only knob set);
        # the stepper only decides WHEN it runs -- see `did_pin` in the Picard loop.
        self.pins = Pins(
            self.particles,
            optimizer,
            self._fisher_weight,
            device=condition0.device,
            eps=self.particles[0].eps,
            **(pins or {}),
        )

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
        # reject a step whose Fisher-Rao length (relative move of the fitted g=y^2 f in the solver's
        # own metric) exceeds this (None -> off). See _cfl_step.
        self.cfl_guard = cfl_guard
        # Single-run telemetry collector (always present; the experiment owns and persists it). Each
        # run_step opens a slot (begin_step) and records its per-step / per-Picard curves into it; a
        # direct-construction test gets a throwaway instance.
        self.tel = telemetry or Telemetry(len(self.particles), batchsize=batchsize)
        # draw the outer batch by exact stratified inverse-CDF (beans.stratified) instead of iid --
        # same density, lower variance at equal B; falls back to iid without a stratified_law()
        self._stratified = stratified
        self._mem_poll = 0

        self.eps = self.particles[0].eps

        # un-marched equilibrium partners: enter the collision + shared Hubble, so prepared at the
        # resampled condition_s each step, but carry no trained params (kept out of the batch)
        marched = {id(p) for p in self.particles}
        self._extra_particles = [p for p in (bath.particles or ()) if id(p) not in marched]

    def _condition(self, n):
        if not self.condition_prior.dim:
            return self.condition0.expand(n, -1)  # no axes: no draw, no collective, no sync
        condition = self.condition_prior.sample(
            n, device=self.condition0.device, dtype=self.condition0.dtype
        )
        broadcast_(condition)  # multi-GPU: every rank must condition on the SAME control points
        return condition

    def _g_minus(self, particle, condition, y, params_minus, consts_minus):
        # frozen previous solution y^2*f; functional_call substitutes params without touching the live ones
        def f(r, yy):
            return torch.func.functional_call(particle, params_minus, (r, yy, *consts_minus))

        return torch.func.vmap(f)(condition, y).detach()

    @torch.no_grad()
    def _draw_outer(self, particle, n_per_row):
        # n_per_row outer momenta per control point (NOT self.nsamples, the inner-MC budget). Both
        # paths draw in the particle's own tilted measure and are pure functions of the live state, so
        # _sampling_density recomputes the matching density -- no draw-time log_q threading needed.
        if self._stratified:
            return sample_stratified(particle, n_per_row, return_log_q=False)[0]
        return particle.sample_outer(n_per_row)[0]

    @torch.no_grad()
    def _sampling_density(self, particle, y):
        # q: sampling density per outer point (the density y were DRAWN from). outer_log_prob pairs a
        # 1-D y diagonally (each y_i at its own control point) and applies the exact E^p/<E^p> tilt.
        return particle.outer_log_prob(y).reshape(-1).exp().detach()

    @torch.no_grad()
    def _fisher_weight(self, particle, q, g, y):
        # Fisher-Rao GN weight w = 1/(q*g), shared by the shape GN and the pin channel: with it the
        # scale-direction stationarity sum_i w_i g_i r_i = 0 reads sum_i r_i/q_i = 0, i.e. the
        # unbiased IS-moment match. weight_quantity is a pure passthrough for every ordinary species;
        # a SIGNED one substitutes its positive envelope, keeping w (and every sum of it) positive.
        return 1.0 / (q * particle.weight_quantity(g, y)).clamp(min=self.eps)

    @torch.no_grad()
    def _weights_and_pre_gn(self, particle, condition_s, y):
        # GN fit weights plus (g, q) -- the pre-GN IS-moment inputs -- off the same forward pass, so
        # the pre-GN checkpoint costs zero extra fit_quantity calls
        q = self._sampling_density(particle, y)
        g = particle.fit_quantity(condition_s, y).reshape(-1).detach()
        return self._fisher_weight(particle, q, g, y), g, q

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

    # median of a chi^2_1 variable: normalizes the robust reduced chi^2 to ~1 at the MC noise floor
    _CHI2_1_MEDIAN = 0.454936

    def _conv_scale(self, g_ref, err_std, noisefree=False):
        """Per-species convergence scale for a tolerance-normalized residual (module docstring).

        Ordinary species: sc = atol + rtol*|g_ref| + c_mc*err_std -- exactly the band _err_terms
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
        empty. Combined by MAX downstream, never pooled: pooling dilutes a small heterogeneous block
        by 1/sqrt(N_total) and hides an under-resolved step. Single-sourced so `err` and `fres` are
        guaranteed to be the same WRMS quantity in the same _conv_scale band -- the whole point of
        the inner/outer coupling is that their ratio is meaningful."""
        if any(e is None for e in errs):
            return None
        return [
            (
                (errs[j].reshape(-1) / self._conv_scale(g_minuses[j].reshape(-1), s.reshape(-1)))
                ** 2
            ).mean()
            for j, s in enumerate(err_stds)
            if self.particles[j].limits_step()
        ]

    @torch.no_grad()
    def _residual_metrics(self, ys, g_targets, g_minuses, err_stds, weights, p_hats, errs=None):
        """(redchi2, sval, fres, err, by_species) -- the three residual reductions defined in the
        module docstring, from ONE pass over r = p_hat - g_target, plus the embedded local error when
        `errs` is supplied. Each is maxed over species, so the slowest horse sets the pace and the
        joint mc-floor exit requires EVERY species at its floor. `by_species` is the (redchi2, fres)
        pair of per-species lists; sval is a bare progress signal, so only its max is recorded.
        `err` is None when no embedded estimate exists.

        Two device fetches (noise-free branch selection, then every metric of every species) rather
        than the four the three separate reductions would cost -- and `err` rides along in the second
        one instead of paying a third."""
        n = len(self.particles)
        if not n:
            return 0.0, 0.0, 0.0, None, ([], [])
        noisefree = [
            v <= self.eps
            for v in torch.stack([s.reshape(-1).abs().max() for s in err_stds]).tolist()
        ]
        chi, sv, fr, counts = [], [], [], []
        for j in range(n):
            r = p_hats[j].reshape(-1) - g_targets[j].reshape(-1)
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
        et = None if errs is None else self._err_terms(errs, g_minuses, err_stds)
        got = torch.stack(chi + sv + fr + (et or [])).tolist()  # one fetch for everything
        # host arithmetic from here: a device divide differs from the host in the last ulp, and
        # these numbers drive the exit decision
        chi_by = [got[j] if noisefree[j] else got[j] / self._CHI2_1_MEDIAN for j in range(n)]
        fres_by = [got[2 * n + j] / counts[j] for j in range(n)]
        sval = max(got[n + j] / counts[j] for j in range(n))
        err = None if et is None else max((math.sqrt(v) for v in got[3 * n :]), default=0.0)
        return max(chi_by), sval, max(fres_by), err, (chi_by, fres_by)

    def _pin_batch(self, condition_s, ys, g_targets, weights_list, qs_list, gs_list):
        """Per-species GN batch items. The 5th element is the species' PinChannel, which the
        optimizer binds to make its step free of the pinned moments; the 6th is a fresh-Fisher
        closure w_fn(g) = 1/(q*g), re-evaluated at each line-search candidate instead of the
        `weights` frozen at the pre-step state (q is theta-independent within the iteration)."""

        def w_fn(p, q, y):
            return lambda g_: self._fisher_weight(p, q, g_, y)

        channels = self.pins.build(condition_s, ys, g_targets, weights_list, qs_list, gs_list)
        return [
            (
                condition_s,
                ys[j],
                g_targets[j].detach(),
                weights_list[j],
                channels[j],
                w_fn(p, qs_list[j], ys[j].reshape(-1)),
            )
            for j, p in enumerate(self.particles)
        ]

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
    def _densities(self):
        # per-species mean (number, energy) densities in ONE fetch
        ps = self.particles
        vals = [p.get_number_density() for p in ps] + [p.get_energy_density() for p in ps]
        out = torch.stack([v.mean() for v in vals]).tolist() if ps else []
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
    def _cfl_step(self, condition_s, ys, g_minuses, weights):
        # Relative Fisher-Rao length of the step: sqrt(<dg,dg>_W / <g,g>_W) with dg = g_new - g_minus and
        # the solver's own metric <u,v>_W = sum w u v (w = 1/(q g)). <g,g>_W importance-estimates int g dy
        # ~ n, so this reduces to |dn/n| for a pure scale (corr) move but also sees shape motion -- a
        # generic, n-free "distance the fit moved". Max over species.
        worst = 0.0
        for j, p in enumerate(self.particles):
            if not p.limits_step():
                continue
            g_new = p.fit_quantity(condition_s, ys[j]).reshape(-1)
            dg = g_new - g_minuses[j].reshape(-1)
            w = weights[j].reshape(-1)
            den = float((w * g_new * g_new).sum())
            if den > self.eps:
                worst = max(worst, math.sqrt(float((w * dg * dg).sum()) / den))
        return worst

    @torch.no_grad()
    def _record_flux(self, ys, stages, g_targets, g_minuses, qs_draw):
        """Record the per-step MC-flux telemetry (axes B/E) into self.tel and RETURN the species-0
        injected-moment tuple (inj_n, inj_n_se, inj_E, inj_E_se) for run_march's selection-bias
        accounting (this quantity is NOT itself a stored curve).

        Records rate_n/E (+se, the raw collision-flux estimator), jack_n/E, and joint_rate_n/E (+se,
        num/den concatenated across LIVE species before the ratio -- the only channels that see
        cross-species transfer, so recorded only for n_species>1). Costs no collision evaluations.

        Everything is untilted to NUMBER units first: at p != 1 the native g_p is not the physical
        flux. Exact no-op at the default g_power == 1."""
        tel = self.tel
        # the density the batch was actually DRAWN from, not a re-evaluation at the current theta: a
        # noop exit resolves its moments after the loop, so recomputing here would reweight every
        # ratio below by q_draw/q'. Clamped like every other q consumer -- _sampling_density exp()s a
        # log-density, which underflows to 0 in the far tail and would divide by zero.
        qs = [q.reshape(-1).clamp(min=self.eps) for q in qs_draw]
        Es, sn, gmn, tn = [], [], [], []
        for j, p in enumerate(self.particles):
            y = ys[j].reshape(-1)
            Es.append(p.get_energy(y).reshape(-1))
            sn.append(p.to_number_units(y, stages[j].step_term.reshape(-1)))
            gmn.append(p.to_number_units(y, g_minuses[j].reshape(-1)))
            tn.append(p.to_number_units(y, g_targets[j].reshape(-1)))

        q, E = qs[0], Es[0]
        inj = {}
        for c, h in (("n", torch.ones_like(E)), ("E", E)):
            F, se = ratio_flux(h, sn[0] / q, gmn[0] / q)  # live-iterate collision flux (rate)
            tel.rec(f"rate_{c}", F)
            tel.rec(f"rate_{c}_se", se)
            inj[c] = ratio_flux(h, (tn[0] - gmn[0]) / q, gmn[0] / q)  # applied increment
        # jackknife ratio-bias, as a RELATIVE bias (bias/|a_full|) so jack_n/jack_E are dimensionless
        a_n, jack, _ = jackknife_ratio(tn[0] / q, gmn[0] / q)
        tel.rec("jack_n", jack / max(abs(a_n), self.eps))
        a_E, jackE, _ = jackknife_ratio(E * tn[0] / q, tn[0] / q)
        tel.rec("jack_E", jackE / max(abs(a_E), self.eps))

        # joint cross-species rate: per-species num/den concatenated (not averaged) before the ratio;
        # for n_species==1 identical to rate_*, so recorded only when there is transfer to probe.
        if len(self.particles) > 1:
            s_over_q = torch.cat([s / qj for s, qj in zip(sn, qs, strict=True)])
            g_over_q = torch.cat([g / qj for g, qj in zip(gmn, qs, strict=True)])
            E_all = torch.cat(Es)
            for c, h in (("n", torch.ones_like(E_all)), ("E", E_all)):
                F, se = ratio_flux(h, s_over_q, g_over_q)
                tel.rec(f"joint_rate_{c}", F)
                tel.rec(f"joint_rate_{c}_se", se)

        return (inj["n"][0], inj["n"][1], inj["E"][0], inj["E"][1])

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
    def _fold(vals, reduce):
        # collapse a per-species (or per-process) diagnostic list to one scalar; None if empty
        vals = [v for v in (vals or []) if v is not None]
        return reduce(vals) if vals else None

    @staticmethod
    def _mean(vals):
        return float(sum(vals) / len(vals))

    def _rec_iter_diag(self, info, redchi2, fres, sval, madnis_diag):
        # Record this Picard iteration's fit/conditioning (axis D) into the telemetry slot's ragged
        # per-iteration trajectories. Optimizer diagnostics are folded worst-species.
        tel = self.tel

        def fold(key, reduce):
            return self._fold(info.get(key), reduce)

        tel.rec_iter("redchi2", redchi2)
        tel.rec_iter("fres", fres)
        tel.rec_iter("sval", sval)
        tel.rec_iter("step_scale", fold("step_scale", self._mean))
        smax, smin = fold("sigma_max", max), fold("sigma_min", min)
        tel.rec_iter("cond", (smax / smin) if (smax and smin and smin > 0) else None)
        tel.rec_iter("rank_kept", fold("rank", lambda v: int(min(v))))
        tel.rec_iter("rank_trunc", fold("n_truncated", lambda v: int(max(v))))
        # damped dof tr(F(F+lambda)^-1): unlike rank_kept it responds to diag_shift, which is
        # what actually suppresses the tail when rcond is null
        tel.rec_iter("dof", fold("dof", lambda v: float(min(v))))
        tel.rec_iter("tr_norm", fold("metric_norm_sq", lambda v: math.sqrt(float(sum(v)))))
        tel.rec_iter("tr_scale", fold("cap_scale", lambda v: float(min(v))))
        tel.rec_iter("tr_capped", fold("cap_active", lambda v: float(any(v))))
        # bath.madnis.training_step's dict-of-dicts {process key: diag_or_None}: a process with no
        # trainer, or whose batch was skipped, contributes None
        mad = [d for d in (madnis_diag or {}).values() if d is not None]
        for key in ("loss_pre", "loss_post", "gnorm", "ess"):
            tel.rec_iter(f"madnis_{key}", self._fold([d[key] for d in mad], self._mean))

    # exit-flag/reason <-> int codes for the defensive cross-rank broadcast (no-op single-process)
    _FLAG_CODES = {None: 0, "noop": 1, "healthy": 2, "stall": 3, "cap": 4}
    _FLAG_BY_CODE = {v: k for k, v in _FLAG_CODES.items()}
    _REASON_CODES = {None: 0, **{r: i for i, r in enumerate(REASONS, start=1)}}
    _REASON_BY_CODE = {v: k for k, v in _REASON_CODES.items()}

    def _sync_flag(self, flag, reason=None):
        # all ranks adopt the master's exit decision (flag AND reason) so the Picard loop breaks in
        # lockstep and every rank's telemetry agrees (the inputs are already identical via all-reduce,
        # but this guards against any rank-dependent drift)
        codes = broadcast_list(
            [self._FLAG_CODES[flag], self._REASON_CODES[reason]],
            self.condition0.device,
            torch.long,
        )
        return self._FLAG_BY_CODE[codes[0]], self._REASON_BY_CODE[codes[1]]

    @torch.no_grad()
    def _freeze_previous(self, logx_minus, rho_coll):
        """Prepare every species at logx_minus and snapshot the previous solution.

        Returns (params_minus, consts_minus, n_old, e_old): the per-species theta snapshot and its
        theta-independent constants (what _g_minus replays), plus the exact-quadrature number and
        energy moments that are this step's dn/dE baseline."""
        for p in (*self.particles, *self._extra_particles):
            p.set_logx(logx_minus)
            p.prepare(rho_coll)
        n_old, e_old = self._densities()
        params_minus = [
            {n: t.detach().clone() for n, t in p.named_parameters()} for p in self.particles
        ]
        # the frozen-solution eval closes over row 0's constants, so they must not depend on it
        consts_all = [p.natgrad_constants(rho_coll) for p in self.particles]
        if self.condition_prior.dim:
            assert all(bool((c == c.reshape(-1)[0]).all()) for cs in consts_all for c in cs), (
                "natgrad_constants vary across control points; _g_minus cannot collapse them"
            )
        consts_minus = [tuple(c.reshape(-1)[0].detach() for c in cs) for cs in consts_all]
        return params_minus, consts_minus, n_old, e_old

    def _assemble(self, condition, dlogx, frozen, history):
        """One Picard iterate: draw the outer batch, evaluate the collision at the live state, build
        each species' scheme target and its GN fit weights. Returns (_Iterate, collision seconds)."""
        params_minus, consts_minus = frozen
        old, dlogx_prev, old2, dlogx_prev2 = history
        # prepare ALL species at the live iterate before assembling any step term (each collision
        # reads every species' f), else species 0's target would use species 1's stale distribution
        for p in (*self.particles, *self._extra_particles):
            p.prepare(condition)
        ys, g_targets, errs, err_stds, g_minuses, live_steps = [], [], [], [], [], []
        n_prev, wall = self.scheme.n_prev_solutions, 0.0
        for j, p in enumerate(self.particles):
            y = self._draw_outer(p, 1).reshape(-1).detach()  # (Ns,) outer momenta
            broadcast_(y)  # multi-GPU: all ranks integrate the SAME outer points
            t_coll = time.monotonic()
            live = self.bath.get_collision_step_term(
                y, self.nsamples, ip=self.ips[j], accumulate=self.accumulate_nsamples
            )
            wall += time.monotonic() - t_coll
            g_minus = self._g_minus(p, condition, y, params_minus[j], consts_minus[j])
            # solution history: g_{n-1}/g_{n-2} at the resampled y, replayed from the carried frozen
            # snapshots (params + consts) -- no old-time collision evaluation, no interpolation
            g_minus2 = (
                self._g_minus(p, condition, y, old[j].params, old[j].consts)
                if (n_prev >= 1 and old is not None)
                else None
            )
            g_minus3 = (
                self._g_minus(p, condition, y, old2[j].params, old2[j].consts)
                if (n_prev >= 2 and old2 is not None)
                else None
            )
            # Semi-implicit (Patankar) solve: hand the scheme the own-leg relaxation rate kappa and
            # g_live = the fit value the live collision was evaluated at (current iterate, same g_p
            # units as g_minus/step_term), so it can rearrange to the contractive point.
            kappa = live.kappa if self.use_patankar else None
            g_live = (
                p.fit_quantity(condition, y).reshape(-1).detach() if self.use_patankar else None
            )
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
            self._push_committed_flux(self.ips[j], y, live, g_target, g_live, kappa)
            ys.append(y)
            g_targets.append(g_target)
            errs.append(err)
            err_stds.append(err_std)
            g_minuses.append(g_minus)
            live_steps.append(live)

        weights, qs, gs = [], [], []
        for j, p in enumerate(self.particles):
            w_j, g_j, q_j = self._weights_and_pre_gn(p, condition, ys[j])
            weights.append(w_j)
            qs.append(q_j)
            gs.append(g_j.reshape(-1))
        itr = _Iterate(
            condition, ys, g_targets, g_minuses, errs, err_stds, live_steps, weights, qs, gs
        )
        return itr, wall

    @torch.no_grad()
    def _record_step_telemetry(self, itr, res_by, dn, dE, n_old, e_old, dlogx):
        """Per-species step telemetry (axes B/D/E/F) into the open slot. Returns the species-0
        injected-moment tuple for run_march's selection-bias accounting."""
        tel = self.tel
        self.pins.record(tel, n_old, e_old)  # E-axis: solve/pin motion, lengths, joint totals
        tel.rec_species("drift_n", dn)
        tel.rec_species("drift_E", dE)
        # D-axis: the terminal iterate's residual split by species. The step scalars `redchi2` and
        # `fres` are maxes, so without this "which species is holding the exit up" (and whether a
        # noise-free species is setting chi2 against a 1e-10 scale) is unanswerable.
        tel.rec_species("redchi2", list(res_by[0]))
        tel.rec_species("fres", list(res_by[1]))
        # B-axis reliability on the collision-flux weights s/q: the per-sample terms of
        # rate_n = sum(s/q)/sum(g_minus/q), the flux this step commits.
        qs = [q.clamp(min=self.eps) for q in itr.qs]
        u_list = [s.step_term.reshape(-1) / q for s, q in zip(itr.live, qs, strict=True)]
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
                for w, g, t in zip(itr.weights, itr.gs, itr.g_targets, strict=True)
            ],
        )
        tel.rec_species("snr", self._snr_by_species(itr.live))
        # IS-integrated relative MC sigma of the step term, sum(std/q)/sum(|s|/q): the in-march
        # analogue of the paper sigma_bar -- per-sample sampling quality, comparable across runs
        # at equal collision.nsamples (the madnis variance-reduction meter).
        tel.rec_species(
            "sigma_rel",
            [
                float(
                    (s.std.reshape(-1) / q).sum()
                    / (s.step_term.reshape(-1).abs() / q).sum().clamp(min=self.eps)
                )
                for s, q in zip(itr.live, qs, strict=True)
            ],
        )
        self._warn_low_ess(ess_list, tail_k_list)
        # F-axis per-species stiffness diagnostic.
        tel.rec_species(
            "hkappa",
            [float((dlogx * s.kappa).median()) if s.kappa is not None else None for s in itr.live],
        )
        # inner-MC budget split per collision process (empty unless a species has >1 process):
        # the count this step drew and the committed per-sample sigma that set it.
        for key, (count, sigma) in self.bath.allocation_report().items():
            tel.rec(f"alloc_n_{_slug(key)}", count)
            tel.rec(f"alloc_sigma_{_slug(key)}", sigma)
        return self._record_flux(itr.ys, itr.live, itr.g_targets, itr.g_minuses, itr.qs)

    @torch.no_grad()
    def _record_gpu_memory(self):
        # device-wide used (mem_get_info; sees madspace's own allocations, which the torch allocator
        # misses) + torch peak (monotone; NOT reset, so base_experiment's end-of-run report stays
        # intact). Guarded on an initialized context so CPU runs never create one; mem_get_info is a
        # driver call (implies a sync), so sample it rather than poll every step.
        self._mem_poll += 1
        if self._mem_poll % self._MEM_POLL_EVERY != 1:
            return
        if not (torch.cuda.is_available() and torch.cuda.is_initialized()):
            return
        free_b, total_b = torch.cuda.mem_get_info()
        self.tel.rec("gpu_used_gb", (total_b - free_b) / 1024**3)
        self.tel.rec("gpu_peak_gb", torch.cuda.max_memory_allocated() / 1024**3)

    def run_step(self, logx_minus, logx_new, old_solutions=None, dlogx_prevs=None):
        """One logx-step. Warm-starts from the live (logx_minus) params; on exit they are the logx_new
        solution. `old_solutions` is `[FrozenSolution list at g_{n-1}, at g_{n-2}]` (newest first;
        missing/short -> self-start one rung lower) and `dlogx_prevs` the parallel `[h_n, h_{n-1}]`,
        for multistep schemes (BDF2, CrankNicolson). Returns a compact control-flow dict {flag,
        reason, converged, iters, fres, err, err_trusted, cfl, solution_carry, pin_skipped,
        telemetry_inj}; every metric curve is recorded into self.tel (opened here via begin_step).
        Converged when the inner Picard loop accepts (flag healthy/noop) and -- when an embedded
        estimate is available and tol is set -- the local error is within tolerance. `reason` names
        which criterion fired (one of beans.telemetry.REASONS); `telemetry_inj` is the species-0
        injected-moment tuple for run_march's selection-bias accounting (not itself a stored
        curve)."""
        self.tel.begin_step()  # a retry re-opens: only the committed attempt reaches the curves

        def _at(lst, k):
            return lst[k] if lst is not None and len(lst) > k else None

        # (g_{n-1}, h_n, g_{n-2}, h_{n-1}) for the multistep schemes
        history = (
            _at(old_solutions, 0),
            _at(dlogx_prevs, 0),
            _at(old_solutions, 1),
            _at(dlogx_prevs, 1),
        )
        # one outer batch for everything: the collision requires B=Ns, and the fit/GN/pin/telemetry
        # all read the same control points
        condition_s = self._condition(self.batchsize)
        dlogx = logx_new - logx_minus

        # multi-GPU: sync warm-start/restored params before freezing
        broadcast_module_(self.particles)
        params_minus, consts_minus, n_old, e_old = self._freeze_previous(logx_minus, condition_s)
        # Picard iterations at logx_new
        for p in (*self.particles, *self._extra_particles):
            p.set_logx(logx_new)
        flag, reason, used = None, None, 0
        redchi2, sval, fres = math.inf, math.inf, math.inf
        err_now = None  # terminal iterate's embedded local error (None until a scheme supplies one)
        res_by = ([], [])  # per-species (redchi2, fres) of the terminal iterate
        sval_hist, sval0 = [], None  # windowed plateau tracker (see the exit block)
        tol_conv = 0  # consecutive iterates with sqrt(fres) <= inner_tol*err
        theta_moved = False  # last iteration wrote theta -> the post-loop reads need a re-prepare
        itr = None  # terminal iterate's per-species state; stays None if no pass ever ran
        # per-attempt wall split: collision assembly (sampling+integrand; madspace syncs internally,
        # so monotonic() around the call is meaningful on CUDA) vs madnis flow training
        wall_coll = wall_train = 0.0
        self.pins.begin_step()  # zero this step's per-species gn/pin IS-moment sums
        it = 0
        while True:
            if it >= self.max_iters:
                flag, reason = "cap", "max-iters"
                break
            used = it + 1
            itr, dt_coll = self._assemble(condition_s, dlogx, (params_minus, consts_minus), history)
            wall_coll += dt_coll
            # the pin's same-batch pre-GN moment checkpoint, off the forward pass just taken
            pre_gn = self.pins.baseline(itr.ys, itr.qs, itr.gs)

            t_train = time.monotonic()
            # score-fit at the SAME state the samples were drawn under
            madnis_diag = self.bath.madnis.training_step(during_march=True)
            wall_train += time.monotonic() - t_train

            # itr.gs is fit_quantity at this theta and this draw; reuse it instead of another
            # vmapped forward pass (nothing writes theta since it was built)
            redchi2, sval, fres, err_now, res_by = self._residual_metrics(
                itr.ys, itr.g_targets, itr.g_minuses, itr.err_stds, itr.weights, itr.gs, itr.errs
            )
            if sval0 is None:
                sval0 = sval
            sval_hist.append(sval)
            plateaued = self._windowed_plateau(sval_hist, self.plateau_patience, self.eta_plateau)
            # inner/outer coupling: the solve residual against the SCHEME'S OWN predictor error, both
            # in the same _conv_scale band so the scale cancels per species. No estimate (1st-order
            # scheme, or a multistep self-start rung) -> the criterion is simply inactive for that
            # step and the old exits govern.
            tol_conv = (
                tol_conv + 1
                if (
                    self.inner_tol is not None
                    and err_now is not None
                    and math.sqrt(fres) <= self.inner_tol * err_now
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
                # solving further buys accuracy this step size cannot use. The `it >= 1` floor stops
                # a march from freezing at iterate 0 and reporting a perfect n/n0 because nothing
                # moved -- a frozen march is invisible to the leak meters. NOT a `noop` exit either:
                # a converged solve says nothing about TRUNCATION, so the err gate must still run.
                flag, reason = "healthy", "tol-conv"
            elif redchi2 <= self.chi2_acc and can_accept:  # residual reached the MC noise floor
                flag, reason = ("noop" if it == 0 else "healthy"), "mc-floor"
            elif it >= 1 and fres > self.div_fres and sval > self.div_factor * sval0:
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
            apply_now = flag is None  # apply=True only when stepping (flag None)
            # a noop applies no shape step but still advances logx, so its moment drift is resolved
            # here; rejected exits (stall/cap) must not move theta at all
            did_pin = apply_now or flag == "noop" or (self.pins.on_exit and flag == "healthy")
            # A terminal iteration that neither applies nor pins would pay a full Gauss-Newton
            # factorization for one telemetry point (whose step_scale is None anyway) -- skip both it
            # and the batch build. `flag` is decided above, so did_pin never depends on `info`.
            info = {}
            if did_pin:
                batch = self._pin_batch(
                    condition_s, itr.ys, itr.g_targets, itr.weights, itr.qs, itr.gs
                )
                if is_master():
                    info = self.optimizer.step_batch(batch, apply=apply_now) or {}
                    # pin solve after the shape GN; the broadcast below propagates both. Runs with
                    # both pins off too, to keep the gn checkpoint telemetry fresh.
                    self.pins.solve(condition_s, itr.ys, itr.qs, pre_gn=pre_gn)
            else:
                self.pins.clear()
            theta_moved = did_pin
            broadcast_module_(self.particles)  # propagate the master update + pin solve to workers
            self.pins.sync(accumulate=did_pin)  # to the workers, then into this step's totals
            self._rec_iter_diag(info, redchi2, fres, sval, madnis_diag)
            if flag is not None:  # accepted (noop/healthy) or rejected (stall): theta left in place
                break
            it += 1

        # multistep carry: this step's frozen g_n (params + consts at logx_minus) is next step's g_{n-1}
        solution_carry = (
            [FrozenSolution(params_minus[j], consts_minus[j]) for j in range(len(self.particles))]
            if self.scheme.needs_prev_solution
            else None
        )
        err, cfl, inj_tuple = None, None, None
        err_trusted = True  # set with the accuracy gate below; rejected exits never reach it
        accepted = flag in ("healthy", "noop")
        if itr is not None:
            if theta_moved:  # the terminal iteration wrote theta past the state it prepared at
                # (cap applies on the prior iter and never re-prepares; a noop solves its moments
                # after the exit). Refresh prepare() before any fit_quantity/get_*_density below.
                for p in (*self.particles, *self._extra_particles):
                    p.prepare(condition_s)
            # Fisher-Rao step length: a generic "big jump" bound that rejects runaways, caps
            # accumulation creep in the stiff tail, and still allows large steps where the solution is
            # genuinely frozen (cfl ~ 0). Cheap (no collision MC), computed on every usable exit as a
            # diagnostic even when the guard is off.
            cfl = self._cfl_step(condition_s, itr.ys, itr.g_minuses, itr.weights)
            n_new, e_new = self._densities()
            # this step's per-species relative moment deltas (exact quadrature, no MC)
            dn = [
                (a - b) / max(abs(b), p.number_floor(), self.eps)
                for a, b, p in zip(n_new, n_old, self.particles, strict=True)
            ]
            dE = [
                (a - b) / max(abs(b), p.energy_floor(), self.eps)
                for a, b, p in zip(e_new, e_old, self.particles, strict=True)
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
            # up as a huge relative move of g=y^2*f, which cfl already measures -- reject and retry at
            # a smaller dlogx. Unconditional collective: a rank-dependent cfl must not decide whether
            # _sync_flag is called, or disagreeing ranks deadlock instead of converging on one flag.
            runaway = self.cfl_guard is not None and cfl is not None and cfl > self.cfl_guard
            flag, reason = self._sync_flag(flag, "cfl" if runaway else reason)
            if runaway:
                accepted = False

        # --- step-level telemetry (recorded into the open slot; not returned) ---------------------
        tel = self.tel
        if itr is not None:
            inj_tuple = self._record_step_telemetry(itr, res_by, dn, dE, n_old, e_old, dlogx)
        # per-attempt wall split (committed attempt only; run_march's wall_dt covers the whole slot)
        tel.rec("wall_coll", wall_coll)
        if self.bath.madnis.enabled:
            tel.rec("wall_train", wall_train)
        self._record_gpu_memory()
        # scalar step meters (axes C/D/F).
        tel.rec("fres", fres)
        tel.rec("sval", sval)
        tel.rec("err", err)
        tel.rec("cfl", cfl)
        tel.rec("iters", used)
        tel.rec("flag", flag)
        tel.rec("reason", reason)
        tel.rec("converged", accepted)

        return {
            "flag": flag,
            "reason": reason,
            "converged": accepted,
            "iters": used,
            "fres": fres,  # normalized fit residual at exit (kept for control-flow tests/logging)
            "err": err,
            "err_trusted": err_trusted,  # False -> the accuracy gate skipped it, so must the controller
            "cfl": cfl,
            "solution_carry": solution_carry,
            "pin_skipped": bool(self.pins.diag[0].skipped) if self.particles else False,
            "telemetry_inj": inj_tuple,  # species-0 (inj_n, se, inj_E, se) for selection-bias
        }
