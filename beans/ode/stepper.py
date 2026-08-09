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
from experiments.logger import LOGGER

from ..conditioning import legendre_features
from ..natgrad.moments import MomentChannel
from ..particle import G_MEASURE_POWERS
from ..stratified import sample_stratified
from ..telemetry import Telemetry, ess, max_share, pareto_k
from .nodes import FrozenSolution

# below this fraction of the outer batch a single heavy draw can swing a committed step; advisory
_ESS_WARN_FRAC = 0.1


class ODEStepper:
    # backtracking ladder of the moment solve: accept an alpha only if it halves max|r| outright,
    # else roll the whole move back (see _moment_solve)
    _MOMENT_BACKTRACKS = 12
    _MOMENT_MIN_DROP = 0.5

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
        state_tol=None,
        fixed_iters=None,
        min_iters=0,
        chi2_acc=1.2,
        eta_plateau=0.05,
        patience=3,
        div_factor=5.0,
        div_fres=1.0,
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
        c_mc=1.0,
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
        # n_tol: convergence on the physical abundance n (an integral, so well-determined even when
        # the per-sample shape residual stays noisy). Accept once |dn|/n < n_tol for `patience` iters.
        # None -> off (shape-based exit only).
        self.n_tol = n_tol
        # state_tol: NOISE-INDEPENDENT acceptance -- the (n, E) fixed point. Accept once the max
        # relative (n, E) movement across species between Picard iterates stays < state_tol for
        # `patience` iters. Thresholds live in state units (not sigma units), so the exit cannot
        # chase a favorable noise draw; the moments are integrals, well-determined below sigma.
        self.state_tol = state_tol
        # fixed_iters: fully deterministic budget -- run exactly this many iterates, accept
        # unconditionally. NO accept/reject/plateau/divergence decision ever conditions on a noise
        # realization (the selection-bias-free control arm; runaways still hit the post-loop
        # err/cfl guards).
        self.fixed_iters = fixed_iters
        # min_iters: floor before ANY accept fires (mc-floor/plateau/n-conv/state-conv). Kills the
        # it=0 "noop" class where a single consistent-within-sigma draw exits without absorbing
        # anything, and de-biases early exits by letting the contraction settle first.
        self.min_iters = min_iters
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
        # moment_on_exit: run the moment solve on the accepted TERMINAL iterate as well. Without it
        # the exit iterate pushes its committed flux to the EM sink (_push_committed_flux) while the
        # nu state keeps the previous iterate's moments -- the two sides of the energy books see
        # different fluxes on every step's last iterate.
        self.moment_on_exit = moment_on_exit
        # K Legendre coefficients of a moment's error curve over the prior that the pin matches; a
        # plain IS sum over many control points would pin only the prior average. K=1 == that sum.
        self.moment_rho_order = int(moment_rho_order)
        assert self.moment_rho_order >= 1, "moment_rho_order must be >= 1"

        # embedded-error acceptance (CN); tol=None -> accept on the exit flag alone (Euler/fixed/adaptive)
        self.tol = tol
        self.atol = atol
        self.rtol = rtol
        # noise-free convergence scale (std ~ 0 species): sc = noisefree_atol + noisefree_rtol*|g|.
        # Kept OFF the global atol=1e-6, which can be ~|g| for such a species and would floor its exit
        # residual, letting a one-signed per-step GN-inversion bias accumulate over the march. Tight ->
        # the fit is driven to ~machine each step. Only touches noise-free species.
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
        bath_particles = getattr(bath, "particles", None)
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
        return getattr(particle, "g_measure", "number")

    @torch.no_grad()
    def _draw_outer(self, particle, nsamples):
        # one outer momentum batch per species slot, from the resolved measure. Both paths are pure
        # functions of the live state, so _sampling_density recomputes the matching density -- no
        # draw-time log_q threading needed. sample_stratified dispatches on measure itself and falls
        # back to plain iid when the particle declares no stratified_law.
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

    @staticmethod
    def _weight_quantity(particle, g, y):
        # the particle's POSITIVE weight quantity (AbstractParticle.weight_quantity); toy doubles
        # without the hook fall back to g itself, the pre-hook behaviour
        fn = getattr(particle, "weight_quantity", None)
        return g if fn is None else fn(g, y)

    @staticmethod
    def _limits_step(particle) -> bool:
        # does this species' error / move gate the step size? (AbstractParticle.limits_step)
        fn = getattr(particle, "limits_step", None)
        return True if fn is None else bool(fn())

    @staticmethod
    def _moment_floor(particle, kind: str) -> float:
        # positive floor for the relative n/E meters; 0 (unchanged |n| normalization) by default
        fn = getattr(particle, f"{kind}_floor", None)
        return 0.0 if fn is None else float(fn())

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
        # Like _weights, but also returns (g, q) -- the pre-GN IS-moment inputs -- from the same
        # forward pass, so the pre-GN checkpoint costs zero extra fit_quantity calls.
        # weight_quantity is a pure passthrough for every ordinary species; a SIGNED one substitutes
        # its positive envelope, keeping w = 1/(q*.) (and every downstream sum of it) positive.
        if q is None:
            q = self._sampling_density(particle, y)
        g = particle.fit_quantity(rho_s, y).reshape(-1).detach()
        return self._fisher_weight(q * self._weight_quantity(particle, g, y)), g, q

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
        # species (std ~ 0) has no MC floor to divide by: judge convergence by the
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

    def _reduced_chi2(self, rho_s, ys, g_targets, stds, p_hats=None):
        # worst-species reduced chi^2: the joint mc-floor exit requires EVERY species at its floor.
        by = self._reduced_chi2_by_species(rho_s, ys, g_targets, stds, p_hats)
        return max(by) if by else 0.0

    @torch.no_grad()
    def _solve_loss(self, rho_s, ys, g_targets, weights, p_hats=None):
        # Smooth convergence metric: the fisher-weighted mean squared residual Sum w_i r_i^2, exactly
        # the optimizer's own objective. Unlike redchi2 (noisy at the expressivity-limited tail) it
        # descends smoothly and flattens at the fixed point, giving a reliable plateau/divergence signal.
        # Worst-species, so the slowest horse sets the pace.
        worst = 0.0
        for j in range(len(self.particles)):
            p = self.particles[j]
            p_hat = p.fit_quantity(rho_s, ys[j]) if p_hats is None else p_hats[j]
            r = p_hat - g_targets[j]
            worst = max(worst, float((r * r * weights[j]).sum()) / max(r.numel(), 1))
        return worst

    @torch.no_grad()
    def _solve_loss_norm(self, rho_s, ys, g_targets, g_minuses, stds, p_hats=None):
        # Reported stepping metric `fres`: the fit residual in err's noise scale, mean((r/sc)^2) with
        # r = fit - target, sc = atol + rtol*|g| + c_mc*sigma. Dimensionless and comparable across x;
        # <1 the fit beats the local noise/tol scale, >1 the pointwise fit is expressivity-limited
        # (though the integral n can still conserve).
        worst = 0.0
        for j in range(len(self.particles)):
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
    def _fresh_fisher(self, p, q, g, y):
        # 1/(q*g) recomputed at the post-step g so the pin channel and the shape GN see one metric.
        return self._fisher_weight(q * self._weight_quantity(p, g, y))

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
    def _moment_functionals(self, p, y, q, h, targets, phi):
        """(k,) row functionals m_k(h) of a NUMBER-units h, in _moment_rows' scaling and column order
        (base row outer, Legendre feature inner)."""
        n_t, e_t, ebar_t = targets[0], targets[1], targets[2]
        hq = h / q
        base = []
        if self._do_number:
            base.append(hq / n_t)
        if self._do_energy and abs(e_t) > self.eps:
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
        n_t = float((inv_q * tn).sum())
        if n_t <= self.eps:
            return None
        num = inv_q * p.get_energy(y).reshape(-1) * tn
        ebar_t = float(num.sum()) / n_t
        if self._debias_pin:
            ebar_t -= self._jackknife_ratio(num, inv_q * tn)[1]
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
        g_power = getattr(p, "g_power", 1)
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
        """(relative residual (k,), n, e) at the live iterate, in the rows' own scaling."""
        n_t, e_t, ebar_t, m_t = targets
        g = self._to_number_units(p, y, p.fit_quantity(rho_s, y).reshape(-1).detach())
        inv_q = 1.0 / q
        n = float((inv_q * g).sum())
        e = float((inv_q * p.get_energy(y).reshape(-1) * g).sum())
        if phi is not None:
            return m_t - self._moment_functionals(p, y, q, g, targets, phi), n, e
        r = []
        if self._do_number:
            r.append((n_t - n) / n_t)
        if self._do_energy and abs(e_t) > self.eps:
            r.append((ebar_t * n - e) / e_t)  # target: e - <E>_t*n == 0, i.e. <E> == <E>_t
        return torch.tensor(r, dtype=g.dtype, device=g.device), n, e

    @torch.no_grad()
    def _relinearize(self, j, p, rho_s, y, q, targets):
        # Re-bind the channel on a fresh Jacobian + Fisher weight at the live theta. q is
        # theta-independent within the iteration (the draw is fixed), so only g and J move.
        g = p.fit_quantity(rho_s, y).reshape(-1).detach()
        w = self._fresh_fisher(p, q, g, y)
        rows = self._moment_rows(p, y, q, w, targets, phi=self._rho_features(rho_s))
        solver = self.optimizer.relinearize(j, rho_s, y, w)
        return MomentChannel(rows, float((w * g * g).sum()), rcond=self.moment_rcond).bind(solver)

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
            r, gn_n, gn_E = self._moment_state(p, rho_s, y, q, tg, phi=phi)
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
            snap, worst, n2, e2 = self.optimizer.snapshot(j), float(r.abs().max()), gn_n, gn_E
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
                    r_try, n_try, e_try = self._moment_state(p, rho_s, y, q, tg, phi=phi)
                    new = float(r_try.abs().max())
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
        w_fn(g) = 1/(q*g), re-evaluated by the line search at each backtracking candidate instead of
        the `weights` frozen at the pre-step state, fixing the stale-weight bias during a fast
        transient (q is theta-independent within the iteration, so this is free)."""

        def w_fn(p, q, y):
            return lambda g_: 1.0 / (q * self._weight_quantity(p, g_, y)).clamp(min=self.eps)

        batch, channels, targets = [], [], []
        phi = self._rho_features(rho_s)
        for j, p in enumerate(self.particles):
            y, q, w = ys[j].reshape(-1), qs_list[j], weights_list[j]
            # targets whenever the species has a channel at all (they also key the pins-off gn
            # checkpoint); rows only when something is actually pinned
            tg = (
                self._moment_targets(p, y, q, g_targets[j], phi=phi)
                if getattr(p, "supports_pins", False)
                else None
            )
            rows = (
                None
                if (tg is None or not self._pin_on)
                else self._moment_rows(p, y, q, w, tg, phi=phi)
            )
            ch = (
                None
                if rows is None
                else MomentChannel(
                    rows, float((w * gs_list[j] ** 2).sum()), rcond=self.moment_rcond
                )
            )
            channels.append(ch)
            targets.append(tg)
            batch.append((rho_s, ys[j], g_targets[j].detach(), w, ch, w_fn(p, q, y)))
        return batch, channels, targets

    def _sync_pin_diag(self):
        """Broadcast the master-only-computed per-species moment diagnostics (realized motion, move
        length, checkpoint deltas) to worker ranks in one packed call. No-op single-process; called
        unconditionally on every rank (worker input is ignored, only rank-0's content matters)."""
        n = len(self.particles)
        lists = (
            self._mom_dn,
            self._mom_dE,
            self._mom_len,
            self._gn_n,
            self._gn_E,
            self._pin_n,
            self._pin_E,
        )
        flat = broadcast_floats([v for lst in lists for v in lst])
        (
            self._mom_dn,
            self._mom_dE,
            self._mom_len,
            self._gn_n,
            self._gn_E,
            self._pin_n,
            self._pin_E,
        ) = (flat[k * n : (k + 1) * n] for k in range(len(lists)))

    @torch.no_grad()
    def _pin_load(self, rho_s, ys, g_targets):
        """Species-0 pin-load: the fraction of the fit residual lying along the number / energy moment
        direction in the W-metric (a cosine; large -> the shape solve left number/energy on the table
        for the moment solve to absorb). In whitened coordinates the moment row IS that direction, so
        this is the cosine between the row and the whitened residual, and the row scaling drops out.
        Returns (None, None) without a moment channel. Computed independent of pin_number/pin_energy."""
        j, p = 0, self.particles[0]
        if not getattr(p, "supports_pins", False):
            return None, None
        y = ys[j].reshape(-1)
        g_native = p.fit_quantity(rho_s, y).reshape(-1).detach()
        q = self._sampling_density(p, y)
        w = self._fresh_fisher(p, q, g_native, y)  # NATIVE Fisher weight (pure at any g_measure)
        targets = self._moment_targets(p, y, q, g_targets[j])
        if targets is None:
            return None, None
        rows = self._moment_rows(p, y, q, w, targets, number=True, energy=True)
        r = w.sqrt() * (g_targets[j].reshape(-1) - g_native)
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
        return [float((s.step_term.abs() / s.std.clamp(min=self.eps)).median()) for s in live_steps]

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
    def _error_norm(self, errs, g_minuses, stds):
        # Embedded per-sample error e_s vs a noise-interlocked tolerance scale
        # sc_s = atol + rtol*|g| + c_mc*sigma_e (sigma_e == the target std for CN): a noise-dominated
        # estimate (e_s ~ sigma_e, e.g. at detailed balance) lands at err ~ 1/c_mc, not a blow-up.
        # WRMS taken per species and combined by MAX (not pooled over all samples), else a small
        # heterogeneous block (e.g. a 1-DOF scalar species) gets diluted by 1/sqrt(N_total) and an
        # under-resolved step hides behind well-fit samples elsewhere. Returns None for 1st-order schemes.
        if any(e is None for e in errs):
            return None
        worst = 0.0
        for j in range(len(errs)):
            if not self._limits_step(self.particles[j]):
                continue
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
            if not self._limits_step(p):
                continue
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
    def _record_flux(self, rho_s, ys, stages, g_targets, g_minuses):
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
        qs = [
            self._sampling_density(self.particles[jj], ys[jj].reshape(-1))
            for jj in range(len(self.particles))
        ]
        Es = [p.get_energy(ys[jj].reshape(-1)).reshape(-1) for jj, p in enumerate(self.particles)]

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
            inj_tuple[c] = self._ratio_flux(h, (t - gm) / q, gm / q)  # applied increment
        # jackknife ratio-bias, as a RELATIVE bias (bias/|a_full|) so jack_n/jack_E are dimensionless
        a_n, jack, _ = self._jackknife_ratio(t / q, gm / q)
        tel.rec("jack_n", jack / max(abs(a_n), self.eps))
        a_E, jackE, _ = self._jackknife_ratio(E * t / q, t / q)
        tel.rec("jack_E", jackE / max(abs(a_E), self.eps))

        # shadow: the rate recomputed on ONE independent outer draw at the same state (always on).
        y2 = self._draw_outer(p, 1).reshape(-1).detach()
        q2 = self._sampling_density(p, y2)
        g2 = p.fit_quantity(rho_s, y2).reshape(-1).detach()
        # off-solution draw: guard any per-iterate bath cache the evaluation would overwrite
        with self.bath.diagnostic_eval():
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
        if len(self.particles) > 1:
            s_over_q = torch.cat(
                [stages[jj].step_term.reshape(-1) / qs[jj] for jj in range(len(self.particles))]
            )
            g_over_q = torch.cat(
                [g_minuses[jj].reshape(-1) / qs[jj] for jj in range(len(self.particles))]
            )
            E_all = torch.cat([Es[jj] for jj in range(len(self.particles))])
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
        # per-iteration trajectories. Optimizer diagnostics are folded worst-species; the *_s{j}
        # variants keep the per-species split for the per-species panels (n_species>1).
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
        "state-conv": 9,
        "fixed-iters": 10,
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
        reason, converged, iters, fres, err, cfl, dn, dE, solution_carry, pin_skipped,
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
        # the frozen-solution eval closes over row 0's constants, so they must not depend on rho
        consts_all = [p.natgrad_constants(rho_coll) for p in self.particles]
        if self.rho_sampler is not None:
            assert all(bool((c == c.reshape(-1)[0]).all()) for cs in consts_all for c in cs), (
                "natgrad_constants vary across control points; _g_minus cannot collapse them"
            )
        consts_minus = [tuple(c.reshape(-1)[0].detach() for c in cs) for cs in consts_all]
        # Picard iterations at logx_new
        for p in (*self.particles, *self._extra_particles):
            p.set_logx(logx_new)
        flag, reason, used, val, sval, mse = None, None, 0, math.inf, math.inf, math.inf
        sval_hist, sval0 = [], None  # windowed plateau tracker (see the exit block)
        theta_moved = False  # last iteration wrote theta -> the post-loop reads need a re-prepare
        n_prev, n_conv, dn_iter = None, 0, None  # n-movement tracker (drives the n_tol exit)
        e_prev, state_conv = None, 0  # (n, E)-movement tracker (drives the state_tol exit)
        # per-species sums over Picard iterations of this step's gn (true solve motion) / pin
        # (pin transmission) IS-moment deltas
        gn_n_sum = [0.0] * len(self.particles)
        gn_E_sum = [0.0] * len(self.particles)
        pin_n_sum = [0.0] * len(self.particles)
        pin_E_sum = [0.0] * len(self.particles)
        # pre-loop defaults for the post-loop FSAL/err reads (rebound each iteration below)
        ys, g_minuses, stds, errs, live_steps = [], [], [], [], []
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
            # number_floor is 0 for every ordinary species (|n| normalization, unchanged); a SIGNED
            # species whose n crosses zero returns its envelope abundance, else |dn|/|n| diverges
            # and the max-over-species n-conv exit becomes unreachable for the WHOLE bath.
            n_floor = [self._moment_floor(p, "number") for p in self.particles]
            dn_iter = (
                max(
                    abs(a - b) / max(abs(a), fl, self.eps)
                    for a, b, fl in zip(n_now, n_prev, n_floor, strict=True)
                )
                if n_prev is not None
                else None
            )
            if self.n_tol is not None and dn_iter is not None:
                n_conv = n_conv + 1 if dn_iter < self.n_tol else 0
            n_prev = n_now
            if self.state_tol is not None:
                e_now = [float(p.get_energy_density().mean()) for p in self.particles]
                e_floor = [self._moment_floor(p, "energy") for p in self.particles]
                de_iter = (
                    max(
                        abs(a - b) / max(abs(a), fl, self.eps)
                        for a, b, fl in zip(e_now, e_prev, e_floor, strict=True)
                    )
                    if e_prev is not None
                    else None
                )
                if dn_iter is not None and de_iter is not None:
                    state_conv = (
                        state_conv + 1
                        if max(dn_iter, de_iter) < self.state_tol
                        else 0
                    )
                e_prev = e_now
            # One outer batch (B=Ns) per species, from the resolved measure.
            ys, g_targets, stds, errs, g_minuses, live_steps = [], [], [], [], [], []
            for j, p in enumerate(self.particles):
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
                # before the next species is assembled (a coupled sink is marched last)
                self._push_committed_flux(self.ips[j], y_c, live, g_target, g_live, kappa)
                ys.append(y_c)
                g_targets.append(g_target)
                stds.append(std)
                errs.append(err)
                g_minuses.append(g_minus)
                live_steps.append(live)

            weights_list, qs_list, gs_list, pre_gn = [], [], [], []
            for j, p in enumerate(self.particles):
                q_draw = self._sampling_density(p, ys[j])
                w_j, g_pre_j, q_j = self._weights_and_pre_gn(p, rho_s, ys[j], q=q_draw)
                weights_list.append(w_j)
                qs_list.append(q_j)
                gs_list.append(g_pre_j.reshape(-1))
                if getattr(p, "supports_pins", False):
                    E_j = p.get_energy(ys[j]).reshape(-1)
                    # NUMBER units, matching _moment_solve's post-GN baseline
                    g_pre_n = self._to_number_units(p, ys[j], g_pre_j)
                    pre_gn.append(
                        (float((g_pre_n / q_j).sum()), float((E_j * g_pre_n / q_j).sum()))
                    )
                else:
                    pre_gn.append(None)

            # snr diagnostic: per-species median per-sample |C/H|/std (recorded per species at exit,
            # step log + stepping.pdf); does not gate a freeze.
            snr_by = self._snr_by_species(live_steps)

            madnis_diag = (
                self.bath.madnis_training_step()
            )  # score-fit at the SAME state samples were drawn under

            val = self._reduced_chi2(rho_s, ys, g_targets, stds)
            sval = self._solve_loss(rho_s, ys, g_targets, weights_list)
            mse = self._solve_loss_norm(rho_s, ys, g_targets, g_minuses, stds)
            if sval0 is None:
                sval0 = sval
            sval_hist.append(sval)
            plateaued = self._windowed_plateau(sval_hist, self.patience, self.eta_plateau)

            # Classify the exit on the smooth solve loss `sval` (descends cleanly, flattens at the
            # fixed point); redchi2 (`val`) stays noisy at the expressivity floor in freeze-out. Reject
            # only on divergence (non-contractive Picard -> sval grows past div_factor*sval0) or the cap.
            can_accept = used >= self.min_iters  # accept criteria gated; divergence reject is not
            if self.fixed_iters is not None:
                # deterministic budget: the ONLY exit is the iteration count -- no decision ever
                # conditions on a noise realization (selection-bias-free control mode)
                flag, reason = (
                    ("healthy", "fixed-iters") if used >= self.fixed_iters else (None, None)
                )
            elif self.n_tol is not None and can_accept and n_conv >= self.patience:
                # abundance stopped moving between iterates -> converged, robust to shape-residual noise
                flag, reason = "healthy", "n-conv"
            elif self.state_tol is not None and can_accept and state_conv >= self.patience:
                # (n, E) fixed point reached in STATE units (sigma-independent acceptance)
                flag, reason = "healthy", "state-conv"
            elif val <= self.chi2_acc and can_accept:  # residual reached the MC noise floor
                flag, reason = ("noop" if it == 0 else "healthy"), "mc-floor"
            elif it >= 1 and mse > self.div_fres and sval > self.div_factor * sval0:
                # non-contractive; the fres floor excludes a warm start already at the fixed point
                # (sval0 at the MC/machine floor makes relative growth spurious there)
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
            batch, channels, mom_targets = self._moment_batch(
                rho_s, ys, g_targets, weights_list, qs_list, gs_list
            )
            apply_now = flag is None
            # A noop applied no shape step at all, so without this its one-signed moment drift would
            # be dropped while logx still advances; rejected exits (stall/cap) must not move theta.
            did_pin = (
                apply_now
                or (self.moment_on_noop and flag == "noop")
                or (self.moment_on_exit and flag == "healthy")
            )
            info = (
                (self.optimizer.step(lambda b=batch: b, apply=apply_now) or {})
                if is_master()
                else {}
            )
            # moment solve after the shape GN, master-only; the broadcast below propagates both.
            # Runs with both pins off too, to keep the gn checkpoint telemetry fresh.
            if did_pin and is_master():
                self._moment_solve(rho_s, ys, qs_list, channels, mom_targets, pre_gn=pre_gn)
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
            n_new = [float(p.get_number_density().mean()) for p in self.particles]
            e_new = [float(p.get_energy_density().mean()) for p in self.particles]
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
            err = self._error_norm(errs, g_minuses, stds)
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
            self._warn_low_ess(ess_list, tail_k_list)
            # B/E flux telemetry (rate/jack/joint_rate/shadow); returns the species-0 inj tuple.
            inj_tuple = self._record_flux(rho_s, ys, live_steps, g_targets, g_minuses)
            # E-axis pin load (residual overlap with the moment direction, species-0) + the moment
            # move's Fisher-Rao length, which separates a physics-scale correction from a runaway.
            pin_load_n, pin_load_E = self._pin_load(rho_s, ys, g_targets)
            tel.rec("pin_load_n", pin_load_n)
            tel.rec("pin_load_E", pin_load_E)
            tel.rec("mom_len", self._mom_len[0])
            # F-axis per-species stiffness diagnostic.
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

        pin_skipped = bool(self._mom_skipped[0]) if self.particles else False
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
            "solution_carry": solution_carry,
            "pin_skipped": pin_skipped,  # species-0 pin-skip flag (no leverage) for the event log
            "telemetry_inj": inj_tuple,  # species-0 (inj_n, se, inj_E, se) for selection-bias; not a curve
        }
