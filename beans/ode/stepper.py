"""Implicit x-step solved by a Picard loop of natural-gradient iterations.

The collision is re-evaluated at the live iterate on every pass; the scheme assembles the target
from the live and the frozen old-node terms, and N species couple through a shared Hubble rate and
each other's f. `_exit_decision` grades every iterate (noop / healthy / stall / cap) and the
post-loop `err` and `cfl` gates can still turn an accepted iterate into a rejected step.

`_residual_metrics` reduces the per-sample residual r = fit - g_target three ways in one pass, each
maxed over species:

  redchi2  r in MC-noise units, median-based, ~1 at the noise floor. Gates `mc-floor`.
  sval     Fisher-weighted mean square, the optimizer's own objective; unnormalized, so only its
           relative motion means anything. Gates `plateau` and the `diverged` reject.
  fres     r in local-error-tolerance units, the same band the embedded error `err` divides by, so
           sqrt(fres) and `err` are the same WRMS quantity: the solve's contribution to the step
           error against the scheme's. Gates `tol-conv` (relative to `err`, the kappa*tol rule of
           SUNDIALS / DASSL) and `res-conv` (absolute)."""

import math
import time
from dataclasses import dataclass, field

import torch
import torch.func

from beans.distributed import (
    broadcast_,
    broadcast_list,
    broadcast_module_,
    is_master,
)

from ..conditioning import ConditionPrior
from ..estimators import ess, max_share, pareto_k, ratio_flux
from ..natgrad.pins import Pins
from ..stratified import sample_stratified
from ..telemetry import REASONS, Telemetry
from .schemes import FrozenSolution, SchemeInputs


def _at(items, k):
    return items[k] if items is not None and len(items) > k else None


def _fold(values, reduce):
    values = [v for v in (values or []) if v is not None]
    return reduce(values) if values else None


def _mean(values):
    return float(sum(values) / len(values))


@dataclass
class PicardConfig:
    """The inner loop's budget, its exit criteria and the semi-implicit switch. Each knob is
    documented at config `picard` (config/march.yaml); only the hazards live here."""

    max_iters: int = 30
    min_iters: int = 0
    fixed_iters: int | None = None
    # chi2_acc/eta_plateau condition on a noise realization, so neither can be stated in the outer
    # tolerance's units the way inner_tol/res_acc are
    chi2_acc: float | None = 1.2
    eta_plateau: float | None = 0.05
    plateau_patience: int = 3
    # on a CONDITIONAL march sqrt(fres) and err are maxima argmaxed independently over the control
    # points, so the ratio is understated and this accepts more readily than the per-point reading
    inner_tol: float | None = None
    res_acc: float | None = None
    conv_patience: int = 1
    # NOT deletable: _windowed_plateau is one-sided, so a growing solve loss reads as a plateau
    div_factor: float = 5.0
    div_fres: float = 1.0
    cap_commits: bool = False
    use_patankar: bool = True

    def __post_init__(self):
        if self.max_iters < 1:
            raise ValueError(f"picard.max_iters={self.max_iters} never assembles an iterate")
        if self.min_iters >= self.max_iters and not self.cap_commits:
            raise ValueError(
                f"picard.min_iters={self.min_iters} collides with max_iters={self.max_iters}: "
                f"every step would exit cap/max-iters and the march cannot advance "
                f"(set picard.cap_commits to make that exit commit)"
            )
        if self.fixed_iters is not None and self.fixed_iters > self.max_iters:
            raise ValueError(
                f"picard.fixed_iters={self.fixed_iters} exceeds max_iters={self.max_iters}"
            )
        if self.conv_patience != 1 and self.inner_tol is None and self.res_acc is None:
            # conv_patience gates the tol-conv exit, which needs inner_tol or res_acc armed
            raise ValueError(
                f"picard.conv_patience={self.conv_patience} is inert: it gates the tol-conv exit, "
                f"and neither picard.inner_tol nor picard.res_acc is set (both null -> that exit "
                f"never fires). Arm one of them, or leave conv_patience at 1"
            )

    @property
    def has_accept(self):
        """Whether ANY exit in _exit_decision can accept. Every one of them is opt-in, so disarming
        the last leaves a config that can run a single step (it caps, and is not usable) but can
        never MARCH: every slot is held and the march stops at logx_min having committed nothing --
        with exit code 0, a warning, and a full npz holding the untouched initial value. hscan1's
        plat_off arm burned 2 x 74 min discovering that, so build_stepper refuses it."""
        return (
            self.fixed_iters is not None
            or self.inner_tol is not None
            or self.res_acc is not None
            or self.chi2_acc is not None
            or self.eta_plateau is not None
            or self.cap_commits
        )


@dataclass
class ErrorNorm:
    """The band every tolerance-normalized residual divides by (config `evolution.error_norm`)."""

    atol: float = 1e-6
    rtol: float = 1e-3
    c_mc: float = 2.0  # noise-interlock factor folding c_mc*sigma_MC into the scale
    # a std ~ 0 species has no MC term to interlock against and would stall at ~atol on the band above
    noisefree_atol: float = 1e-12
    noisefree_rtol: float = 1e-10


@dataclass
class _Iterate:
    """What one Picard iterate assembled, shared by the exit tests and the step telemetry. Every
    field but `condition` is an index-aligned list over self.particles."""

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


@dataclass
class _Progress:
    """The Picard loop's per-iterate history, read by _exit_decision."""

    sval_hist: list = field(default_factory=list)
    sval0: float | None = None
    tol_conv: int = 0  # consecutive iterates inside the inner_tol / res_acc residual bar


class ODEStepper:
    _MEM_POLL_EVERY = 10  # committed steps between GPU-memory samples (mem_get_info syncs)
    _CHI2_1_MEDIAN = 0.454936  # normalizes the robust reduced chi^2 to ~1 at the MC noise floor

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
        accumulate_nsamples=1,
        picard=None,
        error_norm=None,
        pins=None,
        weight_rel_floor=1e-4,
        condition_prior=None,
        tol=None,
        cfl_guard=None,
        telemetry=None,
        stratified=False,
        ip=None,
    ):
        if isinstance(particles, (list, tuple, torch.nn.ModuleList)):
            self.particles = list(particles)
        else:
            self.particles = [particles]
        # ip maps each stepper particle to its bath particle index; None -> the stepper list IS the bath list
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
        self.picard = picard if isinstance(picard, PicardConfig) else PicardConfig(**(picard or {}))
        self.error_norm = (
            error_norm if isinstance(error_norm, ErrorNorm) else ErrorNorm(**(error_norm or {}))
        )
        self.condition0 = condition0  # (1, condition_dim) reference control point
        self.condition_prior = condition_prior or ConditionPrior()
        self.batchsize = batchsize  # Ns outer samples
        self.nsamples = nsamples  # inner MC samples for the collision integral
        self.accumulate_nsamples = accumulate_nsamples  # inner-MC chunks averaged (noise / sqrt)
        self.weight_rel_floor = weight_rel_floor  # relative floor on the redchi2 std denominator
        self.tol = tol  # embedded-error accept threshold (CN); None -> the exit flag alone decides
        self.cfl_guard = cfl_guard  # max Fisher-Rao step length (None -> off); see _cfl_step
        self.tel = telemetry or Telemetry(len(self.particles), batchsize=batchsize)
        # exact stratified inverse-CDF outer draw instead of iid: same density, lower variance
        self._stratified = stratified
        self._mem_poll = 0
        self.eps = self.particles[0].eps

        # beans/natgrad/pins.py owns the mechanism; the stepper only decides WHEN it runs
        self.pins = Pins(
            self.particles,
            optimizer,
            self._fisher_weight,
            device=condition0.device,
            eps=self.eps,
            **(pins or {}),
        )
        # un-marched partners: prepared each step for the collision + Hubble, but carry no params
        marched = {id(p) for p in self.particles}
        self._extra_particles = [p for p in (bath.particles or ()) if id(p) not in marched]
        # species another one is coupled to through their energy flux; the bath names them
        coupled = set(bath.coupling_source_ips())
        self._coupled = [j for j, ip in enumerate(self.ips) if ip in coupled]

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
        # per control point, NOT self.nsamples. A pure function of the live state, so _gn_inputs can
        # recompute the matching density instead of threading log_q from the draw.
        if self._stratified:
            return sample_stratified(particle, n_per_row)
        return particle.sample_outer(n_per_row)[0]

    @torch.no_grad()
    def _fisher_weight(self, q, g):
        # with w = 1/(q*g) the scale-direction stationarity sum_i w_i g_i r_i = 0 reads
        # sum_i r_i/q_i = 0, the unbiased IS-moment match
        return 1.0 / (q * g).clamp(min=self.eps)

    @torch.no_grad()
    def _gn_inputs(self, particle, condition, y):
        # one forward pass, so the pre-GN IS-moment checkpoint costs no extra fit_quantity call
        q = particle.outer_log_prob(y).reshape(-1).exp().detach()
        g = particle.fit_quantity(condition, y).reshape(-1).detach()
        return self._fisher_weight(q, g), g, q

    def _conv_scale(self, g_ref, err_std, noisefree=False):
        # err_std is the DAMPED noise: the plain std overstates it by 1+c*h*kappa and the chi2 gate
        # would then accept at iteration 0 wherever the damping is strong
        en = self.error_norm
        if noisefree:
            return (en.noisefree_atol + en.noisefree_rtol * g_ref.abs()).clamp(min=self.eps)
        return en.atol + en.rtol * g_ref.abs() + en.c_mc * err_std

    @torch.no_grad()
    def _residual_metrics(self, g_targets, g_minuses, err_stds, weights, gs, errs=None):
        """(redchi2, sval, fres, err) from ONE pass over r = g - g_target, plus the embedded local
        error when `errs` is supplied.

        `err` is None when no embedded estimate exists (a 1st-order scheme, or a multistep self-start
        rung). Species that do not gate the step are dropped from it, so it can be 0.0 with none
        left. Combined across species by MAX, never pooled: pooling dilutes a small heterogeneous
        block by 1/sqrt(N_total) and hides an under-resolved step.

        Records the per-species vectors to telemetry before collapsing them.

        Two device fetches rather than the four the separate reductions would cost."""
        n = len(self.particles)
        if not n:
            return 0.0, 0.0, 0.0, None
        noisefree = [
            v <= self.eps
            for v in torch.stack([s.reshape(-1).abs().max() for s in err_stds]).tolist()
        ]
        rows = max(gs[0].numel(), 1)
        chi, sv, fr, scales = [], [], [], []
        for j in range(n):
            r = gs[j].reshape(-1) - g_targets[j].reshape(-1)
            std = err_stds[j].reshape(-1)
            scales.append(self._conv_scale(g_minuses[j].reshape(-1), std))
            sv.append((r * r * weights[j].reshape(-1)).sum())
            fr.append(((r / scales[j]) ** 2).sum())
            if noisefree[j]:
                sc = self._conv_scale(g_targets[j].reshape(-1), std, noisefree=True)
                chi.append(((r / sc) ** 2).mean())
            else:  # err_std floored relative to its own max
                floor = self.weight_rel_floor * std.max().clamp(min=self.eps)
                z = r / std.clamp(min=floor)
                chi.append((z * z).median())
        err_terms = None
        if errs is not None and all(e is not None for e in errs):
            err_terms = [((errs[j].reshape(-1) / scales[j]) ** 2).mean() for j in range(n)]
        # one fetch for everything; host arithmetic from here, since a device divide differs in the
        # last ulp and this drives the exit
        got = torch.stack(chi + sv + fr + (err_terms or [])).tolist()
        chi_by = [v if noisefree[j] else v / self._CHI2_1_MEDIAN for j, v in enumerate(got[:n])]
        fres_by = [v / rows for v in got[2 * n : 3 * n]]
        sval_by = [v / rows for v in got[n : 2 * n]]
        err_by = None if err_terms is None else [math.sqrt(v) for v in got[3 * n :]]
        self._record_species_residuals(chi_by, sval_by, fres_by, err_by)
        err = None if err_by is None else self._worst(err_by)
        return self._worst(chi_by), max(sval_by), self._worst(fres_by), err

    def _record_species_residuals(self, chi_by, sval_by, fres_by, err_by):
        """The per-species residual vectors, plus which species `sval`'s max belongs to.

        `sval` is unnormalised and in each species' own units, so its argmax is not a ranking:
        `plateau`/`diverged` compare different species whenever it switches inside the patience
        window. Recording the owner is what lets that be checked."""
        tel = self.tel
        tel.rec_species("res_redchi2", chi_by)
        tel.rec_species("res_sval", sval_by)
        tel.rec_species("res_fres", fres_by)
        tel.rec_species("res_err", err_by)
        tel.rec("sval_owner", max(range(len(sval_by)), key=sval_by.__getitem__))

    @staticmethod
    def _worst(values):
        """Max, NaN-propagating -- Python's max keeps whichever of a NaN pair comes first, so a
        blown-up species would survive or vanish by list order."""
        return math.nan if any(v != v for v in values) else max(values)

    @staticmethod
    def _windowed_plateau(sval_hist, patience, eta_plateau):
        # windowed, not best-so-far: a steady sub-eta descent keeps iterating and noise cannot reset it
        if len(sval_hist) <= patience:
            return False
        ref = sval_hist[-1 - patience]
        return (ref - sval_hist[-1]) <= eta_plateau * ref

    def _exit_decision(self, it, redchi2, fres, sval, err, progress):
        """(flag, reason) for this iterate, or (None, None) to keep solving. Every accept is gated on
        APPLIED GN steps (`it`, not it+1), so min_iters=1 kills an it == 0 accept; the divergence
        reject is not gated."""
        c = self.picard
        progress.sval_hist.append(sval)
        if progress.sval0 is None:
            progress.sval0 = sval
        rel = c.inner_tol is not None and err is not None and math.sqrt(fres) <= c.inner_tol * err
        absolute = c.res_acc is not None and math.sqrt(fres) <= c.res_acc
        progress.tol_conv = progress.tol_conv + 1 if (rel or absolute) else 0
        can_accept = it >= c.min_iters
        if c.fixed_iters is not None:
            # the ONLY exit is the count, so no decision conditions on a noise realization
            return ("healthy", "fixed-iters") if it + 1 >= c.fixed_iters else (None, None)
        if it >= max(1, c.min_iters) and progress.tol_conv >= c.conv_patience:
            # solving further buys accuracy this step size cannot use. The it >= 1 floor stops a march
            # freezing at iterate 0; NOT a noop exit, since a converged solve says nothing about truncation.
            return "healthy", "tol-conv" if rel else "res-conv"
        if c.chi2_acc is not None and redchi2 <= c.chi2_acc and can_accept:  # at the MC noise floor
            return ("noop" if it == 0 else "healthy"), "mc-floor"
        if it >= 1 and fres > c.div_fres and sval > c.div_factor * progress.sval0:
            # MUST precede the plateau branch, which would read a growing sval as "stopped improving"
            return "stall", "diverged"
        plateaued = c.eta_plateau is not None and self._windowed_plateau(
            progress.sval_hist, c.plateau_patience, c.eta_plateau
        )
        if plateaued and can_accept:
            return "healthy", "plateau"  # the expressivity floor
        if c.cap_commits and it >= c.max_iters:
            # LAST, so a criterion that fired on this same iterate names itself in the histogram;
            # the non-committing cap is run_step's loop-exhaustion exit
            return "cap", "max-iters"
        return None, None

    def _pin_batch(self, condition, ys, g_targets, weights, qs, gs):
        """Per-species GN batch items. The 5th element is the species' PinChannel, which the
        optimizer binds to make its step free of the pinned moments; the 6th is a fresh-Fisher
        closure w_fn(g) = 1/(q*g), re-evaluated at each line-search candidate instead of the
        `weights` frozen at the pre-step state (q is theta-independent within the iteration)."""

        def w_fn(q):
            return lambda g_: self._fisher_weight(q, g_)

        channels = self.pins.build(condition, ys, g_targets, weights, qs, gs)
        return [
            (
                condition,
                ys[j],
                g_targets[j].detach(),
                weights[j],
                channels[j],
                w_fn(qs[j]),
            )
            for j in range(len(self.particles))
        ]

    @torch.no_grad()
    def _mean_densities(self):
        # per-species mean (number, energy) densities in ONE fetch
        ps = self.particles
        vals = [p.get_number_density() for p in ps] + [p.get_energy_density() for p in ps]
        out = torch.stack([v.mean() for v in vals]).tolist() if ps else []
        return out[: len(ps)], out[len(ps) :]

    @torch.no_grad()
    def _cfl_step(self, condition, ys, g_minuses, weights):
        # sqrt(<dg,dg>_W / <g,g>_W) in the solver's own metric: |dn/n| for a pure scale move, but it
        # also sees shape motion. Max over species.
        worst = 0.0
        for j, p in enumerate(self.particles):
            g_new = p.fit_quantity(condition, ys[j]).reshape(-1)
            dg = g_new - g_minuses[j].reshape(-1)
            w = weights[j].reshape(-1)
            den = float((w * g_new * g_new).sum())
            if den > self.eps:
                worst = max(worst, math.sqrt(float((w * dg * dg).sum()) / den))
        return worst

    @staticmethod
    def _rec_solver_species(tel, info):
        """Per-species solver conditioning, off the same `info` the folded curves come from.

        The step's LAST SOLVED iterate wins: the exit iterate carries an empty `info`, and
        `rec_species` overwrites rather than appending, so recording it unguarded would null every
        step. The folded `rec_iter` curves keep their own per-iterate history either way."""
        for key in ("dof", "rank", "n_truncated"):
            if info.get(key) is not None:
                tel.rec_species(f"solver_{key}", info[key])

    def _record_iteration_diagnostics(self, info, redchi2, fres, sval, madnis_diag):
        # this iteration's fit/conditioning (axis D), optimizer diagnostics folded worst-species
        tel = self.tel

        def fold(key, reduce):
            return _fold(info.get(key), reduce)

        tel.rec_iter("redchi2", redchi2)
        tel.rec_iter("fres", fres)
        tel.rec_iter("sval", sval)
        tel.rec_iter("step_scale", fold("step_scale", _mean))
        # per species, then folded: sigma_max and sigma_min belong to ONE spectrum, and a ratio taken
        # across two species is not a condition number of anything
        conds = [
            (a / b)
            for a, b in zip(info.get("sigma_max") or [], info.get("sigma_min") or [], strict=False)
            if a and b and b > 0
        ]
        tel.rec_iter("cond", max(conds) if conds else None)
        # smallest KEPT singular value, not the ratio: says whether an rcond change bit
        tel.rec_iter("sigma_min", fold("sigma_min", min))
        tel.rec_iter("rank_kept", fold("rank", lambda v: int(min(v))))
        tel.rec_iter("rank_trunc", fold("n_truncated", lambda v: int(max(v))))
        # damped dof: unlike rank_kept it responds to diag_shift, which is what suppresses the tail.
        # Folded to the MINIMUM, so on a coupled march it reports the 2-parameter EM particle and the
        # 150-parameter ansatz -- the one whose conditioning is in question -- never appears. Keep
        # the fold for the curve, but record the per-species values too or the knob is unreadable.
        tel.rec_iter("dof", fold("dof", lambda v: float(min(v))))
        self._rec_solver_species(tel, info)
        tel.rec_iter("tr_norm", fold("metric_norm_sq", lambda v: math.sqrt(float(sum(v)))))
        tel.rec_iter("tr_scale", fold("cap_scale", lambda v: float(min(v))))
        tel.rec_iter("tr_capped", fold("cap_active", lambda v: float(any(v))))
        # a process with no trainer, or whose batch was skipped, contributes None
        mad = [d for d in (madnis_diag or {}).values() if d is not None]
        for key in ("loss_pre", "loss_post", "gnorm", "ess"):
            tel.rec_iter(f"madnis_{key}", _fold([d[key] for d in mad], _mean))

    # exit-flag/reason <-> int codes for the defensive cross-rank broadcast (no-op single-process)
    _FLAG_CODES = {None: 0, "noop": 1, "healthy": 2, "stall": 3, "cap": 4}
    _FLAG_BY_CODE = {v: k for k, v in _FLAG_CODES.items()}
    _REASON_CODES = {None: 0, **{r: i for i, r in enumerate(REASONS, start=1)}}
    _REASON_BY_CODE = {v: k for k, v in _REASON_CODES.items()}

    def _sync_flag(self, flag, reason=None):
        # all ranks adopt the master's decision so the loop breaks in lockstep and the telemetry agrees
        codes = broadcast_list(
            [self._FLAG_CODES[flag], self._REASON_CODES[reason]],
            self.condition0.device,
            torch.long,
        )
        return self._FLAG_BY_CODE[codes[0]], self._REASON_BY_CODE[codes[1]]

    @torch.no_grad()
    def _freeze_previous(self, logx_minus, condition):
        """Prepare every species at logx_minus and snapshot the previous solution: the per-species
        theta snapshot and its theta-independent constants (what _g_minus replays), plus the
        exact-quadrature number and energy moments that are this step's dn/dE baseline."""
        for p in (*self.particles, *self._extra_particles):
            p.set_logx(logx_minus)
            p.prepare(condition)
        n_old, e_old = self._mean_densities()
        params_minus = [
            {n: t.detach().clone() for n, t in p.named_parameters()} for p in self.particles
        ]
        # the frozen-solution eval closes over row 0's constants, so they must not depend on it
        consts_all = [p.natgrad_constants(condition) for p in self.particles]
        if self.condition_prior.dim:
            assert all(bool((c == c.reshape(-1)[0]).all()) for cs in consts_all for c in cs), (
                "natgrad_constants vary across control points; _g_minus cannot collapse them"
            )
        consts_minus = [tuple(c.reshape(-1)[0].detach() for c in cs) for cs in consts_all]
        return params_minus, consts_minus, n_old, e_old

    @torch.no_grad()
    def _row_drift(self, snapshots):
        """(worst, spread) of the coupled species' energy-moment change over this step's control
        points; (None, None) when nothing is coupled. One fetch, after the terminal prepare.

        `worst` is max|drho|/rho over the rows -- the per-row companion to the prior-averaged
        drift_E. `spread` is max|drho - <drho>| / |<drho>|: how much of the committed transfer a
        prior average discards, hence how much room a leak antisymmetric in the condition has to
        cancel inside any meter that averages first. It is Q's own relative spread, since
        Q = drho/coef and coef does not vary across rows. Both are 0 unconditionally."""
        if not snapshots:
            return None, None
        worst, spread = [], []
        for j, (rho_minus, _, _) in snapshots.items():
            drho = self.particles[j].get_energy_density().reshape(-1) - rho_minus
            mean = drho.mean()
            worst.append((drho.abs() / rho_minus.abs().clamp(min=self.eps)).max())
            spread.append((drho - mean).abs().max() / mean.abs().clamp(min=self.eps))
        return max(torch.stack(worst).tolist()), max(torch.stack(spread).tolist())

    @torch.no_grad()
    def _replay_moment(self, particle, condition, params, consts):
        """Per-row energy moment of a frozen theta snapshot, by the species' own exact quadrature,
        read under THIS node's measure.

        The scheme combines its snapshots linearly in g at the new node, so the coupled moment has to
        be the same linear functional on every one of them; a snapshot whose frozen constants have
        since moved is a different function of y and cannot be replayed this way. Massless species --
        the only ones a flux couples through here -- are constant in logx, so the assert is silent."""
        live = {n: t.detach().clone() for n, t in particle.named_parameters()}
        for name, t in particle.named_parameters():
            t.copy_(params[name])
        particle.prepare(condition)
        now = particle.natgrad_constants(condition)
        assert all(bool((c == c0).all()) for c, c0 in zip(now, consts, strict=True)), (
            "a coupled species' natgrad_constants moved with logx, so its committed flux cannot be "
            "read off the fit change; only a logx-independent species may carry the coupling"
        )
        rho = particle.get_energy_density().reshape(-1).clone()
        for name, t in particle.named_parameters():
            t.copy_(live[name])
        particle.prepare(condition)
        return rho

    @torch.no_grad()
    def _snapshot_moments(self, condition, frozen, history):
        """{species index: [rho(g_minus), rho(g_prev), rho(g_prev2)]} for the species another one is
        coupled to, at this node's measure; a missing history rung is None.

        Hoisted for the whole attempt -- the snapshots do not depend on dlogx, only the scheme
        weights that combine them do -- and exact at every control point, which is what lets the
        condition stay continuous."""
        params_minus, consts_minus = frozen
        old, _, old2, _ = history
        n_prev = self.scheme.n_prev_solutions
        out = {}
        for j in self._coupled:
            p = self.particles[j]
            snaps = [(params_minus[j], consts_minus[j])]
            snaps.append(
                (old[j].params, old[j].consts) if (n_prev >= 1 and old is not None) else None
            )
            snaps.append(
                (old2[j].params, old2[j].consts) if (n_prev >= 2 and old2 is not None) else None
            )
            out[j] = [None if s is None else self._replay_moment(p, condition, *s) for s in snaps]
        return out

    @torch.no_grad()
    def _push_coupling_source(self, dlogx, history, snapshots, it):
        """Hand the bath each coupled species' committed energy flux at the live iterate,
        Q = [rho(fit) - rho(history)]/coef, per control point.

        The identity is the scheme's own (g_target = history + coef*s), so this IS the flux the step
        commits -- with no MC ratio, hence exact wherever the condition happens to fall. The Picard
        loop checks its exit BEFORE applying the GN step, so the iterate that commits is the one
        whose Q built the coupled target; mid-solve both directions of the coupling lag one iterate,
        which is what Picard is for."""
        if not self._coupled:
            return
        old, dlogx_prev, old2, dlogx_prev2 = history
        n_prev = self.scheme.n_prev_solutions
        # only the rungs' presence and the step sizes select the weights; the snapshot lists stand in
        # for the g's, which live at the outer y and are not needed here
        w_minus, w_prev, w_prev2, coef = self.scheme.history_weights(
            SchemeInputs(
                None,
                None,
                dlogx,
                g_prev=old if (n_prev >= 1 and old is not None) else None,
                dlogx_prev=dlogx_prev,
                g_prev2=old2 if (n_prev >= 2 and old2 is not None) else None,
                dlogx_prev2=dlogx_prev2,
            )
        )
        sources = {}
        for j, (rho_minus, rho_prev, rho_prev2) in snapshots.items():
            rho_hist = w_minus * rho_minus
            if rho_prev is not None:
                rho_hist = rho_hist + w_prev * rho_prev
            if rho_prev2 is not None:
                rho_hist = rho_hist + w_prev2 * rho_prev2
            if it == 0:
                # theta is still the warm start, where rho(fit) == rho(g_minus) and the general form
                # returns MINUS the old slope. Seed the scheme's own predictor, +stilde_old (zero on
                # a self-start rung, where the history IS g_minus).
                q = (rho_hist - rho_minus) / coef
            else:
                q = (self.particles[j].get_energy_density().reshape(-1) - rho_hist) / coef
            sources[self.ips[j]] = q
        self.bath.set_coupling_source(sources)

    def _assemble(self, condition, dlogx, frozen, history, snapshots, it):
        """One Picard iterate: draw the outer batch, evaluate the collision at the live state, build
        each species' scheme target and its GN fit weights. Returns (_Iterate, collision seconds)."""
        params_minus, consts_minus = frozen
        old, dlogx_prev, old2, dlogx_prev2 = history
        # every collision reads every species' f, so prepare ALL before assembling any step term
        for p in (*self.particles, *self._extra_particles):
            p.prepare(condition)
        self.bath.on_iterate()  # state-functional bath terms, at the live iterate
        ys, g_targets, errs, err_stds, g_minuses, live_steps = [], [], [], [], [], []
        n_prev, wall = self.scheme.n_prev_solutions, 0.0
        self._push_coupling_source(dlogx, history, snapshots, it)
        for j, p in enumerate(self.particles):
            y = self._draw_outer(p, 1).reshape(-1).detach()  # (Ns,) outer momenta
            broadcast_(y)  # multi-GPU: all ranks integrate the SAME outer points
            t_coll = time.monotonic()
            live = self.bath.get_collision_step_term(
                y, self.nsamples, ip=self.ips[j], accumulate=self.accumulate_nsamples
            )
            wall += time.monotonic() - t_coll
            g_minus = self._g_minus(p, condition, y, params_minus[j], consts_minus[j])
            # history at the resampled y, replayed from the frozen snapshots: no interpolation
            g_prev = (
                self._g_minus(p, condition, y, old[j].params, old[j].consts)
                if (n_prev >= 1 and old is not None)
                else None
            )
            g_prev2 = (
                self._g_minus(p, condition, y, old2[j].params, old2[j].consts)
                if (n_prev >= 2 and old2 is not None)
                else None
            )
            # kappa + the fit value the live collision saw let the scheme rearrange to the contractive point
            kappa = live.kappa if self.picard.use_patankar else None
            g_live = (
                p.fit_quantity(condition, y).reshape(-1).detach()
                if self.picard.use_patankar
                else None
            )
            target = self.scheme.build(
                SchemeInputs(
                    g_minus,
                    live,
                    dlogx,
                    g_prev=g_prev,
                    dlogx_prev=dlogx_prev,
                    g_prev2=g_prev2,
                    dlogx_prev2=dlogx_prev2,
                    kappa=kappa,
                    g_live=g_live,
                )
            )
            ys.append(y)
            g_targets.append(target.g_target)
            errs.append(target.err)
            err_stds.append(target.err_std)
            g_minuses.append(g_minus)
            live_steps.append(live)

        weights, qs, gs = [], [], []
        for j, p in enumerate(self.particles):
            w_j, g_j, q_j = self._gn_inputs(p, condition, ys[j])
            weights.append(w_j)
            qs.append(q_j)
            gs.append(g_j.reshape(-1))
        itr = _Iterate(
            condition, ys, g_targets, g_minuses, errs, err_stds, live_steps, weights, qs, gs
        )
        return itr, wall

    @torch.no_grad()
    def _record_step_telemetry(self, itr, dn, dE, n_old, e_old, dlogx):
        """Per-species step telemetry (axes B/D/E/F) into the open slot. Costs no collision
        evaluations."""
        tel = self.tel
        self.pins.record(tel, n_old, e_old)  # E-axis: solve/pin motion, lengths, joint totals
        tel.rec_species("drift_n", dn)
        tel.rec_species("drift_E", dE)
        # B-axis reliability on the flux weights s/q. Clamped like every other q consumer, since
        # outer_log_prob exp()s a log-density that underflows to 0 in the far tail.
        qs = [q.reshape(-1).clamp(min=self.eps) for q in itr.qs]
        u_list = [s.step_term.reshape(-1) / q for s, q in zip(itr.live, qs, strict=True)]
        tel.rec_species("ess", [ess(u) for u in u_list])
        tel.rec_species("tail_k", [pareto_k(u) for u in u_list])
        tel.rec_species("max_share", [max_share(u) for u in u_list])
        # how many draws set the fit: the per-sample terms of the solve loss
        tel.rec_species(
            "fit_ess",
            [
                ess(w * (g - t.reshape(-1)) ** 2)
                for w, g, t in zip(itr.weights, itr.gs, itr.g_targets, strict=True)
            ],
        )
        # a noise-free species (an analytic source, e.g. neff's EM sink) has no z-score and no
        # relative sigma; both would read as the clamp rather than as a measurement
        noisy = [bool(s.std.abs().max() > self.eps) for s in itr.live]
        # median z-score of C/H vs 0: ~0.67 under detailed balance, >> 1 under real drift
        snr = torch.stack(
            [(s.step_term.abs() / s.std.clamp(min=self.eps)).median() for s in itr.live]
        ).tolist()
        tel.rec_species("snr", [v if ok else None for v, ok in zip(snr, noisy, strict=True)])
        # the in-march analogue of the paper sigma_bar: comparable at equal collision.nsamples
        tel.rec_species(
            "sigma_rel",
            [
                float(
                    (s.std.reshape(-1) / q).sum()
                    / (s.step_term.reshape(-1).abs() / q).sum().clamp(min=self.eps)
                )
                if ok
                else None
                for s, q, ok in zip(itr.live, qs, noisy, strict=True)
            ],
        )
        tel.rec_species(  # F-axis stiffness
            "hkappa",
            [float((dlogx * s.kappa).median()) if s.kappa is not None else None for s in itr.live],
        )

        # MC-flux telemetry (B/E), untilted to NUMBER units: at g_power != 1 g_p is not the flux
        Es, sn, gmn = [], [], []
        for j, p in enumerate(self.particles):
            y = itr.ys[j].reshape(-1)
            Es.append(p.get_energy(y).reshape(-1))
            sn.append(p.to_number_units(y, itr.live[j].step_term.reshape(-1)))
            gmn.append(p.to_number_units(y, itr.g_minuses[j].reshape(-1)))
        q, E = qs[0], Es[0]
        for c, h in (("n", torch.ones_like(E)), ("E", E)):
            F, se = ratio_flux(h, sn[0] / q, gmn[0] / q)  # live-iterate collision flux (rate)
            tel.rec(f"rate_{c}", F)
            tel.rec(f"rate_{c}_se", se)
        # num/den concatenated before the ratio: the only channel that sees cross-species transfer
        if len(self.particles) > 1:
            s_over_q = torch.cat([s / qj for s, qj in zip(sn, qs, strict=True)])
            g_over_q = torch.cat([g / qj for g, qj in zip(gmn, qs, strict=True)])
            E_all = torch.cat(Es)
            for c, h in (("n", torch.ones_like(E_all)), ("E", E_all)):
                F, se = ratio_flux(h, s_over_q, g_over_q)
                tel.rec(f"joint_rate_{c}", F)
                tel.rec(f"joint_rate_{c}_se", se)

    @torch.no_grad()
    def _record_gpu_memory(self):
        # mem_get_info sees madspace's allocations, which the torch allocator misses; it is a driver
        # call (implies a sync), so sample rather than poll. The torch peak is monotone, NOT reset.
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
        for the multistep schemes. Returns a control-flow dict; every metric curve is recorded into
        self.tel (opened here via begin_step). Converged when the Picard loop accepts (flag
        healthy/noop) and -- when an embedded estimate exists and tol is set -- the local error is
        within tolerance. `reason` names which criterion fired (one of beans.telemetry.REASONS)."""
        self.tel.begin_step()  # a retry re-opens: only the committed attempt reaches the curves
        # (g_{n-1}, h_n, g_{n-2}, h_{n-1}) for the multistep schemes
        history = (
            _at(old_solutions, 0),
            _at(dlogx_prevs, 0),
            _at(old_solutions, 1),
            _at(dlogx_prevs, 1),
        )
        # one outer batch for everything: the collision requires B=Ns and the rest reads the same rows
        condition = self._condition(self.batchsize)
        dlogx = logx_new - logx_minus

        broadcast_module_(self.particles)  # sync warm-start params before freezing
        params_minus, consts_minus, n_old, e_old = self._freeze_previous(logx_minus, condition)
        for p in (*self.particles, *self._extra_particles):
            p.set_logx(logx_new)
        # at the new node's measure, so the coupled flux is a difference of like moments
        snapshots = self._snapshot_moments(condition, (params_minus, consts_minus), history)
        progress = _Progress()
        wall_coll = wall_train = 0.0  # collision assembly vs madnis training, this attempt only
        self.pins.begin_step()  # zero this step's per-species gn/pin IS-moment sums
        # a capped iterate is an ordinary one that ran out of budget, not a failed solve
        committing = ("healthy", "noop", "cap") if self.picard.cap_commits else ("healthy", "noop")
        # cap_commits buys one extra pass, so _exit_decision's cap describes the theta that commits
        for it in range(self.picard.max_iters + (1 if self.picard.cap_commits else 0)):
            itr, dt_coll = self._assemble(
                condition, dlogx, (params_minus, consts_minus), history, snapshots, it
            )
            wall_coll += dt_coll
            # the pin's same-batch pre-GN moment checkpoint, off the forward pass just taken
            pre_gn = self.pins.baseline(itr.ys, itr.qs, itr.gs)

            t_train = time.monotonic()
            # score-fit at the SAME state the samples were drawn under
            madnis_diag = self.bath.madnis.training_step()
            wall_train += time.monotonic() - t_train

            # itr.gs is fit_quantity at this theta and this draw; nothing wrote theta since
            redchi2, sval, fres, err_now = self._residual_metrics(
                itr.g_targets, itr.g_minuses, itr.err_stds, itr.weights, itr.gs, itr.errs
            )
            flag, reason = self._exit_decision(it, redchi2, fres, sval, err_now, progress)
            flag, reason = self._sync_flag(flag, reason)  # multi-GPU: every rank agrees

            # the natural-gradient solve runs on the master rank only; workers receive the theta
            apply_now = flag is None
            # a noop advances logx, so its moment drift resolves here; stall/cap must not move theta
            did_pin = apply_now or flag == "noop" or (self.pins.on_exit and flag in committing)
            # neither applying nor pinning would pay a full GN factorization for one telemetry point
            info = {}
            if did_pin:
                batch = self._pin_batch(
                    condition, itr.ys, itr.g_targets, itr.weights, itr.qs, itr.gs
                )
                if is_master():
                    info = self.optimizer.step_batch(batch, apply=apply_now) or {}
                    # after the shape GN; runs with both pins off too, to keep the gn checkpoint fresh
                    self.pins.solve(condition, itr.ys, itr.qs, pre_gn=pre_gn)
            else:
                self.pins.clear()
            theta_moved = did_pin
            broadcast_module_(self.particles)  # propagate the master update + pin solve to workers
            self.pins.sync(accumulate=did_pin)  # to the workers, then into this step's totals
            self._record_iteration_diagnostics(info, redchi2, fres, sval, madnis_diag)
            if flag is not None:  # accepted (noop/healthy) or rejected (stall): theta left in place
                break
        else:
            # out of budget without committing; the metrics are one applied GN step stale, harmless
            # only because this rolls back
            flag, reason = "cap", "max-iters"
        used = it + 1

        # multistep carry: this step's frozen g_n is next step's g_{n-1}
        solution_carry = (
            [FrozenSolution(params_minus[j], consts_minus[j]) for j in range(len(self.particles))]
            if self.scheme.n_prev_solutions
            else None
        )
        err = None
        err_trusted = True
        accepted = flag in committing
        if theta_moved:
            # the terminal iteration wrote theta past the state it prepared at
            for p in (*self.particles, *self._extra_particles):
                p.prepare(condition)
            self.bath.on_iterate()
        # a generic "big jump" bound that still allows large steps where the solution is frozen.
        # Cheap (no collision MC), so computed on every usable exit even when the guard is off.
        cfl = self._cfl_step(condition, itr.ys, itr.g_minuses, itr.weights)
        n_new, e_new = self._mean_densities()
        # this step's per-species relative moment deltas (exact quadrature, no MC)
        dn = [(a - b) / max(abs(b), self.eps) for a, b in zip(n_new, n_old, strict=True)]
        dE = [(a - b) / max(abs(b), self.eps) for a, b in zip(e_new, e_old, strict=True)]
        # dE is a PRIOR AVERAGE over the control points; the coupled species carry per-row moments,
        # so their worst control point is readable for free and a drift that cancels in the mean is not
        drift_max, drift_spread = self._row_drift(snapshots)
        self.tel.rec("drift_E_max", drift_max)
        self.tel.rec("drift_E_spread", drift_spread)
        if accepted:
            # from the terminal iterate, so the accuracy gate and inner_tol read the same number
            err = err_now
            # A noop absorbed nothing, so err is the bare curvature ratio of a step the solve itself
            # called a no-op: never rejected on it. It rides out in the result because an err too
            # untrusted to reject a step shrinks dt just as hard through the control law.
            err_trusted = flag != "noop"
            if err_trusted and self.tol is not None and err is not None:
                accepted = err <= self.tol
                if not accepted:
                    # post-loop gates are the last writer: a reason histogram cannot see the inner exit
                    reason = "err"
            # unconditional collective: a rank-dependent cfl deciding this would deadlock the ranks
            runaway = self.cfl_guard is not None and cfl is not None and cfl > self.cfl_guard
            flag, reason = self._sync_flag(flag, "cfl" if runaway else reason)
            if runaway:
                accepted = False

        tel = self.tel
        self._record_step_telemetry(itr, dn, dE, n_old, e_old, dlogx)
        tel.rec("wall_coll", wall_coll)
        if self.bath.madnis.enabled:
            tel.rec("wall_train", wall_train)
        self._record_gpu_memory()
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
            # the terminal iterate is committable even where the accuracy gate then rejects the step
            # (floor-commit); only a stall, a cap the budget does not commit, or a cfl runaway is not
            "usable": flag in committing,
            "iters": used,
            "fres": fres,
            "err": err,
            "err_trusted": err_trusted,  # False -> the accuracy gate skipped it, so must the controller
            "cfl": cfl,
            "solution_carry": solution_carry,
            "pin_skipped": bool(self.pins.diag[0].skipped) if self.particles else False,
            # species-0 (dn, dE) for selection-bias: the moment increment this attempt actually fit,
            # by exact quadrature. The ledger differences attempts drawn INDEPENDENTLY, so an MC
            # ratio's error would not cancel there the way it does inside one draw.
            "telemetry_inj": (dn[0], dE[0]) if self.particles else None,
        }
