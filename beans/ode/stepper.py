"""Implicit x-step solved by a Picard loop of natural-gradient iterations."""

import math
from collections import namedtuple
from dataclasses import dataclass
from functools import partial

import torch
import torch.func

from ..condition import ConditionPrior
from ..natgrad.pins import fisher_weight
from ..stratified import sample_stratified
from .schemes import log_balance_shift

# one species' frozen previous solution: theta-dependent params, theta-independent consts
FrozenSolution = namedtuple("FrozenSolution", ["params", "consts"])


def _at(items, k):
    return items[k] if items is not None and len(items) > k else None


@dataclass
class PicardConfig:
    """The inner loop's budget and exit criteria; knobs documented in config/march.yaml."""

    max_iters: int = 30
    min_iters: int = 0
    fixed_iters: int | None = None
    chi2_acc: float | None = 1.2
    eta_plateau: float | None = 0.05
    plateau_patience: int = 3
    # on a conditional march sqrt(fres) and err are argmaxed independently, so this accepts early
    inner_tol: float | None = None
    # catches a growing solve loss, which the one-sided _windowed_plateau reads as a plateau
    div_factor: float = 5.0
    div_fres: float = 1.0
    cap_commits: bool = False
    pin_on_exit: bool = False

    def __post_init__(self):
        if self.max_iters < 1:
            raise ValueError(f"picard.max_iters={self.max_iters} never assembles an iterate")
        if self.min_iters >= self.max_iters and not self.cap_commits:
            raise ValueError(
                f"picard.min_iters={self.min_iters} collides with max_iters={self.max_iters}: "
                "no step can commit without picard.cap_commits"
            )
        if self.fixed_iters is not None and self.fixed_iters > self.max_iters:
            raise ValueError(
                f"picard.fixed_iters={self.fixed_iters} exceeds max_iters={self.max_iters}"
            )
        exits = (self.fixed_iters, self.inner_tol, self.chi2_acc, self.eta_plateau)
        if not self.cap_commits and all(v is None for v in exits):
            raise ValueError(
                "picard has no reachable accept criterion: arm fixed_iters, inner_tol, chi2_acc, "
                "eta_plateau or cap_commits"
            )


@dataclass
class ErrorNorm:
    """The band every tolerance-normalized residual divides by (config `evolution.error_norm`)."""

    atol: float = 1e-6
    rtol: float = 1e-3
    c_mc: float = 2.0
    # a std ~ 0 species has no MC term to interlock against and would stall at ~atol
    noisefree_atol: float = 1e-12
    noisefree_rtol: float = 1e-10


@dataclass
class _Iterate:
    """What one Picard iterate assembled; every list is indexed like self.particles."""

    condition: torch.Tensor  # the control points THIS iterate used, not necessarily the step's
    ys: list  # (Ns,) outer momenta
    g_targets: list  # the scheme's implicit target
    g_minuses: list  # frozen previous solution at the same y
    errs: list  # embedded local-error estimate (None on a 1st-order or self-start rung)
    err_stds: list  # the target's damped MC noise
    live: list  # CollisionStepTerm at this iterate
    weights: list  # Fisher-Rao GN weights 1/(q*g)
    qs: list  # density the batch was drawn from
    gs: list  # fit_quantity at this theta and this draw
    units: list  # the g unit of each species' absolute floors (_g_unit)
    row_units: list  # (Ns,) row abundance over its max on a conditional march, else 1


class ODEStepper:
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
        pins,
        weight_rel_floor=1e-4,
        condition_prior=None,
        tol=None,
        cfl_guard=None,
        observer=None,
        stratified=False,
        ip=None,
    ):
        self.particles = list(particles)
        self.eta_shifts = [0.0] * len(self.particles)  # the last prefit, ln(n/n_live)
        # ip maps each stepper particle to its bath particle index; None -> the lists coincide
        self.ips = list(range(len(self.particles))) if ip is None else list(ip)
        assert len(self.ips) == len(self.particles), "one bath index per stepper particle"

        self.bath = bath
        self._prefit = self._prefit_network()
        self.optimizer = optimizer
        self.scheme = scheme
        self.picard = picard or PicardConfig()
        self.error_norm = error_norm or ErrorNorm()
        self.condition0 = condition0  # (1, condition_dim) reference control point
        self.condition_prior = condition_prior or ConditionPrior()
        # a conditional march redraws its rows every iterate, so an it=0 accept reads one draw
        if (
            self.condition_prior.dim
            and self.picard.fixed_iters is None
            and self.picard.min_iters < 1
        ):
            raise ValueError(
                "a conditional march needs picard.fixed_iters or picard.min_iters >= 1"
            )
        self.batchsize = batchsize  # Ns outer samples
        self.nsamples = nsamples  # inner MC samples for the collision integral
        self.accumulate_nsamples = accumulate_nsamples  # inner-MC chunks averaged (noise / sqrt)
        self.weight_rel_floor = weight_rel_floor  # relative floor on the redchi2 std denominator
        self.tol = tol  # embedded-error accept threshold; None -> the exit flag alone decides
        self.cfl_guard = cfl_guard  # max Fisher-Rao step length (None -> off)
        # on_step_begin/on_iterate/on_step_end hooks; None records nothing
        self.observer = observer
        # exact stratified inverse-CDF outer draw instead of iid: same density, lower variance
        self._stratified = stratified
        self.eps = self.particles[0].eps

        # a natgrad.pins.Pins over these particles; the stepper only decides when it runs
        self.pins = pins
        # un-marched partners: prepared each step for the collision + Hubble, but carry no params
        marched = {id(p) for p in self.particles}
        extra_particles = [p for p in (bath.particles or ()) if id(p) not in marched]
        self.all_particles = [*self.particles, *extra_particles]

    def sample_condition(self, n):
        if not self.condition_prior.dim:
            return self.condition0.expand(n, -1)  # no axes: no draw, no sync
        # stratified y alone leaves the condition main effect: the columns join the Latin hypercube
        return self.condition_prior.sample(
            n,
            device=self.condition0.device,
            dtype=self.condition0.dtype,
            stratified=self._stratified,
        )

    @torch.compiler.set_stance("force_eager")
    def _g_minus(self, particle, condition, y, params_minus, consts_minus):
        # functional_call substitutes the frozen params without touching the live ones
        def f(r, yy):
            return torch.func.functional_call(particle, params_minus, (r, yy, *consts_minus))

        return torch.func.vmap(f)(condition, y).detach()

    @torch.no_grad()
    def draw_outer(self, particle, n_per_row):
        # a pure function of the live state, so _gn_inputs can recompute the matching density
        if self._stratified:
            return sample_stratified(particle, n_per_row)
        return particle.sample_outer(n_per_row)[0]

    @torch.no_grad()
    def _gn_inputs(self, particle, condition, y, unit, row_unit):
        # one forward pass, so the pre-GN IS-moment checkpoint costs no extra fit_quantity call;
        # q carries n_row/n_max, as 1/(q g) alone weights conditional rows by n
        q = particle.outer_log_prob(y).reshape(-1).exp().detach() * row_unit
        g = particle.fit_quantity(condition, y).reshape(-1).detach()
        return fisher_weight(q, g, self._fisher_floor(unit, row_unit)), g, q

    def _fisher_floor(self, unit, row_unit):
        # on q*g, which carries row_unit twice
        return self.eps * unit * row_unit * row_unit

    def _row_unit(self, particle):
        """(Ns,) eta per row over its max on a conditional march, else 1."""
        if not self.condition_prior.dim:
            return 1.0
        eta = particle.get_eta_density().reshape(-1).detach().abs()
        return eta / eta.max()

    @staticmethod
    def _g_unit(g_minus, row_unit):
        # absolute floors in max|g_minus| at the most abundant row: a tiny abundance stays visible
        return (g_minus.abs() / row_unit).max()

    @torch.no_grad()
    def _residual_metrics(self, itr):
        """(redchi2, sval, fres, err) of r = g - g_target, worst species; err None if absent."""
        g_targets, err_stds, gs, errs = itr.g_targets, itr.err_stds, itr.gs, itr.errs
        n = len(self.particles)
        en = self.error_norm
        units = itr.units
        noisefree = [
            v <= self.eps
            for v in torch.stack(
                [s.reshape(-1).abs().max() / u for s, u in zip(err_stds, units, strict=True)]
            ).tolist()
        ]
        rows = gs[0].numel()
        chi, sv, fr, scales = [], [], [], []
        for j in range(n):
            r = gs[j].reshape(-1) - g_targets[j].reshape(-1)
            std = err_stds[j].reshape(-1)
            # err_std is the damped noise; the plain std lets the chi2 gate accept at iteration 0
            atol = en.atol * units[j] * itr.row_units[j]
            scales.append(atol + en.rtol * itr.g_minuses[j].reshape(-1).abs() + en.c_mc * std)
            sv.append((r * r * itr.weights[j].reshape(-1)).sum())
            fr.append(((r / scales[j]) ** 2).sum())
            if noisefree[j]:
                sc = (
                    en.noisefree_atol * units[j]
                    + en.noisefree_rtol * g_targets[j].reshape(-1).abs()
                )
                chi.append(((r / sc.clamp(min=self.eps * units[j])) ** 2).mean())
            else:  # err_std floored relative to its own max
                floor = self.weight_rel_floor * std.max().clamp(min=self.eps * units[j])
                z = r / std.clamp(min=floor)
                chi.append((z * z).median())
        err_terms = None
        if all(e is not None for e in errs):
            err_terms = [
                ((errs[j].reshape(-1) / scales[j]) ** 2).mean()
                for j in range(n)
                if self.particles[j].track_error
            ]
        # host arithmetic from here: a device divide differs in the last ulp and drives the exit
        got = torch.stack(chi + sv + fr + (err_terms or [])).tolist()
        chi_by = [v if noisefree[j] else v / self._CHI2_1_MEDIAN for j, v in enumerate(got[:n])]
        fres_by = [v / rows for v in got[2 * n : 3 * n]]
        sval_by = [v / rows for v in got[n : 2 * n]]
        err = None if not err_terms else math.sqrt(self._worst(got[3 * n :]))
        return self._worst(chi_by), max(sval_by), self._worst(fres_by), err

    @staticmethod
    def _worst(values):
        """Max, NaN-propagating: Python's max keeps whichever of a NaN pair comes first."""
        return math.nan if any(v != v for v in values) else max(values)

    @staticmethod
    def _windowed_plateau(sval_hist, patience, eta_plateau):
        # windowed, not best-so-far: a steady sub-eta descent keeps iterating
        if len(sval_hist) <= patience:
            return False
        ref = sval_hist[-1 - patience]
        return (ref - sval_hist[-1]) <= eta_plateau * ref

    def _exit_decision(self, it, redchi2, fres, sval, err, sval_hist):
        """(flag, reason), or (None, None) to keep solving; accepts gate on applied GN steps."""
        c = self.picard
        sval_hist.append(sval)
        can_accept = it >= c.min_iters
        if c.fixed_iters is not None:
            # the only exit is the count, so no decision conditions on a noise realization
            return ("healthy", "fixed-iters") if it + 1 >= c.fixed_iters else (None, None)
        rel = c.inner_tol is not None and err is not None and math.sqrt(fres) <= c.inner_tol * err
        if it >= 1 and can_accept and rel:
            # the it >= 1 floor stops a march freezing at iterate 0
            return "healthy", "tol-conv"
        if c.chi2_acc is not None and redchi2 <= c.chi2_acc and can_accept:  # at the MC noise floor
            return ("noop" if it == 0 else "healthy"), "mc-floor"
        if it >= 1 and fres > c.div_fres and sval > c.div_factor * sval_hist[0]:
            # must precede the plateau branch, which reads a growing sval as "stopped improving"
            return "stall", "diverged"
        plateaued = c.eta_plateau is not None and self._windowed_plateau(
            sval_hist, c.plateau_patience, c.eta_plateau
        )
        if plateaued and can_accept:
            return "healthy", "plateau"  # the expressivity floor
        if c.cap_commits and it >= c.max_iters:
            # last, so a criterion that fired on this same iterate names itself in the histogram
            return "cap", "max-iters"
        return None, None

    def _pin_batch(self, condition, itr):
        """Per-species (condition, y, target, weights, PinChannel, line-search Fisher closure)."""
        floors = [self._fisher_floor(u, r) for u, r in zip(itr.units, itr.row_units, strict=True)]
        channels = self.pins.build(
            itr.ys, itr.g_targets, itr.weights, itr.qs, itr.gs, itr.units, floors
        )
        return [
            (
                condition,
                itr.ys[j],
                itr.g_targets[j].detach(),
                itr.weights[j],
                channels[j],
                partial(fisher_weight, itr.qs[j], eps=floors[j]),
            )
            for j in range(len(self.particles))
        ]

    @torch.no_grad()
    def _cfl_step(self, condition, itr):
        # sqrt(<dg,dg>_W / <g,g>_W) in the solver's own metric, max over species; prefit exempt
        worst = 0.0
        for j, p in enumerate(self.particles):
            g_new = p.fit_quantity(condition, itr.ys[j]).reshape(-1)
            dg = g_new - itr.g_minuses[j].reshape(-1) * math.exp(self.eta_shifts[j])
            w = itr.weights[j].reshape(-1)
            den = float((w * g_new * g_new).sum())
            if den > self.eps * float(itr.units[j]):
                worst = max(worst, math.sqrt(float((w * dg * dg).sum()) / den))
        return worst

    @torch.no_grad()
    def _freeze_previous(self, logx_minus, condition):
        """Prepare every species at logx_minus and snapshot its (params, consts) solution."""
        for p in self.all_particles:
            p.set_logx(logx_minus)
            p.prepare(condition)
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
        return params_minus, consts_minus

    def _prefit_network(self):
        """{j: [(e_in, e_out)]}: per prefit species, each number-changing process's prefit legs."""
        changing = {
            j: procs
            for j, (p, ip) in enumerate(zip(self.particles, self.ips, strict=True))
            if p.prefit_number and (procs := self.bath.number_changing_processes(ip))
        }
        columns = [self.ips[j] for j in changing]

        def legs(idxs):
            return tuple(idxs.count(ip) for ip in columns)

        return {
            j: [(legs(proc.idxs_in), legs(proc.idxs_out)) for proc in procs]
            for j, procs in changing.items()
        }

    def _replay(self, j, condition, y, frozen, history):
        """g_minus at y and the scheme's history kwargs, replayed from the frozen snapshots."""
        p = self.particles[j]
        old, dlogx_prev, old2, dlogx_prev2 = history
        g_minus = self._g_minus(p, condition, y, frozen[0][j], frozen[1][j])
        g_prev, g_prev2 = [
            None if rung is None else self._g_minus(p, condition, y, *rung[j])
            for rung in (old, old2)
        ]
        return g_minus, {
            "g_prev": g_prev,
            "dlogx_prev": dlogx_prev,
            "g_prev2": g_prev2,
            "dlogx_prev2": dlogx_prev2,
        }

    @torch.no_grad()
    def _prefit_number(self, condition, dlogx, frozen, history):
        """Shift each prefit species onto its number balance. The Picard loop closes only
        c*kappa_nc/(1 + c*kappa) of the number gap per iterate, ~0 under fast elastic scattering."""
        for p in self.all_particles:
            p.prepare(condition)
        numbers = []  # per species: n_hist, n_live, then gain and loss per process
        for j in self._prefit:
            p = self.particles[j]
            y = self.draw_outer(p, 1).reshape(-1)
            g_minus, past = self._replay(j, condition, y, frozen, history)
            coef, hist = self.scheme.history(g_minus, dlogx, **past)
            rates = self.bath.number_changing_rates(y, self.nsamples, self.ips[j])
            live = p.fit_quantity(condition, y).reshape(-1)
            gs = torch.cat([torch.stack([hist.reshape(-1), live]), coef * p.g_weight(y) * rates])
            q = p.outer_log_prob(y).reshape(-1).exp()
            numbers.append((p.to_number_units(y, gs) / q).mean(dim=-1))
        values = iter(torch.cat(numbers).tolist())
        n_hist, n_live, terms = [], [], []
        for processes in self._prefit.values():
            n_hist.append(next(values))
            n_live.append(next(values))
            terms.append([(next(values), next(values), *legs) for legs in processes])
        for j, u in zip(self._prefit, log_balance_shift(n_hist, n_live, terms), strict=True):
            self.particles[j].shift_log_abundance(u)
            self.eta_shifts[j] = u

    def _assemble(self, condition, dlogx, frozen, history, it):
        """One Picard iterate; a conditional march redraws its rows, the frozen solution replays."""
        # no axes: keep the attempt's tensor, the flux coupling keys its hoist on tensor identity
        if self.condition_prior.dim:
            condition = self.sample_condition(self.batchsize)
        # every collision reads every species' f, so prepare all before assembling any step term
        for p in self.all_particles:
            p.prepare(condition)
        ys, g_targets, errs, err_stds, g_minuses, live_steps = [], [], [], [], [], []
        # the flux coupling differences the live fit against a snapshot at these same rows
        self.bath.before_assemble(self, condition, dlogx, frozen, history, it)
        for j, p in enumerate(self.particles):
            y = self.draw_outer(p, 1).reshape(-1).detach()  # (Ns,) outer momenta
            live = self.bath.get_collision_step_term(
                y, self.nsamples, ip=self.ips[j], accumulate=self.accumulate_nsamples
            )
            # history at the resampled y, replayed from the frozen snapshots: no interpolation
            g_minus, past = self._replay(j, condition, y, frozen, history)
            # kappa + the fit the live collision saw let the scheme reach the contractive point
            g_live = None
            if live.kappa is not None:
                g_live = p.fit_quantity(condition, y).reshape(-1).detach()
            target = self.scheme.build(g_minus, live, dlogx, g_live=g_live, **past)
            ys.append(y)
            g_targets.append(target.g_target)
            errs.append(target.err)
            err_stds.append(target.err_std)
            g_minuses.append(g_minus)
            live_steps.append(live)

        row_units = [self._row_unit(p) for p in self.particles]
        units = [self._g_unit(g, r) for g, r in zip(g_minuses, row_units, strict=True)]
        inputs = [
            self._gn_inputs(p, condition, y, u, r)
            for p, y, u, r in zip(self.particles, ys, units, row_units, strict=True)
        ]
        weights, gs, qs = (list(col) for col in zip(*inputs, strict=True))
        return _Iterate(
            condition,
            ys,
            g_targets,
            g_minuses,
            errs,
            err_stds,
            live_steps,
            weights,
            qs,
            gs,
            units,
            row_units,
        )

    def run_step(self, logx_minus, logx_new, old_solutions=None, dlogx_prevs=None):
        """One logx-step from the live params; old_solutions and dlogx_prevs are newest first."""
        # truncated to the snapshots this scheme keeps, so every consumer only tests for None
        n_prev = self.scheme.n_prev_solutions
        history = (
            _at(old_solutions, 0) if n_prev >= 1 else None,
            _at(dlogx_prevs, 0) if n_prev >= 1 else None,
            _at(old_solutions, 1) if n_prev >= 2 else None,
            _at(dlogx_prevs, 1) if n_prev >= 2 else None,
        )
        # the attempt's draw, for the frozen snapshot; loop rows are itr.condition
        condition = self.sample_condition(self.batchsize)
        dlogx = logx_new - logx_minus

        frozen = self._freeze_previous(logx_minus, condition)
        observer = self.observer
        if observer is not None:
            observer.on_step_begin(self)
        for p in self.all_particles:
            p.set_logx(logx_new)
        if self._prefit:
            self._prefit_number(condition, dlogx, frozen, history)
        sval_hist = []
        self.pins.begin_step()
        # a capped iterate is an ordinary one that ran out of budget, not a failed solve
        committing = ("healthy", "noop", "cap") if self.picard.cap_commits else ("healthy", "noop")
        # cap_commits buys one extra pass, so _exit_decision's cap describes the theta that commits
        for it in range(self.picard.max_iters + (1 if self.picard.cap_commits else 0)):
            itr = self._assemble(condition, dlogx, frozen, history, it)
            # score-fit at the same state the samples were drawn under
            self.bath.madnis.training_step()

            # itr.gs is fit_quantity at this theta and this draw; nothing wrote theta since
            redchi2, sval, fres, err_now = self._residual_metrics(itr)
            flag, reason = self._exit_decision(it, redchi2, fres, sval, err_now, sval_hist)

            apply_now = flag is None
            # a noop advances logx, so its moment drift resolves here; stall/cap must not move theta
            did_pin = (
                apply_now or flag == "noop" or (self.picard.pin_on_exit and flag in committing)
            )
            # neither applying nor pinning would pay a full GN factorization for one diagnostic
            info = {}
            if did_pin:
                batch = self._pin_batch(itr.condition, itr)
                info = self.optimizer.step_batch(batch, apply=apply_now) or {}
                # after the shape GN; runs with both pins off too, to keep the checkpoint fresh
                self.pins.solve(itr.condition, itr.ys, itr.qs)
            if observer is not None:
                observer.on_iterate(self, info, redchi2, fres, sval)
            if flag is not None:  # accepted (noop/healthy) or rejected (stall): theta left in place
                break
        else:
            # out of budget without committing; the stale metrics are harmless, this rolls back
            flag, reason = "cap", "max-iters"

        # multistep carry: this step's frozen g_n is next step's g_{n-1}
        solution_carry = (
            [FrozenSolution(*pair) for pair in zip(*frozen, strict=True)] if n_prev else None
        )
        # committable even where the accuracy gate then rejects the step (floor-commit)
        usable = accepted = flag in committing
        # from the terminal iterate, so the accuracy gate and inner_tol read the same number
        err = err_now if usable else None
        # a noop absorbed nothing, so its err is a bare curvature ratio: never reject on it
        err_trusted = flag != "noop"
        if did_pin:
            # the terminal iteration wrote theta past the state it prepared at
            for p in self.all_particles:
                p.prepare(itr.condition)
        cfl = self._cfl_step(itr.condition, itr)
        if accepted:
            if err_trusted and self.tol is not None and err is not None:
                accepted = err <= self.tol
                if not accepted:
                    # post-loop gates are the last writer: the histogram cannot see the inner exit
                    reason = "err"
            if self.cfl_guard is not None and cfl > self.cfl_guard:
                accepted, reason = False, "cfl"

        result = {
            "flag": flag,
            "reason": reason,
            "converged": accepted,
            "usable": usable,
            "iters": it + 1,
            "fres": fres,
            "err": err,
            "err_trusted": err_trusted,  # False -> the accuracy gate skipped it, so must the PI
            "solution_carry": solution_carry,
        }
        if observer is not None:
            observer.on_step_end(self, itr.condition, itr, cfl, result)
        return result
