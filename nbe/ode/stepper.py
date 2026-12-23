"""Implicit x-step solved by a Picard loop of natural-gradient iterations."""

import math
from collections import namedtuple
from dataclasses import dataclass
from functools import partial

import torch

from ..condition import ConditionPrior
from ..natgrad.moments import (
    live_moments,
    moment_block,
    moment_kinds,
    moment_targets,
    moments_on,
    source_block,
)
from ..natgrad.solvers import NonFiniteSolveError
from ..particle import FrozenConstants

# one species' previous solution: its params and its FrozenConstants
FrozenSolution = namedtuple("FrozenSolution", ["params", "consts"])


@torch.no_grad()
def fisher_weight(q, g, eps):
    """The shape GN Fisher-Rao weight 1/(q*g); an empty backward row (q = inf) weighs 0 at any g."""
    return torch.where(torch.isinf(q), 0.0, 1.0 / (q * g).clamp(min=eps))


def _finite(redchi2, fres, sval):
    return all(math.isfinite(v) for v in (*redchi2, fres, *sval))


def _at(items, k):
    return items[k] if len(items) > k else None


def picard_lag(moves, stds, c_mc):
    """(rho, lag) of one coordinate from its moves R_0..R_k (k >= 2) and the standard errors se_j
    of the states they reached. Move j carries s_j = sqrt(se_j^2 + se_(j-1)^2) of noise; rho is the
    larger of the last two ratios (|R_j| - c s_j)_+ / (|R_(j-1)| + c s_(j-1)), and the lag two
    moves on is rho^2 (|R_k| + c s_k) / (1 - rho), inf where rho >= 1."""
    if not all(math.isfinite(x) for x in (*moves, *stds)):
        return math.inf, math.inf
    k = len(moves) - 1
    a = [abs(m) for m in moves[k - 2 :]]
    s = [math.hypot(stds[j], stds[j - 1]) if j else stds[0] for j in range(k - 2, k + 1)]
    rho = 0.0
    for j in (1, 2):
        num, den = max(a[j] - c_mc * s[j], 0.0), a[j - 1] + c_mc * s[j - 1]
        rho = max(rho, num / den if den > 0 else (math.inf if num > 0 else 0.0))
    if rho >= 1.0:
        return rho, math.inf
    return rho, rho * rho * (a[2] + c_mc * s[2]) / (1.0 - rho)


@dataclass
class PicardConfig:
    """The Picard loop's budget, knobs documented in config/march.yaml. max_iters and min_iters
    count applied GN steps, fixed_iters every assembled iterate (the last judges the commit)."""

    max_iters: int = 30
    min_iters: int = 0
    fixed_iters: int | None = None
    cap_commits: bool = False

    def __post_init__(self):
        if self.max_iters < 1:
            raise ValueError(f"picard.max_iters={self.max_iters} applies no GN step")
        if self.min_iters > self.max_iters and not self.cap_commits:
            raise ValueError(
                f"picard.min_iters={self.min_iters} exceeds max_iters={self.max_iters}: "
                "no step can commit without picard.cap_commits"
            )
        if self.fixed_iters is not None and self.fixed_iters < 2:
            raise ValueError(f"picard.fixed_iters={self.fixed_iters} applies no GN step")


@dataclass
class ErrorNorm:
    """The band every tolerance-normalized residual divides by (config `evolution.error_norm`)."""

    atol: float = 1e-6
    rtol: float = 1e-3
    c_mc: float = 2.0


@dataclass
class _Iterate:
    """What one Picard iterate assembled; every list is indexed like self.particles."""

    condition: torch.Tensor  # this iterate's rows, redrawn on a conditional march
    ys: list  # (B,) test momenta
    g_targets: list
    g_minuses: list
    histories: list  # the step equation is g - history = coef s
    errs: list  # None while the scheme's history is too short
    err_stds: list  # the target's damped MC noise
    live: list  # CollisionStepTerm
    weights: list  # Fisher-Rao GN weights 1/(q*g)
    qs: list  # draw density times the row unit
    gs: list  # fit_quantity at this theta and this draw
    units: list  # g unit of the absolute floors
    row_units: list  # (B,) row mass over its max on a conditional march, else 1
    ratios: list  # (B,) p x row weight under backward rows, else None
    directions: list  # (B,) the previous step's change at ys, else None
    moment_targets: list | None = None  # MomentTarget of a pinned species, else None
    moment_targets_failed: str | None = None
    reads: list | None = None  # (B,) shape reading functional, else None
    influence: list | None = None  # (B,) the GN step's row weights along reads
    fit_residual: list | None = None  # (B,) the residual the GN step's linear model leaves


class ODEStepper:
    _CHI2_1_MEDIAN = 0.454936  # normalizes the robust reduced chi^2 to ~1 at the MC noise floor
    _WEIGHT_REL_FLOOR = 1e-4  # relative floor on the redchi2 std denominator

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
        condition_prior=None,
        tol=None,
        cfl_guard=None,
        observer=None,
        ip=None,
    ):
        self.particles = list(particles)
        # ip maps each stepper particle to its bath particle index; None -> the lists coincide. A
        # None entry is an unknown outside the bath, stepped by its own step_term (LearnedScalar)
        self.ips = list(range(len(self.particles))) if ip is None else list(ip)
        assert len(self.ips) == len(self.particles), "one bath index per stepper particle"

        self.bath = bath
        self.optimizer = optimizer
        self.scheme = scheme
        self.picard = picard or PicardConfig()
        self.error_norm = error_norm or ErrorNorm()
        self.condition0 = condition0  # (1, condition_dim) reference control point
        self.condition_prior = condition_prior or ConditionPrior()
        self.batchsize = batchsize  # B test momenta
        self.nsamples = nsamples  # MC samples of the collision integral
        self.accumulate_nsamples = accumulate_nsamples  # MC chunks averaged (noise / sqrt)
        self.tol = tol  # step-error accept threshold; None -> the exit flag alone decides
        self.cfl_guard = cfl_guard  # max Fisher-Rao step length (None -> off)
        # on_step_begin/on_iterate/on_step_end hooks; None records nothing
        self.observer = observer
        self.eps = self.particles[0].eps

        # a natgrad.pins.Pins over these particles; the stepper builds their moment targets
        self.pins = pins
        self._kinds = [moment_kinds(p) for p in self.particles]
        if any(self._kinds):  # an unknown whose fit is its own moment joins the pinned species
            self._kinds = [
                k or (("g",) if "g" in p.pin_moments else ())
                for k, p in zip(self._kinds, self.particles, strict=True)
            ]
        # the bath's responses reach its own species alone (ip None: outside the bath)
        pinned = zip(self.ips, self.particles, self._kinds, strict=True)
        bath.set_pinned({ip: p for ip, p, k in pinned if k and ip is not None})
        slots = {ip: k for k, (ip, _) in enumerate(bath.pinned)}
        self._slots = [slots.get(ip) for ip in self.ips]  # in the bath's pin-mode responses
        # un-marched partners: prepared each step for the collision + Hubble, but carry no params
        marched = {id(p) for p in self.particles}
        extra_particles = [p for p in (bath.particles or ()) if id(p) not in marched]
        self.all_particles = [*self.particles, *extra_particles]
        # a species whose parameters are all pin modes moves its shape only through its moments
        self._shaped = [
            sum(t.numel() for t in p.parameters() if t.requires_grad) > len(k)
            for p, k in zip(self.particles, self._kinds, strict=True)
        ]

    def sample_condition(self, n):
        """(n, dim) rows' conditions."""
        if not self.condition_prior.dim:
            return self.condition0.expand(n, -1)  # no axes: no draw, no sync
        return self.condition_prior.sample(
            n, device=self.condition0.device, dtype=self.condition0.dtype
        )

    @torch.no_grad()
    def draw_test_momenta(self, j):
        """(y, rows): species j's test momenta (Bath.draw_test_momenta); rows is None under the
        skewed density p, else the BackwardRows for step_term, which weighs them."""
        if self.ips[j] is None:
            return self.particles[j].sample_skewed(1)[0], None
        return self.bath.draw_test_momenta(self.ips[j])

    @torch.no_grad()
    def step_term(self, j, y, nsamples, accumulate=1, rows=None):
        """Species j's CollisionStepTerm at its rows y (draw_test_momenta's rows with them), the
        particles prepared one row per y: the bath's, or an unknown's own outside the bath."""
        if self.ips[j] is None:
            return self.particles[j].step_term(y)
        return self.bath.get_collision_step_term(
            y, nsamples, ip=self.ips[j], accumulate=accumulate, rows=rows
        )

    @torch.no_grad()
    def _gn_inputs(self, particle, condition, y, g_minus, row_weight=None):
        """(weights, g, q, unit, row_unit, ratio, row_weight, g_dens) from one forward pass:
        row_weight the rows' 1/density (None: 1/p), q = density x row unit, ratio = p x row weight
        (None: 1); g_dens = g/density = mass x ratio, so a tail where g underflows divides by
        nothing."""
        p = particle.skewed_log_prob(y).reshape(-1).exp().detach()
        g = particle.fit_quantity(condition, y).reshape(-1).detach()
        mass = particle.row_mass(g, p)
        row_unit = self._row_unit(mass)
        unit = (g_minus.abs() / row_unit).max()
        ratio, g_dens = None, mass
        if row_weight is None:
            q = p * row_unit
            row_weight = 1.0 / p
        else:
            row_weight = row_weight.reshape(-1)
            ratio = p * row_weight
            q = row_unit / row_weight
            g_dens = mass * ratio
        weights = fisher_weight(q, g, self._fisher_floor(unit, row_unit))
        return weights, g, q, unit, row_unit, ratio, row_weight, g_dens

    def _fisher_floor(self, unit, row_unit):
        # on q*g, which carries row_unit twice
        return self.eps * unit * row_unit * row_unit

    def _row_unit(self, mass):
        """(B,) row mass g/p (row_mass) over its max on a conditional march, else 1."""
        if not self.condition_prior.dim:
            return 1.0
        mass = mass.abs()
        return mass / mass.max()

    @torch.no_grad()
    def _residual_metrics(self, itr):
        """(redchi2, sval, fres, err) of r = g - g_target: redchi2 and sval per species (each in
        its own units, so never compared across species), fres worst; err None if absent. fres
        and err are row means over the skewed density p: backward rows keep their scale."""
        g_targets, err_stds, gs, errs = itr.g_targets, itr.err_stds, itr.gs, itr.errs
        n = len(self.particles)
        units = itr.units
        noisefree = [
            v <= self.eps
            for v in torch.stack(
                [s.reshape(-1).abs().max() / u for s, u in zip(err_stds, units, strict=True)]
            ).tolist()
        ]
        rows = [g.numel() for g in gs]
        # row means over the skewed density p: p/rho-weighted under backward rows
        ratios = itr.ratios

        def over_p(j, x):
            return x if ratios[j] is None else ratios[j] * x

        chi, sv, fr = [], [], []
        scales = self._bands(itr)
        for j in range(n):
            r = gs[j].reshape(-1) - g_targets[j].reshape(-1)
            std = err_stds[j].reshape(-1)
            sv.append((r * r * itr.weights[j].reshape(-1)).sum())
            fr.append(over_p(j, (r / scales[j]) ** 2).sum())
            if noisefree[j]:  # no MC floor to reach: converged within the band its error is held to
                chi.append(((r / scales[j]) ** 2).mean())
            else:  # err_std floored relative to its max, in row units
                row = itr.row_units[j]
                floor = self._WEIGHT_REL_FLOOR * (std / row).max().clamp(min=self.eps * units[j])
                z = r / std.clamp(min=floor * row)
                chi.append((z * z).median())
        err_terms = None
        if all(e is not None for e in errs):
            err_terms = [
                over_p(j, (errs[j].reshape(-1) / scales[j]) ** 2).mean()
                for j in range(n)
                if self.particles[j].track_error
            ]
        # host arithmetic from here: a device divide differs in the last ulp and drives the exit
        got = torch.stack(chi + sv + fr + (err_terms or [])).tolist()
        chi_by = [v if noisefree[j] else v / self._CHI2_1_MEDIAN for j, v in enumerate(got[:n])]
        fres_by = [v / k for v, k in zip(got[2 * n : 3 * n], rows, strict=True)]
        sval_by = [v / k for v, k in zip(got[n : 2 * n], rows, strict=True)]
        err = None if not err_terms else math.sqrt(self._worst(got[3 * n :]))
        return chi_by, sval_by, self._worst(fres_by), err

    def _bands(self, itr):
        """(B,) error band per species, atol unit row_unit + rtol |g_minus| + c_mc err_std, the
        norm of err and fres."""
        en = self.error_norm
        return [
            en.atol * itr.units[j] * itr.row_units[j]
            + en.rtol * itr.g_minuses[j].reshape(-1).abs()
            + en.c_mc * itr.err_stds[j].reshape(-1)
            for j in range(len(self.particles))
        ]

    @torch.no_grad()
    def _shape_reads(self, itr):
        """Per species the functional l (B,) reading a shape change as l . dg = <dg, v> / <v, v>,
        or None: v the previous step's change projected off the pin modes, <a, b> = sum a b / q."""
        reads = []
        for j, ch in enumerate(self.pins.channels):
            v = itr.directions[j]
            if not self._shaped[j] or v is None:
                reads.append(None)
                continue
            sq = itr.qs[j].reshape(-1).rsqrt()  # 0 on an empty backward row
            v = sq * v
            if ch is not None:
                sw = itr.weights[j].reshape(-1, 1).sqrt()
                modes = sq.unsqueeze(-1) * torch.where(sw > 0, ch.rows / sw, 0.0)
                v = v - modes @ (torch.linalg.pinv(modes) @ v)
            vv = float(v @ v)
            reads.append(sq * v / vv if vv > 0 else None)
        return reads

    @torch.no_grad()
    def _readings(self, itr, step_scales):
        """{coordinate: (move, std, change)} of the move itr's draw applied: the move, the standard
        error of the state it reached (floored at the pins' tolerance) and that state's change from
        the scheme's history. A shape's move l . (g_new - g) is linear in the rows' residuals with
        weights itr.influence, so its error is their sandwich over itr.fit_residual, the part of
        the residual the fit cannot remove. None for the shape of a refused step (step_scale 0),
        which moved nothing and so measures nothing."""
        out = {}
        for j, p in enumerate(self.particles):
            tgt = itr.moment_targets[j]
            if tgt is not None:
                stats = torch.stack([tgt.move, tgt.std, tgt.change]).T
                for e, (move, std, change) in enumerate(stats[tgt.equations.collisional].tolist()):
                    out[(j, e)] = (move, max(std, self.pins.TOL), change)
            read = itr.reads[j]
            if read is None:
                continue
            if step_scales[j] == 0.0:
                out[(j, "shape")] = None
                continue
            g, history = itr.gs[j].reshape(-1), itr.histories[j].reshape(-1)
            g_new = p.fit_quantity(itr.condition, itr.ys[j]).reshape(-1)
            z = itr.influence[j] * itr.fit_residual[j]
            move, change, zz = torch.stack([read @ (g_new - g), read @ (g_new - history), z @ z])
            n = z.numel()
            se = math.sqrt(float(zz) * n / max(n - 1, 1))
            out[(j, "shape")] = (float(move), max(se, self.pins.TOL), float(change))
        return out

    def _certify(self, record, changes, certified):
        """Certify each coordinate once its lag (picard_lag) is within rtol of its change from the
        scheme's history; True once every coordinate read is."""
        c, rtol = self.error_norm.c_mc, self.error_norm.rtol
        for key, (moves, stds) in record.items():
            if key in certified or len(moves) < 3:
                continue
            _, lag = picard_lag(moves, stds, c)
            if lag <= rtol * abs(changes[key]):
                certified.add(key)
        return len(certified) == len(record)

    @staticmethod
    def _worst(values):
        """Max, NaN-propagating: Python's max keeps whichever of a NaN pair comes first."""
        return math.nan if any(v != v for v in values) else max(values)

    def _pin_batch(self, itr):
        """Per-species (condition, y, target, weights, PinChannel, line-search Fisher closure,
        shape reading functional)."""
        floors = [self._fisher_floor(u, r) for u, r in zip(itr.units, itr.row_units, strict=True)]
        channels = self.pins.channels
        reads = itr.reads or [None] * len(self.particles)
        return [
            (
                itr.condition,
                itr.ys[j],
                itr.g_targets[j].detach(),
                itr.weights[j],
                channels[j],
                partial(fisher_weight, itr.qs[j], eps=floors[j]),
                reads[j],
            )
            for j in range(len(self.particles))
        ]

    @torch.no_grad()
    def _cfl_step(self, itr):
        # sqrt(<dg,dg>_W / <g,g>_W) in the solver's own metric, max over species
        worst = 0.0
        for j in range(len(self.particles)):
            g_new = self.particles[j].fit_quantity(itr.condition, itr.ys[j]).reshape(-1)
            dg = g_new - itr.g_minuses[j].reshape(-1)
            w = itr.weights[j].reshape(-1)
            den = float((w * g_new * g_new).sum())
            num = float((w * dg * dg).sum())
            if not (math.isfinite(den) and math.isfinite(num)):
                worst = math.inf  # an overflowed iterate fails the guard, never passes as 0
            elif den > self.eps * float(itr.units[j]):
                worst = max(worst, math.sqrt(num / den))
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
        # replayed on redrawn rows: constants varying over the rows re-evaluate there
        consts_minus = [FrozenConstants(p, logx_minus, condition) for p in self.particles]
        return params_minus, consts_minus

    @torch.no_grad()
    def _replay(self, j, condition, y, frozen, history):
        """g_minus at y and the scheme's history kwargs, replayed from the frozen snapshots."""
        p = self.particles[j]
        olds, dlogx_prevs = history
        g_minus = p.fit_quantity(condition, y, frozen[0][j], frozen[1][j])
        g_prevs = tuple(
            None if rung is None else p.fit_quantity(condition, y, *rung[j]) for rung in olds
        )
        return g_minus, {"g_prevs": g_prevs, "dlogx_prevs": dlogx_prevs}

    def _assemble(self, condition, dlogx, frozen, history, it):
        """One Picard iterate; a conditional march redraws its rows, the frozen solution replays."""
        # no axes: keep the attempt's tensor, the flux coupling keys its hoist on tensor identity
        if self.condition_prior.dim:
            condition = self.sample_condition(self.batchsize)
        # every collision reads every species' f, so prepare all before assembling any step term
        for p in self.all_particles:
            p.prepare(condition)
        ys, live_steps, g_minuses, pasts, directions = [], [], [], [], []
        # the flux coupling differences the live fit against a snapshot at these same rows
        self.bath.before_assemble(self, condition, dlogx, frozen, history, it)
        for j in range(len(self.particles)):
            y, rows = self.draw_test_momenta(j)
            y = y.reshape(-1).detach()  # (B,) test momenta
            live_steps.append(self.step_term(j, y, self.nsamples, self.accumulate_nsamples, rows))
            # history at the resampled y, replayed from the frozen snapshots: no interpolation
            g_minus, past = self._replay(j, condition, y, frozen, history)
            ys.append(y)
            g_minuses.append(g_minus)
            pasts.append(past)
            g_prev = past["g_prevs"][0] if past["g_prevs"] else None
            directions.append(None if g_prev is None else (g_minus - g_prev).reshape(-1))

        inputs = [
            self._gn_inputs(p, condition, y, g, live.row_weight)
            for p, y, g, live in zip(self.particles, ys, g_minuses, live_steps, strict=True)
        ]
        columns = (list(col) for col in zip(*inputs, strict=True))
        weights, gs, qs, units, row_units, ratios, row_weights, g_dens = columns

        g_targets, errs, err_stds, histories = [], [], [], []
        for j in range(len(self.particles)):
            live = live_steps[j]
            # a stiffness needs the fit the live collision saw: the scheme expands about it
            g_live = gs[j] if live.stiffness is not None else None
            target = self.scheme.build(g_minuses[j], live, dlogx, g_live=g_live, **pasts[j])
            g_targets.append(target.g_target)
            errs.append(target.err)
            err_stds.append(target.err_std)
            histories.append(target.history)
        itr = _Iterate(
            condition,
            ys,
            g_targets,
            g_minuses,
            histories,
            errs,
            err_stds,
            live_steps,
            weights,
            qs,
            gs,
            units,
            row_units,
            ratios,
            directions,
        )
        itr.moment_targets, itr.moment_targets_failed = self._moment_targets(
            itr, dlogx, frozen, history, g_dens, row_weights
        )
        return itr

    def _history_moments(self, j, condition, frozen, history, weights):
        """(n_hist, e_hist) (B,) of the scheme's history: the frozen snapshots' closed forms,
        energies at the live mass (a frozen g at the new x weighs E(y) of the new mass)."""
        p = self.particles[j]
        # the rungs the scheme weighs (it has no weight for a rung its history lacks)
        snaps = [(frozen[0][j], frozen[1][j]), *(r[j] for r in history[0][: len(weights) - 1])]
        moments = [moments_on(p, condition, *s, mass=p.mass) for s in snaps]
        n_hist = sum(w * m[0] for w, m in zip(weights, moments, strict=True))
        e_hist = sum(w * m[1] for w, m in zip(weights, moments, strict=True))
        return n_hist, e_hist

    @torch.no_grad()
    def _moment_targets(self, itr, dlogx, frozen, history, g_dens, row_weights):
        """(MomentTargets, failed): the pinned unknowns' moment equations (natgrad.moments) at
        itr's draw, solved jointly by one Newton move in their pin modes."""
        coef, weights = self.scheme.history_weights(dlogx, history[1])
        condition = itr.condition
        targets, blocks = [None] * len(self.particles), {}
        for j, p in enumerate(self.particles):
            if not self._kinds[j]:
                continue
            if self._kinds[j] == ("g",):
                blocks[j] = source_block(
                    self._slots[j],
                    p,
                    itr.ys[j],
                    itr.gs[j],
                    itr.histories[j],
                    itr.live[j],
                    coef,
                    shared=not self.condition_prior.dim,
                )
                continue
            blocks[j] = moment_block(
                self._slots[j],
                p,
                self._kinds[j],
                condition,
                itr.ys[j],
                g_dens[j],
                itr.histories[j],
                row_weights[j],
                itr.live[j],
                coef,
                *live_moments(p, condition),
                self._history_moments(j, condition, frozen, history, weights),
            )
        if not blocks:
            return targets, None
        solved, failed = moment_targets(list(blocks.values()), coef)
        if not failed:
            for j, tgt in zip(blocks, solved, strict=True):
                targets[j] = tgt
        return targets, failed

    def _read_iterate(self, condition, dlogx, frozen, history, it):
        """Iterate it on a fresh draw, with MadNIS fed: (itr, (redchi2, sval, fres, err))."""
        itr = self._assemble(condition, dlogx, frozen, history, it)
        self.pins.build(itr.moment_targets, itr.weights, itr.gs)
        # score-fit at the same state the samples were drawn under
        self.bath.madnis.training_step()
        return itr, self._residual_metrics(itr)

    def _solve_iterate(self, itr, metered):
        """The shape GN on itr's draw, then the moment pins; None when the moment step failed or a
        factorization met a non-finite matrix. metered: itr gets the shapes' reads and influence."""
        if itr.moment_targets_failed:
            return None
        if metered:
            itr.reads = self._shape_reads(itr)
        try:
            info = self.optimizer.step_batch(self._pin_batch(itr))
            self.pins.solve(itr.condition)
        except NonFiniteSolveError:
            return None
        itr.influence, itr.fit_residual = info.pop("influence"), info.pop("fit_residual")
        return info

    def run_step(self, logx_minus, logx_new, old_solutions=(), dlogx_prevs=()):
        """One logx-step from the live params; old_solutions and dlogx_prevs are newest first."""
        # cut or padded to the snapshots this scheme keeps: every consumer only tests for None
        n_prev = self.scheme.n_prev_solutions
        history = (
            tuple(_at(old_solutions, k) for k in range(n_prev)),
            tuple(_at(dlogx_prevs, k) for k in range(n_prev)),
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
        self.pins.begin_step()
        c = self.picard
        # a capped iterate is an ordinary one that ran out of budget, not a failed solve
        committing = ("healthy", "cap") if c.cap_commits else ("healthy",)
        metered = c.fixed_iters is None
        # the iterate that judges the commit, once known: two past the certifying reading, so no
        # decision reads the draw whose move built the committed state
        commit_at = None if metered else c.fixed_iters - 1
        record, changes, certified = {}, {}, set()
        it = 0
        while True:
            itr, (redchi2, sval, fres, err_now) = self._read_iterate(
                condition, dlogx, frozen, history, it
            )
            flag, reason = None, None
            if not _finite(redchi2, fres, sval):  # a nan/inf iterate crashes the factorization
                flag, reason = "stall", "nonfinite"
            elif commit_at is not None and it >= commit_at:
                flag, reason = "healthy", "lag" if metered else "fixed-iters"
            elif commit_at is None and it >= c.max_iters:  # the moves prove a rate too slow for it
                flag, reason = "cap", "max-iters"
            info = {}
            if flag is None:
                info = self._solve_iterate(itr, metered)
            elif flag in committing and itr.moment_targets_failed:
                info = None  # the iterate that judges the commit holds no moment step
            if info is None:  # a failed moment step or a nan/inf Gram or Fisher matrix: retry
                flag, reason, info = "stall", itr.moment_targets_failed or "nonfinite", {}
            elif flag is None and metered:
                for key, reading in self._readings(itr, info["step_scale"]).items():
                    if reading is None:  # the ratios need consecutive moves: start over
                        record[key] = ([], [])
                        continue
                    move, std, change = reading
                    moves, stds = record.setdefault(key, ([], []))
                    moves.append(move)
                    stds.append(std)
                    changes[key] = change
                # a rate is read from two ratios: one fits any mixture of rates
                if it >= 2 and commit_at is None and self._certify(record, changes, certified):
                    commit_at = max(it + 2, min(c.min_iters, c.max_iters))
            if observer is not None:
                # telemetry keeps the worst species
                observer.on_iterate(self, info, self._worst(redchi2), fres, self._worst(sval))
            if flag is not None:  # an exit: theta left in place
                break
            it += 1

        # multistep carry: this step's frozen g_n is next step's g_{n-1}
        solution_carry = [FrozenSolution(*pair) for pair in zip(*frozen, strict=True)]
        # usable even where a gate then rejects the step (floor-commit)
        usable = accepted = flag in committing
        err = err_now if usable else None
        cfl = self._cfl_step(itr)
        if accepted:
            if self.tol is not None and err is not None:
                accepted = err <= self.tol
                if not accepted:
                    reason = "err"
            if self.cfl_guard is not None and cfl > self.cfl_guard:
                accepted, reason = False, "cfl"
        if usable and self.pins.refused(self.error_norm.rtol):
            # the committed state's pin missed by more than the step's own band
            flag, reason = "stall", "pin-refused"
            usable = accepted = False
            err = None

        result = {
            "flag": flag,
            "reason": reason,
            "converged": accepted,
            "usable": usable,
            "iters": it + 1,
            "fres": fres,
            "err": err,
            "solution_carry": solution_carry,
        }
        if observer is not None:
            observer.on_step_end(self, itr, cfl, result)
        return result
