"""Shared scaffold of the marching experiments."""

import math
import time
from collections import Counter

import torch
from hydra.utils import instantiate

from experiments.base_experiment import BaseExperiment
from experiments.eval_utils import (
    collision_breakdown_features,
    record_feature,
    setpoint_vals,
    validation_grid,
    xdependence_point,
)
from experiments.logger import LOGGER
from experiments.march import run_march
from experiments.plots import plot_common, plot_eval_xdependence
from experiments.pretrain import enforce_pretrain_gate, madnis_pretrain
from experiments.telemetry import StepRecorder, Telemetry
from nbe.condition import LogAxis
from nbe.natgrad import NaturalGradientOptimizer
from nbe.natgrad.pins import Pins
from nbe.ode import (
    ErrorNorm,
    FixedStep,
    IntegratorScheme,
    ODEStepper,
    ParameterTrajectory,
    PicardConfig,
    PIController,
)
from nbe.pretrain import fisher_rao_weights, pretrain_batches


def make_controller(cfg, scheme):
    """Step-size controller from cfg.evolution.step_control (fixed | pi)."""
    ev = cfg.evolution
    if ev.step_control == "fixed":
        return FixedStep(ev.dlogx_min)
    if ev.step_control != "pi":
        raise NotImplementedError(f"step_control {ev.step_control!r} not implemented")
    return PIController(
        dlogx_floor=ev.dlogx_min,
        dlogx_max=ev.dlogx_max,
        rho_grow=scheme.rho_grow,
        **ev.pi,
    )


def condition_grid(prior, counts, *, gate=False, gate_points=None, device=None, dtype=None):
    """(prod(counts), dim) control points, axis 0 slowest; counts maps axis name to point count. A
    gate grid spans every axis's bounds, at gate_points per axis when given."""
    if not prior.axes:
        return torch.zeros(1, 0, device=device, dtype=dtype)
    if gate and gate_points:
        counts = dict.fromkeys(prior.axes, gate_points)
    cols = []
    for name, axis in prior.axes.items():
        n = counts[name]
        # odd n puts the centre point exactly on 0; a log axis's eval grid stays off the bounds
        edge = 2.0 / (n + 1) if isinstance(axis, LogAxis) and not gate else 0.0
        points = torch.linspace(-1.0 + edge, 1.0 - edge, n, device=device, dtype=dtype)
        cols.append(points if n > 1 else torch.zeros(1, device=device, dtype=dtype))
    mesh = torch.meshgrid(*cols, indexing="ij")
    return torch.stack([m.reshape(-1) for m in mesh], dim=-1)


def log_step(telemetry, clock, last, *, pins, rtol):
    """One step's log line off the open telemetry slot, and a warning per species whose pin missed a
    moment by more than rtol."""
    line = telemetry.step_line(clock)
    if last["converged"]:
        LOGGER.info(line)
    elif last["held"]:
        LOGGER.warning(f"{line} HELD")
    else:
        LOGGER.info(f"{line} FLOOR-COMMIT")
    for j in pins.refused(rtol):
        LOGGER.warning(f"pin refused species={j} max|r|={max(pins.last[j]):.2e} > rtol={rtol:.1e}")


def picard_exits(picard):
    """The Picard exit rule of a PicardConfig, in a few words."""
    if picard.fixed_iters is not None:
        return f"fixed {picard.fixed_iters} iters"
    return f"lag exit (min {picard.min_iters}, max {picard.max_iters})"


def _tally(values):
    """'a 3, b 1', most frequent first."""
    return ", ".join(f"{k} {n}" for k, n in Counter(values).most_common())


def log_walk(n_states, wall_s):
    LOGGER.info(f"Evaluation walk: {n_states} states, {wall_s:.0f} s")


class MarchingExperiment(BaseExperiment):
    """`logx` names the march clock throughout, including thermalisation's physical time t."""

    CLOCK = "logx"
    CLOCK_FMT = ".3f"
    CLOCK_LABEL = r"$x$ (freeze-out clock)"
    LOG_CLOCK = True  # the reported clock is x = exp(logx); False -> logx itself (the box's t)
    RELIC_METER = True  # n/n_eq telemetry curve
    _train_plotter = staticmethod(plot_common)  # run plots; an experiment adds its own pages
    _eval_plotter = staticmethod(plot_eval_xdependence)

    def _make_bath(self, particles, **extra):
        c = self.cfg.collision
        bath = instantiate(self.cfg.bath, particles=particles, madnis=c.madnis, **extra)
        bath.set_backward(c.backward_test_momenta, c.backward_channel)
        return bath

    def _init_march(self):
        """The stepping scaffold every marching experiment shares; call from init_physics_post."""
        self.logx0, self.logx_max = self._clock_range()
        ips = self._marched_ips() or range(len(self._marched()))
        for j, (particle, ip) in enumerate(zip(self._marched(), ips, strict=True)):
            assert ip is None or self.bath.particles[ip] is particle, (
                f"marched species {j} is not species {ip} of the bath: list the evolved species "
                "first and in the same order, or override _marched_ips"
            )
        record_flows = self.cfg.save_trajectory and self.cfg.save_madnis_trajectory
        self.trajectory = ParameterTrajectory(
            torch.nn.ModuleList(self._trajectory_modules()),
            particles=self._trajectory_particles(),
            condition=self.condition0,
            flows=self.bath.madnis,
            flow_range=(self.logx0, self.logx_max) if record_flows else None,
        )
        ev = self.cfg.evolution
        self.scheme = IntegratorScheme(ev.integrator)
        self.controller = make_controller(self.cfg, self.scheme)
        self.val_grids = [
            validation_grid(self.cfg.evaluation.grid_size).to(self.device, dtype=self.dtype)
            * particle.temperature
            for particle in self.particles
        ]
        self.logx_start = self.logx0  # the march's first clock; a resume moves it, x0 stays
        counts, gate_points = self._condition_counts()
        # odd counts, so the eval and gate grids contain the reference point
        even = [k for k in self.condition_prior.axes if int(counts[k]) % 2 == 0]
        assert not even, f"eval control-point counts must be odd; even on axis {even}"
        grid_kw = {"device": self.device, "dtype": self.dtype}
        self.eval_conditions = condition_grid(self.condition_prior, counts, **grid_kw)
        self.gate_conditions = condition_grid(
            self.condition_prior, counts, gate=True, gate_points=gate_points, **grid_kw
        )
        self.march_logx = []  # committed-step clock (held slots excluded)
        self.march_wall_s = 0.0
        self.n_start = self.e_start = None  # x0 meter anchors, set by post_pretrain after the gate
        self.n_start_species, self.e_start_species = [], []
        # not in _march(): the pretrain curves need somewhere to land when the march is empty
        self.telemetry = Telemetry(len(self._marched()), batchsize=self.cfg.training.batchsize)
        self.eval_x, self.xdependence = [], []
        self._log_method()

    def _log_method(self):
        """The march's and the solver's settings, two lines."""
        cfg, ev, c = self.cfg, self.cfg.evolution, self.cfg.collision
        fmt, norm = self.CLOCK_FMT, ErrorNorm(**ev.error_norm)
        step = (
            f"pi step ({ev.dlogx_min:g}..{ev.dlogx_max:g}, tol {self.controller.tol:g})"
            if ev.step_control == "pi"
            else f"fixed step {ev.dlogx_min:g}"
        )
        rows, axes = "", ", ".join(self.condition_prior.axes)
        if axes:
            rows = f"; {self.eval_conditions.shape[0]} eval rows on ({axes})"
        LOGGER.info(
            f"March: {self.CLOCK} {self.logx0:{fmt}} -> {self.logx_max:{fmt}}, {ev.integrator}, "
            f"{step}, rtol {norm.rtol:g}, atol {norm.atol:g}{rows}"
        )
        if cfg.training.mode == "gd":
            fit = f"gd {cfg.training.optimizer}, lr {cfg.training.lr:g}"
        else:
            solver = cfg.training.natgrad.solver
            fit = f"natgrad {solver.name}, diag_shift {solver.diag_shift:g}"
        acc = f" x{c.accumulate_nsamples}" if c.accumulate_nsamples != 1 else ""
        on = {True: "on", False: "off"}
        momenta, channel = on[bool(c.backward_test_momenta)], on[bool(c.backward_channel)]
        LOGGER.info(
            f"Solver: batchsize {cfg.training.batchsize}, nsamples {c.nsamples}{acc}, backward "
            f"test momenta {momenta} channel {channel}, MadNIS {on[bool(c.madnis.enabled)]}; "
            f"Picard {picard_exits(PicardConfig(**cfg.picard))}; "
            f"{fit}"
        )

    def _clock_range(self):
        ev = self.cfg.evolution
        return float(ev.logx_min), float(ev.logx_max)

    def _condition_counts(self):
        """(eval control points per axis, gate points on a continuous axis); unconditional here."""
        return {}, None

    def _marched(self):
        """The species the stepper marches; also the pretrain and telemetry set."""
        return list(self.particles)

    def _marched_ips(self):
        """Bath index per marched species; None -> the marched list is the bath list."""
        return None

    def _trajectory_modules(self):
        """The modules a march snapshot carries."""
        return self._marched()

    def _trajectory_particles(self):
        """The species a restore must set_logx and prepare."""
        return self._trajectory_modules()

    def _state_modules(self):
        return self.trajectory.module

    @torch.no_grad()
    def validate(self):
        # the worst control point, not the mean
        for particle in self.particles:
            particle.set_logx(self.logx0)
        worst = None
        for i in range(self.gate_conditions.shape[0]):
            residuals, weights = [], []
            for particle, y in zip(self.particles, self.val_grids, strict=True):
                particle.prepare(self.gate_conditions[i : i + 1])
                target = self._boundary_target(particle, y)
                residuals.append(particle.live_g(y) - target)
                # zero log q: a deterministic grid has no sampling density to divide out
                weights.append(fisher_rao_weights(torch.zeros_like(target), target))
            metrics = self._residual_metrics(*residuals, weights=weights)
            if worst is None or metrics[0] > worst[0]:
                worst = metrics
        for particle in self.particles:
            particle.prepare(self.condition0)
        return self._record_validation(*worst)

    def _boundary_seed(self, particle, condition):
        """Hook: the x0 seed at these rows as (occupancy, log_n), y -> f/f_eq and the (rows,)
        ln(n_target/n_eq); None = equilibrium."""
        return None

    def _boundary_target(self, particle, y):
        """The x0 fit target in fit_quantity units at the particle's prepared rows."""
        target = particle.equilibrium_g(y)
        seed = self._boundary_seed(particle, particle.condition)
        return target if seed is None else target * seed[0](y)

    def _boundary_log_n(self, particle, condition):
        seed = self._boundary_seed(particle, condition)
        return None if seed is None else seed[1]

    def make_batch(self):
        batches = pretrain_batches(
            self.particles,
            self.condition0,
            self.cfg.training.batchsize,
            self.condition_prior,
            lambda particle: lambda y: self._boundary_target(particle, y),
        )
        out = []
        for (condition, y, target, weights), particle in zip(batches, self.particles, strict=True):
            log_n = self._boundary_log_n(particle, condition)
            if log_n is not None:
                # the Fisher-Rao weight 1/(q t) weights a row by its target abundance; divide it
                # out, as the stepper's row units do in the march
                weights = weights * (-log_n).exp()
                weights = weights / weights.mean()
            out.append((condition, y, target, weights))
        return out

    def train(self):
        if self.cfg.evolution.resume is None:
            self._initial_state()
            self.trajectory.snapshot(self.logx0)  # after the gate: a gate retry retrains the params
        else:
            self._load_state(self.cfg.evolution.resume)
            self.logx_start = self.trajectory.logxs[-1]
            LOGGER.info(f"Resuming the march at {self.CLOCK}={self.logx_start:{self.CLOCK_FMT}}")
        self._march()

    def _initial_state(self):
        """The state at x0: the gated boundary fit."""
        self._pretrain_prepare()
        BaseExperiment.train(self)
        self._check_pretrain_gate()
        self.post_pretrain()

    def _state(self):
        return super()._state() | {
            "trajectory": self.trajectory.state_dict() if self.cfg.save_trajectory else None,
            "madnis_flows": self.bath.madnis.state_dict(),
        }

    def _load_state(self, run_dir):
        """The run's trajectory, x0 references and flows, left at its last step."""
        state = super()._load_state(run_dir)
        if not state["trajectory"]:
            raise ValueError(f"{run_dir} was saved with save_trajectory=false")
        self.trajectory.load_state_dict(state["trajectory"])
        logxs = self.trajectory.logxs
        self.trajectory.restore_nearest(logxs[0])
        self.post_pretrain()
        self.trajectory.restore_nearest(logxs[-1])
        # flows are built lazily at the first collision, so the bath applies them then
        self.bath.madnis.load_state_dict(state["madnis_flows"])
        LOGGER.info(f"Loaded {len(logxs)} trajectory snapshots")
        return state

    def _pretrain_prepare(self):
        """Put the marched species at the boundary clock and into their pretrain regime."""
        for particle in self._marched():
            particle.set_logx(self.logx0)
            particle.start_at_equilibrium(self.condition0)

    def post_pretrain(self):
        """Record the x0 references the meters divide by; a loaded run repeats it at its x0."""
        for particle in self.particles:
            particle.set_logx(self.logx0)
            particle.prepare(self.condition0)
        self.n_start_species = [p.get_number_density().mean().item() for p in self.particles]
        self.e_start_species = [p.get_energy_density().mean().item() for p in self.particles]
        self.n_start = sum(self.n_start_species)
        self.e_start = sum(self.e_start_species)

    def _check_pretrain_gate(self):
        """Refuse to march a pretrain whose worst |n/n_target - 1| over species and gate rows misses
        gate_tol; the centre row alone passes a seeded conditional march whose edge rows are off."""

        def evaluate():
            per = [[] for _ in self.particles]
            for particle in self.particles:
                particle.set_logx(self.logx0)
            for i in range(self.gate_conditions.shape[0]):
                rows = self.gate_conditions[i : i + 1]
                for j, particle in enumerate(self.particles):
                    particle.prepare(rows)
                    n = particle.get_number_density().mean().item()
                    n_eq = particle.equilibrium_partner.get_number_density().mean().item()
                    log_n = self._boundary_log_n(particle, rows)
                    n_target = n_eq if log_n is None else n_eq * log_n.exp().mean().item()
                    per[j].append(abs(n / n_target - 1.0))
            for particle in self.particles:
                particle.prepare(self.condition0)
            # torch's max propagates a nan, which then fails the gate
            rels = [float(torch.tensor(v).max()) for v in per]
            worst = float(torch.tensor(rels).max())
            per = f" (per species {' '.join(f'{r:.2%}' for r in rels)})" if len(rels) > 1 else ""
            desc = (
                f"Pretrain gate at x0: max|n/n_target-1| {worst:.2%}{per}, "
                f"{self.gate_conditions.shape[0]} rows, tol {float(self.cfg.pretrain.gate_tol):.2%}"
            )
            return worst, desc

        enforce_pretrain_gate(self, evaluate, lambda: BaseExperiment.train(self))

    def _march(self):
        mad = self.cfg.collision.madnis
        # a resumed march has its flows already
        fit_flows = mad.enabled and mad.pretrain.enabled and self.cfg.evolution.resume is None
        if self.logx_max <= self.logx_start:  # boundary-condition-only run
            LOGGER.info(
                f"Skipping march ({self.CLOCK}_max={self.logx_max:.3g} "
                f"<= {self.CLOCK}_start={self.logx_start:.3g})"
            )
            # the MadNIS flow pretrain samples through a stepper, even for a zero-step march
            if fit_flows:
                self._build_stepper()
                madnis_pretrain(self.stepper, self.bath, mad.pretrain, logx0=self.logx0)
            return
        self._build_stepper()
        if fit_flows:
            madnis_pretrain(self.stepper, self.bath, mad.pretrain, logx0=self.logx0)
        # the pretrained proposal
        self.trajectory.snapshot_flows(self.logx_start)
        self._drive_march()

    def _build_stepper(self):
        """tol arms the embedded-error accept gate, which only step_control=pi provides."""
        if not isinstance(self.optimizer, NaturalGradientOptimizer):
            raise ValueError(
                f"the march needs training.mode=natgrad, not {type(self.optimizer).__name__}"
            )
        cfg, c, ev = self.cfg, self.cfg.collision, self.cfg.evolution
        particles = self._marched()
        shifts = [p.solver_diag_shift for p in particles]
        if particles != list(self.particles) or any(s is not None for s in shifts):
            # the optimizer captures its parameters at construction: rebuild it over the marched
            self.optimizer = self.optimizer.rebuild(particles, diag_shifts=shifts)
        self.stepper = ODEStepper(
            particles,
            self.bath,
            self.optimizer,
            self.scheme,
            condition0=self.condition0,
            batchsize=cfg.training.batchsize,
            nsamples=c.nsamples,
            accumulate_nsamples=c.accumulate_nsamples,
            picard=PicardConfig(**cfg.picard),
            error_norm=ErrorNorm(**ev.error_norm),
            pins=Pins(particles, self.optimizer, rcond=cfg.training.pin_rcond),
            condition_prior=self.condition_prior,
            tol=self.controller.tol,
            cfl_guard=ev.cfl_guard,
            observer=None
            if self.telemetry is None
            else StepRecorder(self.telemetry, self.bath, self._step_meters()),
            ip=self._marched_ips(),
        )

    def _step_meters(self):
        """Hook: extra callables(stepper) -> stats dict the step recorder logs."""
        return ()

    def _drive_march(self):
        t0 = time.time()
        ev = self.cfg.evolution
        self._record_start()
        march = run_march(
            self.stepper,
            self.controller,
            self.trajectory,
            ev,
            logx0=self.logx_start,
            logx_max=self.logx_max,
            telemetry=self.telemetry,
        )
        held = committed = floor_commits = 0
        for logx_new, dlogx, last in march:
            held_slot = last["held"]
            self._record_step(logx_new, dlogx, held_slot)
            clock = f"{self.CLOCK}={logx_new:{self.CLOCK_FMT}}"
            log_step(
                self.telemetry,
                clock,
                last,
                pins=self.stepper.pins,
                rtol=self.stepper.error_norm.rtol,
            )
            # a held slot did not advance, so its attempted endpoint is a spurious clock
            self.telemetry.end_step(self._clock_value(logx_new - dlogx if held_slot else logx_new))
            if held_slot:
                held += 1
            else:
                committed += 1
                floor_commits += not last["converged"]
        self.march_wall_s = time.time() - t0
        self._report_march(committed, held, floor_commits)

    def _clock_value(self, logx):
        """The clock as reported: x = exp(logx), or logx itself on a linear clock."""
        return math.exp(logx) if self.LOG_CLOCK else logx

    def _record_start(self):
        """Hook: the x0 curve point, recorded before the first step."""

    def _march_moments(self, logx):
        """This slot's moments at B=1; on a held slot the state is the previous commit's."""
        for particle in self._trajectory_particles():
            particle.set_logx(logx)
            particle.prepare(self.condition0)
        state = {
            "n_species": [p.get_number_density().mean().item() for p in self.particles],
            "e_species": [p.get_energy_density().mean().item() for p in self.particles],
        }
        state["n"], state["e"] = sum(state["n_species"]), sum(state["e_species"])
        if self.RELIC_METER:
            state["n_eq_species"] = [
                p.equilibrium_partner.get_number_density().mean().item() for p in self.particles
            ]
            state["n_eq"] = sum(state["n_eq_species"])
        return state

    def _record_step(self, logx, dlogx, held):
        """This slot's curves; a held slot's wrong state stays in telemetry only."""
        state = self._march_moments(logx)
        if not held:
            self.march_logx.append(logx)
            self._append_march_curves(logx, dlogx, state)
        self.telemetry.rec("n_over_n0", state["n"] / self.n_start)
        self.telemetry.rec("e_over_e0", state["e"] / self.e_start)
        if self.RELIC_METER:
            # n_eq underflows to 0 past m/T ~ 740 (e^-m/T) while a relic n stays finite
            ratio = state["n"] / state["n_eq"] if state["n_eq"] > 0 else math.inf
            self.telemetry.rec("n_over_neq", ratio)

    def _append_march_curves(self, logx, dlogx, state):
        """Hook: the committed-step curves; dlogx is None at the x0 boundary point."""

    def _report_march(self, committed, held, floor_commits):
        step = self.telemetry.step
        rejected = [r for v in step.get("rejected", []) if v for r in v.split(",")]
        exits = [
            r for r, h in zip(step.get("reason", []), step.get("held", []), strict=True) if not h
        ]
        wall = self.march_wall_s
        LOGGER.info(
            f"March done: {committed} steps in {wall / 60:.1f} min "
            f"({wall / max(committed + held, 1):.2g} s/step); {len(rejected)} rejected"
            + (f" ({_tally(rejected)})" if rejected else "")
            + f", {held} held, {floor_commits} floor-commits"
            + (f"; exits {_tally(exits)}" if exits else "")
        )
        if committed and floor_commits / committed > 0.5:
            LOGGER.warning(
                f"{floor_commits}/{committed} committed steps were FLOOR-COMMITs "
                "(accepted despite err>tol)"
            )

    @torch.no_grad()
    def evaluate(self):
        if not self.trajectory.logxs:
            LOGGER.info("No trajectory recorded (training disabled?); nothing to evaluate")
            return
        self._evaluate()

    def _evaluate(self):
        """Walk the clock: per-species moments and (T, mu) fit, then the MC collision breakdown."""
        batchsize, c = self.cfg.training.batchsize, self.cfg.collision
        feats = [{} for _ in self.particles]
        self.eval_x = []
        t0 = time.time()
        logxs = self._eval_logxs()
        for logx in logxs:
            self.trajectory.restore_nearest(logx)
            points = [
                xdependence_point(
                    particle,
                    self.val_grids[ip],
                    n_start=self.n_start_species[ip],
                    e_start=self.e_start_species[ip],
                )
                for ip, particle in enumerate(self.particles)
            ]
            # one row per test momentum; every species: a process may sample a partner as a leg
            for particle in self.bath.particles:
                particle.set_logx(logx)
                particle.prepare(self.condition0.expand(batchsize, -1))
            self.eval_x.append(self._clock_value(logx))
            bath_ips = self._marched_ips() or range(len(self.particles))
            for ip, particle in enumerate(self.particles):
                y_s = particle.sample(1)[0].reshape(-1).detach()
                bd, per = self.bath.get_collision_breakdown(
                    y_s, c.nsamples, ip=bath_ips[ip], accumulate=c.accumulate_nsamples
                )
                for key, value in points[ip].items():
                    record_feature(feats[ip], key, value)
                collision_breakdown_features(
                    feats[ip],
                    bd,
                    self.bath.get_hubble().mean().item(),
                    per,
                )
        self.xdependence = feats
        log_walk(len(logxs), time.time() - t0)

    def _eval_logxs(self):
        """The clocks the evaluation walk visits: every committed step."""
        return list(self.trajectory.logxs)

    @torch.no_grad()
    def _eval_setpoints(self):
        """Learned vs equilibrium distribution at up to five evenly spread committed clocks."""
        logxs = self.trajectory.logxs
        if not logxs:
            return {}
        z = validation_grid(self.cfg.evaluation.grid_size).to(self.device)
        idx = torch.linspace(0, len(logxs) - 1, min(5, len(logxs))).round().long().tolist()
        out = {}
        for logx in [logxs[i] for i in dict.fromkeys(idx)]:
            self.trajectory.restore_nearest(logx)
            out[self._clock_value(logx)] = setpoint_vals(self.particles[0], z)
        self.trajectory.restore_nearest(self.logx0)  # leave it at the boundary
        return out

    def plot_training(self):
        plot_dict = dict(
            train_loss=self.train_loss,
            val_loss=self.val_loss,
            val_step=self.val_step,
            train_lr=self.train_lr,
            train_metrics=self.train_metrics,
            telemetry=self.telemetry,
            setpoints=self._eval_setpoints(),
            march_logx=self.march_logx,
            clock_label=self.CLOCK_LABEL,
            log_clock=self.LOG_CLOCK,
            pi_tol=self.controller.tol,
            **self._training_plot_extra(),
        )
        self._train_plotter(self.cfg, self._plot_dir(), plot_dict)

    def _training_plot_extra(self):
        return {}

    def plot(self):
        plot_dict = dict(
            eval_x=self.eval_x,
            xdependence=self.xdependence,
            clock_label=self.CLOCK_LABEL,
            log_clock=self.LOG_CLOCK,
            **self._plot_extra(),
        )
        self._eval_plotter(self.cfg, self._plot_dir(), plot_dict)

    def _plot_extra(self):
        return {}
