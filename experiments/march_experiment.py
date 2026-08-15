"""Shared scaffold of the marching experiments (best / phi4 / phi4_n / neff): pretrain the x0
boundary condition, gate it, march it, walk it, plot it. A subclass carries only its own physics."""

import math
import time

import torch
from hydra.utils import instantiate

from beans.distributed import broadcast_
from beans.logger import LOGGER
from beans.ode import ParameterTrajectory
from beans.pretrain import equilibrium_pretrain_closure, validation_grid
from beans.telemetry import Telemetry
from experiments.base_experiment import BaseExperiment
from experiments.eval_utils import (
    collision_breakdown_features,
    record_feature,
    setpoint_logxs,
    setpoint_vals,
    xdependence_point,
)
from experiments.utils import (
    build_stepper,
    committed_clock,
    enforce_pretrain_gate,
    log_step,
    madnis_pretrain,
    make_controller,
    make_scheme,
    report_floor_commits,
    run_march,
)


class MarchingExperiment(BaseExperiment):
    """`logx` names the march clock throughout, including best's physical time t at H=0 -- the
    step-size fields, run_march and the stepper all carry that name. CLOCK only labels it."""

    CLOCK = "logx"
    CLOCK_FMT = ".3f"
    CLOCK_LABEL = r"$x$ (freeze-out clock)"
    LOG_CLOCK = True  # the reported clock is x = exp(logx); False -> logx itself (best's t)
    SETPOINTS_MULTI = False  # setpoint pages keyed clock -> {ip: vals} instead of clock -> vals
    RELIC_METER = True  # n/n_eq curve + log suffix; best's H=0 box has no equilibrium reference
    SPECIES_METERS = False  # per-species n/n0 + n/n_eq curves instead of the summed relic (phi4_n)
    PRETRAIN_SELF_ENERGY = False  # fit at the self-consistent equilibrium mass, march in-medium
    _MARCH_REF_ATTRS = ("n_start", "e_start", "n_start_species", "e_start_species")

    # --- setup --------------------------------------------------------------------------------

    def _make_bath(self, particles, **extra):
        """The configured bath over `particles`; `extra` carries an experiment's own bath keys."""
        return instantiate(
            self.cfg.bath,
            particles=particles,
            madnis=self.cfg.collision.madnis,
            allocate_dynamic=self.cfg.collision.allocate_dynamic,
            **extra,
        )

    def _init_march(self):
        """The stepping scaffold every marching experiment shares; call from init_physics_post once
        the bath exists. The optimizer only exists once training starts, so the stepper is built in
        _march()."""
        self.trajectory = ParameterTrajectory(
            torch.nn.ModuleList(self._trajectory_modules()),
            particles=self._trajectory_particles(),
        )
        self.scheme = make_scheme(self.cfg)
        self.controller = make_controller(self.cfg, self.scheme)
        self.val_grids = [
            validation_grid(self.cfg.evaluation.grid_size).to(self.device, dtype=self.dtype)
            * particle.temperature
            for particle in self.particles
        ]
        self.logx0, self.logx_max = self._clock_range()
        self._init_condition_grids()
        self.march_logx = []  # committed-step clock (held slots excluded)
        self.march_wall_s = 0.0
        # x0 anchors of the n/n0 and e/e0 meters, measured by _measure_start after the gate
        self.n_start = self.e_start = None
        self.n_start_species, self.e_start_species = [], []
        # built here, not in _march(): the pretrain curves need somewhere to land when the march is
        # empty. _build_stepper replaces it with the marching collector.
        self.telemetry = self._make_telemetry()
        self.eval_x, self.xdependence = [], []

    def _clock_range(self):
        ev = self.cfg.evolution
        return float(ev.logx_min), float(ev.logx_max)

    def _condition_counts(self):
        """(eval control points per axis, gate points on a continuous axis). Unconditional by
        default; a conditional experiment names its axes' counts."""
        return {}, None

    def _init_condition_grids(self):
        """Eval / gate control-point grids. Without a condition axis both collapse to condition0,
        so every unconditional path keeps its single-point behaviour."""
        counts, gate_points = self._condition_counts()
        even = [k for k in self.condition_prior.axes if int(counts[k]) % 2 == 0]
        assert not even, (
            f"eval control-point counts must be odd so the grids contain the reference point; "
            f"even on axis {even}"
        )
        grid_kw = {"device": self.device, "dtype": self.dtype}
        self.eval_conditions = self.condition_prior.eval_grid(counts, **grid_kw)
        self.gate_conditions = self.condition_prior.gate_grid(counts, gate_points, **grid_kw)

    def _marched(self):
        """The species the stepper marches; also the pretrain and telemetry set."""
        return list(self.particles)

    def _marched_ips(self):
        """Bath index per marched species; None -> the marched list IS the bath list."""
        return None

    def _trajectory_modules(self):
        """The modules a march snapshot carries, so rollback and eval restore reach every marched
        parameter -- neff's EM species holds log(T_EM/T0) and is not one of self.particles."""
        return list(self._marched())

    def _trajectory_particles(self):
        """The species a restore (and every march read-out) must set_logx/prepare; neff adds the
        photon, which shares the electron's temperature parameter instead of owning one."""
        return self._trajectory_modules()

    def _state_modules(self):
        return torch.nn.ModuleList(self._trajectory_modules())

    def _measured_extra(self):
        """Species outside self.particles that count toward the summed n / e meters (neff's coupled
        sector); the per-species anchors stay on self.particles, which is what indexes them."""
        return []

    # --- pretrain -----------------------------------------------------------------------------

    def make_closure(self):
        return equilibrium_pretrain_closure(
            self.particles, self.condition0, self.cfg.training.batchsize, self.condition_prior
        )

    @torch.no_grad()
    def validate(self, step):
        # WORST control point, not the mean: the x0 boundary condition has to hold at every one, and
        # gate_val_tol applies the same reduction. Identical to the single-point path when off.
        self.particles.eval()
        for particle in self.particles:
            particle.set_logx(self.logx0)
        worst = None
        for i in range(self.gate_conditions.shape[0]):
            # every marched species: make_closure fits them all, so early stopping and the scheduler
            # must see them all
            residuals = []
            for particle, y in zip(self.particles, self.val_grids, strict=True):
                particle.prepare(self.gate_conditions[i : i + 1])
                residuals.append(particle.live_g(y) - particle.equilibrium_g(y))
            metrics = self._residual_metrics(*residuals)
            if worst is None or metrics[0] > worst[0]:
                worst = metrics
        for particle in self.particles:
            particle.prepare(self.condition0)
        return self._record_validation(step, *worst)

    def train(self):
        self._pretrain_prepare()
        BaseExperiment.train(self)  # the x0 boundary fit
        self._check_pretrain_gate()
        self.post_pretrain()
        self.trajectory.snapshot(self.logx0)  # after the gate: a gate retry retrains the params
        self._march()

    def _pretrain_prepare(self):
        """Put the marched species at the boundary clock and into their pretrain regime."""
        for particle in self._marched():
            particle.set_logx(self.logx0)
            if self.PRETRAIN_SELF_ENERGY:
                particle.use_equilibrium_self_energy = True

    def post_pretrain(self):
        """Between the gate and the first snapshot: the march's own regime, then the x0 references
        its meters divide by."""
        if self.PRETRAIN_SELF_ENERGY:
            for particle in self._marched():
                particle.use_equilibrium_self_energy = False  # in-medium lagged occupation
        self._measure_start()  # AFTER the flip: else n/n0 starts off 1.0

    def _measure_start(self):
        """The conserved x0 references: per configured species, and summed over the same set the
        march reduces (_measured_extra adds species carrying energy but no anchor of their own)."""
        self.n_start_species, self.e_start_species = [], []
        for particle in self.particles:
            particle.set_logx(self.logx0)
            particle.prepare(self.condition0)
            self.n_start_species.append(particle.get_number_density().mean().item())
            self.e_start_species.append(particle.get_energy_density().mean().item())
        self.n_start = sum(self.n_start_species)
        self.e_start = sum(self.e_start_species)
        for extra in self._measured_extra():
            extra.set_logx(self.logx0)
            extra.prepare(self.condition0)
            self.n_start += extra.get_number_density().mean().item()
            self.e_start += extra.get_energy_density().mean().item()

    def _check_pretrain_gate(self):
        """The march preserves the x0 boundary condition, so refuse to march a pretrain that missed
        equilibrium: gate on the worst species' |n/n_eq - 1|."""

        def evaluate():
            rels = []
            for particle in self.particles:
                particle.set_logx(self.logx0)
                particle.prepare(self.condition0)
                n = particle.get_number_density().mean().item()
                n_eq = particle.equilibrium_partner.get_number_density().mean().item()
                rels.append(abs(n / n_eq - 1.0))
            desc = (
                f"Pretrain gate at x0: max|n/n_eq-1|={max(rels):.2%} over {len(rels)} species "
                f"(per-species {[f'{r:.2%}' for r in rels]}, "
                f"tol={float(self.cfg.pretrain.gate_tol):.2%})"
            )
            return max(rels), desc

        enforce_pretrain_gate(
            self,
            evaluate,
            fail_hint="boundary condition did not reach equilibrium; refusing to march a bad "
            "initial condition",
        )

    # --- march --------------------------------------------------------------------------------

    def _march(self):
        if self._march_skipped():
            return
        self._build_stepper()
        self._drive_march()

    def _march_skipped(self):
        """True (and says so) for a boundary-condition-only run: logx_max == logx0."""
        if self.logx_max > self.logx0:
            return False
        LOGGER.info(
            f"Skipping march ({self.CLOCK}_max={self.logx_max:.3g} "
            f"<= {self.CLOCK}0={self.logx0:.3g})"
        )
        return True

    def _build_stepper(self):
        self.telemetry = self._make_telemetry()
        self.stepper = build_stepper(
            self.cfg,
            self._marched(),
            self.bath,
            self.optimizer,
            self.scheme,
            condition0=self.condition0,
            telemetry=self.telemetry,
            ip=self._marched_ips(),
            condition_prior=self.condition_prior,
        )
        madnis_pretrain(
            self.stepper, self.bath, self.cfg, logx0=self.logx0, condition0=self.condition0
        )

    def _make_telemetry(self):
        return Telemetry(
            len(self._marched()),
            clock_label=self.CLOCK_LABEL,
            log_clock=self.LOG_CLOCK,
            batchsize=self.cfg.training.batchsize,
        )

    def _drive_march(self):
        t0 = time.time()
        ev = self.cfg.evolution
        LOGGER.info(
            f"Marching {self.CLOCK}: {self.logx0:{self.CLOCK_FMT}} -> "
            f"{self.logx_max:{self.CLOCK_FMT}} (integrator={ev.integrator}, dlogx={ev.dlogx}, "
            f"step_control={ev.step_control})"
        )
        tol = float(ev.pi.tol) if ev.step_control == "pi" else None
        self._record_start()
        march = run_march(
            self.stepper,
            self.controller,
            self.trajectory,
            ev,
            logx0=self.logx0,
            logx_max=self.logx_max,
            condition0=self.condition0,
            telemetry=self.telemetry,
        )
        held = committed = floor_commits = 0
        for logx_new, dlogx, last, slot in march:
            extra = self._record_step(logx_new, dlogx, slot.held)
            self.telemetry.rec("dt", dlogx)
            log_step(
                LOGGER, self.telemetry, self._clock_str(logx_new), last, extra=extra or "", tol=tol
            )
            self.telemetry.end_step(self._clock_value(committed_clock(logx_new, dlogx, slot.held)))
            if slot.held:
                held += 1
            else:
                committed += 1
                floor_commits += slot.floor
        self.march_wall_s = time.time() - t0
        self._report_march(committed, held, floor_commits)

    def _clock_str(self, value):
        return f"{self.CLOCK}={value:{self.CLOCK_FMT}}"

    def _clock_value(self, logx):
        """The clock as reported: x = exp(logx), or logx itself on a linear clock."""
        return math.exp(logx) if self.LOG_CLOCK else logx

    def _clock_report(self, logx, fmt=".3e"):
        """`name=value` of the reported clock, for an evaluation-walk log line."""
        return f"{'x' if self.LOG_CLOCK else self.CLOCK}={self._clock_value(logx):{fmt}}"

    def _record_start(self):
        """Hook: the x0 curve point, recorded before the first step. Default: nothing."""

    def _march_moments(self, logx):
        """This slot's moments, off every marched species re-prepared at B=1 (run_step left B=Ns).
        Runs on held slots too, where the state is the previous commit's."""
        for particle in self._trajectory_particles():
            particle.set_logx(logx)
            particle.prepare(self.condition0)
        state = {
            "n_species": [p.get_number_density().mean().item() for p in self.particles],
            "e_species": [p.get_energy_density().mean().item() for p in self.particles],
        }
        if self.RELIC_METER:
            state["n_eq_species"] = [
                p.equilibrium_partner.get_number_density().mean().item() for p in self.particles
            ]
        state["n"], state["e"] = sum(state["n_species"]), sum(state["e_species"])
        state["n_eq"] = sum(state.get("n_eq_species", ()))
        for extra in self._measured_extra():
            state["n"] += extra.get_number_density().mean().item()
            state["e"] += extra.get_energy_density().mean().item()
            if self.RELIC_METER:
                state["n_eq"] += extra.equilibrium_partner.get_number_density().mean().item()
        return state

    def _record_step(self, logx, dlogx, held):
        """This slot's evolution curves plus the log line's physics suffix. A held slot was rolled
        back to the previous clock, so recording its state at `logx` would report a wrong (not just
        mislabeled) value -- the telemetry keeps it, the results curves do not."""
        state = self._march_moments(logx)
        if not held:
            self.march_logx.append(logx)
            self._append_march_curves(logx, dlogx, state)
        self.telemetry.rec("n_over_n0", state["n"] / self.n_start)
        self.telemetry.rec("e_over_e0", state["e"] / self.e_start)
        return " ".join(self._relic_meters(state) + self._step_line_extra(state, held))

    def _relic_meters(self, state):
        """Record the n/n_eq freeze-out relic (and, per species, the n/n0 conservation meter);
        returns their log-line parts."""
        if not self.RELIC_METER:
            return []
        if not self.SPECIES_METERS:
            self.telemetry.rec("n_over_neq", state["n"] / state["n_eq"])
            return [f"n/n_eq={state['n'] / state['n_eq']:.3f}"]
        cons = [n / n0 for n, n0 in zip(state["n_species"], self.n_start_species, strict=True)]
        ratios = [
            n / n_eq for n, n_eq in zip(state["n_species"], state["n_eq_species"], strict=True)
        ]
        # the summed n/n0 above is the only conservation meter a species-changing bath has: "all"
        # moves number between species, so per-species n/n0 is a meter for self/elastic only
        self.telemetry.rec_species("n_over_n0_species", cons)
        self.telemetry.rec_species("n_over_neq_species", ratios)
        return [
            "n/n0=[" + " ".join(f"{c:.5f}" for c in cons) + "]",
            "n/n_eq=[" + " ".join(f"{r:.5f}" for r in ratios) + "]",
        ]

    def _append_march_curves(self, logx, dlogx, state):
        """Hook: the experiment's own committed-step curves. dlogx is None at the x0 boundary point,
        which _record_start records outside the step loop."""

    def _step_line_extra(self, state, held):
        """Hook: further log-line parts for this slot (neff's T_EM / N_eff). Default: none."""
        return []

    def _report_march(self, committed, held, floor_commits):
        LOGGER.info(f"Finished marching {committed} committed steps ({held} held)")
        report_floor_commits(self.cfg, committed, floor_commits)

    # --- evaluation ---------------------------------------------------------------------------

    def _has_trajectory(self):
        return self.trajectory is not None and bool(self.trajectory.logxs)

    @torch.no_grad()
    def evaluate(self):
        if not self._has_trajectory():
            LOGGER.info("No trajectory recorded (training disabled?); nothing to evaluate")
            return
        self._evaluate()

    def _evaluate(self):
        """Walk the clock: per-species moments and the (T, mu) fit off the restored state, then the
        MC collision breakdown drawn from each species' own proposal."""
        Ns, nsamples = self.cfg.training.batchsize, self.cfg.evaluation.nsamples
        feats = [{} for _ in self.particles]
        self.eval_x = []
        LOGGER.info("Evaluation walk (clock; per-species n/n_eq, |C/H|):")
        for logx in self._eval_logxs():
            self.trajectory.restore_nearest(logx, self.condition0)
            points = [
                xdependence_point(
                    particle,
                    self.val_grids[ip],
                    n_start=self._start_ref(self.n_start_species, ip),
                    e_start=self._start_ref(self.e_start_species, ip),
                )
                for ip, particle in enumerate(self.particles)
            ]
            # re-prepare at B=Ns for the collision (set_logx persists from restore); all species,
            # since a cross-species process samples its partner as a free leg
            for particle in self.particles:
                particle.prepare(self.condition0.expand(Ns, -1))
            self.eval_x.append(self._clock_value(logx))
            parts = []
            for ip, particle in enumerate(self.particles):
                y_s = broadcast_(particle.sample(1)[0].reshape(-1).detach())  # shared across ranks
                bd, per = self.bath.get_collision_breakdown(y_s, nsamples, ip=ip, by_process=True)
                for key, value in points[ip].items():
                    record_feature(feats[ip], key, value)
                # per-process contribution pages only when there is something to split
                collision_breakdown_features(
                    feats[ip], bd, per_process=per if len(per) > 1 else None
                )
                parts.append(
                    f"p{ip}: n/n_eq={points[ip]['n_over_n_eq']:.3f} "
                    f"|C/H|={bd.net.abs().mean().item():.2e}"
                )
            LOGGER.info(f"  {self._clock_report(logx)}  " + "  ".join(parts))
        self.xdependence = feats

    @staticmethod
    def _start_ref(refs, ip):
        """The x0 anchor of species `ip`, or None when no march recorded one (eval-only rerun)."""
        return refs[ip] if ip < len(refs) else None

    def _eval_logxs(self):
        """The clocks the evaluation walk visits: evaluation.x_points, else every committed step."""
        points = self.cfg.evaluation.x_points
        return sorted(math.log(float(x)) for x in points) if points else list(self.trajectory.logxs)

    @torch.no_grad()
    def _eval_setpoints(self):
        """Learned-vs-equilibrium distribution (+ Phi fits) at each setpoint, keyed by clock."""
        if not self._has_trajectory():
            return {}
        z = validation_grid(self.cfg.evaluation.grid_size).to(self.device)
        out = {}
        for logx in setpoint_logxs(self.cfg, self.trajectory):
            self.trajectory.restore_nearest(logx, self.condition0)
            out[self._clock_value(logx)] = (
                {ip: setpoint_vals(p, z) for ip, p in enumerate(self.particles)}
                if self.SETPOINTS_MULTI
                else setpoint_vals(self.particles[0], z)
            )
        self.trajectory.restore_nearest(self.logx0, self.condition0)  # leave it at the boundary
        return out

    # --- plots --------------------------------------------------------------------------------

    def plot_training(self):
        plot_dict = dict(
            train_loss=self.train_loss,
            val_loss=self.val_loss,
            train_lr=self.train_lr,
            train_metrics=self.train_metrics,
            telemetry=self.telemetry,
            setpoints=self._eval_setpoints(),
            march_logx=self.march_logx,
            multi=self.SETPOINTS_MULTI,
        )
        plot_dict.update(self._training_plot_extra())
        self._render_plots(plot_dict, "Creating training plots")

    def _training_plot_extra(self):
        return {}

    def plot(self):
        plot_dict = dict(
            eval_x=self.eval_x, xdependence=self.xdependence, multi=self.SETPOINTS_MULTI
        )
        plot_dict.update(self._plot_extra())
        self._render_plots(plot_dict)

    def _plot_extra(self):
        return {}
