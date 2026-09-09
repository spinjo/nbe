"""Shared scaffold of the marching experiments (best / phi4 / phi4_n / neff)."""

import math
import time

import torch
from hydra.utils import instantiate

from beans.distributed import broadcast_
from beans.logger import LOGGER
from beans.ode import ParameterTrajectory
from beans.pretrain import equilibrium_pretrain_batches, fisher_rao_weights, validation_grid
from beans.telemetry import Telemetry
from experiments.base_experiment import BaseExperiment
from experiments.eval_utils import (
    collision_breakdown_features,
    record_feature,
    setpoint_vals,
    xdependence_point,
)
from experiments.march import run_march
from experiments.pretrain import enforce_pretrain_gate, madnis_pretrain
from experiments.stepper_factory import build_stepper, make_controller, make_scheme, pi_dlogx_floor


def log_step(logger, telemetry, clock_str, last, *, extra="", tol=None):
    """Emit one committed/held step's log line from the open telemetry slot, plus the pin-skip
    event. `clock_str` and `extra` (the physics suffix inserted after e/e0) are caller-formatted."""
    line = telemetry.step_line(clock_str, extra=extra)
    if last["converged"]:
        logger.info(line)
    elif last.get("rolled_back"):
        logger.warning(f"{line} -- HELD")
    else:
        err = last.get("err")
        suffix = f" err={err:.2g}>tol={tol:.2g}" if (err is not None and tol is not None) else ""
        logger.info(f"{line} -- FLOOR-COMMIT{suffix}")
    if last.get("pin_skipped"):
        logger.warning("[event] pin-skip (no leverage)")


def report_floor_commits(cfg, committed, floor_commits):
    """Closing verdict on the accuracy gate (shared by best / neff): a march made mostly of
    floor-commits finished by relaxing the tolerance rather than by converging -- except where the
    nominal dlogx already sits at the pi floor and the controller has no shrink room at all."""
    if not committed or floor_commits / committed <= 0.5:
        return
    ev = cfg.evolution
    floor = pi_dlogx_floor(ev) if ev.step_control == "pi" else None
    head = (
        f"{floor_commits}/{committed} committed steps were FLOOR-COMMITs (accepted despite err>tol)"
    )
    if floor is not None and float(ev.dlogx) <= floor * (1 + 1e-9):
        LOGGER.info(f"{head}: dlogx starts at the {floor:g} step floor, so this is expected here.")
    else:
        LOGGER.warning(f"{head}: the march completed by tolerance relaxation, not convergence.")


class MarchingExperiment(BaseExperiment):
    """`logx` names the march clock throughout, including best's physical time t; CLOCK only
    labels it."""

    CLOCK = "logx"
    CLOCK_FMT = ".3f"
    CLOCK_LABEL = r"$x$ (freeze-out clock)"
    LOG_CLOCK = True  # the reported clock is x = exp(logx); False -> logx itself (best's t)
    SETPOINTS_MULTI = False  # setpoint pages keyed clock -> {ip: vals} instead of clock -> vals
    RELIC_METER = True  # n/n_eq curve + log suffix; best's H=0 box has no equilibrium reference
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
        """The stepping scaffold every marching experiment shares; call from init_physics_post."""
        self.trajectory = ParameterTrajectory(
            torch.nn.ModuleList(self._trajectory_modules()),
            particles=self._trajectory_particles(),
            condition=self.condition0,
        )
        self.scheme = make_scheme(self.cfg)
        self.controller = make_controller(self.cfg, self.scheme)
        self.val_grids = [
            validation_grid(self.cfg.evaluation.grid_size).to(self.device, dtype=self.dtype)
            * particle.temperature
            for particle in self.particles
        ]
        self.logx0, self.logx_max = self._clock_range()
        counts, gate_points = self._condition_counts()
        # odd counts, so the eval and gate grids contain the reference point
        even = [k for k in self.condition_prior.axes if int(counts[k]) % 2 == 0]
        assert not even, f"eval control-point counts must be odd; even on axis {even}"
        grid_kw = {"device": self.device, "dtype": self.dtype}
        self.eval_conditions = self.condition_prior.eval_grid(counts, **grid_kw)
        self.gate_conditions = self.condition_prior.gate_grid(counts, gate_points, **grid_kw)
        self.march_logx = []  # committed-step clock (held slots excluded)
        self.march_wall_s = 0.0
        self.n_start = self.e_start = None  # x0 meter anchors, set by post_pretrain after the gate
        self.n_start_species, self.e_start_species = [], []
        # not in _march(): the pretrain curves need somewhere to land when the march is empty
        self.telemetry = Telemetry(
            len(self._marched()),
            clock_label=self.CLOCK_LABEL,
            log_clock=self.LOG_CLOCK,
            batchsize=self.cfg.training.batchsize,
        )
        self.eval_x, self.xdependence = [], []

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
        """Bath index per marched species; None -> the marched list IS the bath list."""
        return None

    def _trajectory_modules(self):
        """The modules a march snapshot carries; neff adds an EM species that is not one of
        self.particles."""
        return self._marched()

    def _trajectory_particles(self):
        """The species a restore must set_logx and prepare; neff adds the photon, which shares the
        electron's temperature parameter instead of owning one."""
        return self._trajectory_modules()

    def _state_modules(self):
        return self.trajectory.module

    # --- pretrain -----------------------------------------------------------------------------

    def make_batch(self):
        return equilibrium_pretrain_batches(
            self.particles, self.condition0, self.cfg.training.batchsize, self.condition_prior
        )

    @torch.no_grad()
    def validate(self):
        # the worst control point, not the mean: gate_val_tol applies the same reduction
        self.particles.eval()
        for particle in self.particles:
            particle.set_logx(self.logx0)
        worst = None
        for i in range(self.gate_conditions.shape[0]):
            residuals, weights = [], []
            for particle, y in zip(self.particles, self.val_grids, strict=True):
                particle.prepare(self.gate_conditions[i : i + 1])
                target = particle.equilibrium_g(y)
                residuals.append(particle.live_g(y) - target)
                # the fit's own Fisher-Rao weight, minus the 1/q importance correction: the
                # validation grid is deterministic, so there is no sampling density to divide out
                weights.append(fisher_rao_weights(torch.zeros_like(target), target))
            metrics = self._residual_metrics(*residuals, weights=weights)
            if worst is None or metrics[0] > worst[0]:
                worst = metrics
        for particle in self.particles:
            particle.prepare(self.condition0)
        return self._record_validation(*worst)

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
        """Between the gate and the first snapshot: the march's own regime, then the conserved x0
        references its meters divide by."""
        if self.PRETRAIN_SELF_ENERGY:
            for particle in self._marched():
                particle.use_equilibrium_self_energy = False
        # after the flip, else n/n0 does not start at 1
        self.n_start_species, self.e_start_species = [], []
        for particle in self.particles:
            particle.set_logx(self.logx0)
            particle.prepare(self.condition0)
            self.n_start_species.append(particle.get_number_density().mean().item())
            self.e_start_species.append(particle.get_energy_density().mean().item())
        self.n_start = sum(self.n_start_species)
        self.e_start = sum(self.e_start_species)

    def _check_pretrain_gate(self):
        """Refuse to march a pretrain that missed equilibrium: gate on the worst species'
        |n/n_eq - 1|."""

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
        if self.logx_max <= self.logx0:  # boundary-condition-only run
            LOGGER.info(
                f"Skipping march ({self.CLOCK}_max={self.logx_max:.3g} "
                f"<= {self.CLOCK}0={self.logx0:.3g})"
            )
            # best's collision-only configs march zero steps yet need the MadNIS flow, whose
            # pretrain samples through a stepper; build_stepper refuses a non-natgrad optimizer
            mad = self.cfg.collision.madnis
            if mad.enabled and mad.pretrain.enabled:
                self._build_stepper()
            return
        self._build_stepper()
        self._drive_march()

    def _build_stepper(self):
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
            telemetry=self.telemetry,
        )
        held = committed = floor_commits = 0
        for logx_new, dlogx, last in march:
            held_slot = last["rolled_back"]
            extra = self._record_step(logx_new, dlogx, held_slot)
            clock = f"{self.CLOCK}={logx_new:{self.CLOCK_FMT}}"
            log_step(LOGGER, self.telemetry, clock, last, extra=extra or "", tol=tol)
            # a held slot did not advance, so its attempted endpoint is a spurious clock
            committed_logx = logx_new - dlogx if held_slot else logx_new
            self.telemetry.end_step(self._clock_value(committed_logx))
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
        """This slot's moments, off every marched species re-prepared at B=1 (run_step left B=Ns).
        Runs on held slots too, where the state is the previous commit's."""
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
        """This slot's evolution curves plus the log line's physics suffix. A held slot was rolled
        back, so its state at `logx` is wrong rather than mislabeled: the telemetry keeps it, the
        results curves do not."""
        state = self._march_moments(logx)
        if not held:
            self.march_logx.append(logx)
            self._append_march_curves(logx, dlogx, state)
        self.telemetry.rec("n_over_n0", state["n"] / self.n_start)
        self.telemetry.rec("e_over_e0", state["e"] / self.e_start)
        return " ".join(self._step_line_extra(state, held))

    def _append_march_curves(self, logx, dlogx, state):
        """Hook: the experiment's own committed-step curves. dlogx is None at the x0 boundary
        point, which _record_start records outside the step loop."""

    def _step_line_extra(self, state, held):
        """This slot's physics log-line parts; records the n/n_eq freeze-out relic. Subclasses
        extend it (neff's T_EM / N_eff) or replace it (phi4_n's per-species meters)."""
        if not self.RELIC_METER:
            return []
        self.telemetry.rec("n_over_neq", state["n"] / state["n_eq"])
        return [f"n/n_eq={state['n'] / state['n_eq']:.3f}"]

    def _report_march(self, committed, held, floor_commits):
        LOGGER.info(f"Finished marching {committed} committed steps ({held} held)")
        report_floor_commits(self.cfg, committed, floor_commits)

    # --- evaluation ---------------------------------------------------------------------------

    @torch.no_grad()
    def evaluate(self):
        if not self.trajectory.logxs:
            LOGGER.info("No trajectory recorded (training disabled?); nothing to evaluate")
            return
        self._evaluate()

    def _evaluate(self):
        """Walk the clock: per-species moments and the (T, mu) fit off the restored state, then the
        MC collision breakdown drawn from each species' own proposal."""
        Ns, nsamples = self.cfg.training.batchsize, self.cfg.evaluation.nsamples
        feats = [{} for _ in self.particles]
        self.eval_x = []
        # an eval-only rerun recorded no x0 anchors, so the meters that divide by them are skipped
        anchored = len(self.n_start_species) == len(self.particles)
        LOGGER.info("Evaluation walk (clock; per-species n/n_eq, |C/H|):")
        for logx in self._eval_logxs():
            self.trajectory.restore_nearest(logx)
            points = [
                xdependence_point(
                    particle,
                    self.val_grids[ip],
                    n_start=self.n_start_species[ip] if anchored else None,
                    e_start=self.e_start_species[ip] if anchored else None,
                )
                for ip, particle in enumerate(self.particles)
            ]
            # B=Ns for the collision; every species, since a process may sample a partner as a leg
            for particle in self.particles:
                particle.prepare(self.condition0.expand(Ns, -1))
            self.eval_x.append(self._clock_value(logx))
            parts = []
            for ip, particle in enumerate(self.particles):
                y_s = broadcast_(particle.sample(1)[0].reshape(-1).detach())  # shared across ranks
                bd, per = self.bath.get_collision_breakdown(y_s, nsamples, ip=ip)
                for key, value in points[ip].items():
                    record_feature(feats[ip], key, value)
                # per-process contribution pages only when there is something to split
                collision_breakdown_features(
                    feats[ip],
                    bd,
                    self.bath.get_hubble().mean().item(),
                    per_process=per if len(per) > 1 else None,
                )
                parts.append(
                    f"p{ip}: n/n_eq={points[ip]['n_over_n_eq']:.3f} "
                    f"|C/H|={bd.net.abs().mean().item():.2e}"
                )
            clock = f"{'x' if self.LOG_CLOCK else self.CLOCK}={self._clock_value(logx):.3e}"
            LOGGER.info(f"  {clock}  " + "  ".join(parts))
        self.xdependence = feats

    def _eval_logxs(self):
        """The clocks the evaluation walk visits: every committed step."""
        return list(self.trajectory.logxs)

    @torch.no_grad()
    def _eval_setpoints(self):
        """Learned-vs-equilibrium distribution (+ Phi fits) at each setpoint, keyed by clock."""
        if not self.trajectory.logxs:
            return {}
        z = validation_grid(self.cfg.evaluation.grid_size).to(self.device)
        out = {}
        logxs = self.trajectory.logxs
        idx = torch.linspace(0, len(logxs) - 1, min(5, len(logxs))).round().long().tolist()
        for logx in (logxs[i] for i in dict.fromkeys(idx)):
            self.trajectory.restore_nearest(logx)
            out[self._clock_value(logx)] = (
                {ip: setpoint_vals(p, z) for ip, p in enumerate(self.particles)}
                if self.SETPOINTS_MULTI
                else setpoint_vals(self.particles[0], z)
            )
        self.trajectory.restore_nearest(self.logx0)  # leave it at the boundary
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
        self._render_plots(self._train_plotter, plot_dict, "Creating training plots")

    def _training_plot_extra(self):
        return {}

    def plot(self):
        plot_dict = dict(
            eval_x=self.eval_x,
            xdependence=self.xdependence,
            multi=self.SETPOINTS_MULTI,
            clock_label=self.CLOCK_LABEL,
            log_clock=self.LOG_CLOCK,
        )
        plot_dict.update(self._plot_extra())
        self._render_plots(self._eval_plotter, plot_dict)

    def _plot_extra(self):
        return {}
