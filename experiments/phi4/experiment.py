"""phi4 freeze-out experiment: pretrain equilibrium y^2*f at x0, then march in logx via ODEStepper."""

import math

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
from experiments.phi4.plots import plotter
from experiments.utils import (
    build_stepper,
    committed_clock,
    enforce_pretrain_gate,
    git_sha,
    log_step,
    madnis_pretrain,
    make_controller,
    make_scheme,
    run_march,
)


class Phi4SingleExperiment(BaseExperiment):
    _plotter = staticmethod(plotter)
    _MARCH_REF_ATTRS = ("n_start", "e_start")

    def init_physics_pre(self):
        m = self.cfg.model
        p0 = self.cfg.particles.modules[0]
        p0.is_boson = m.is_boson
        p0.mass = m.mass
        p0.mass0 = m.mass0
        p0.dofs = m.dofs
        p0.temperature = m.temperature

    def init_physics_post(self):
        particle = self.particles[0]
        self.bath = instantiate(
            self.cfg.bath,
            particles=self.particles,
            madnis=self.cfg.collision.madnis,
            allocate_dynamic=self.cfg.collision.allocate_dynamic,
        )
        # ODEStepper needs self.optimizer, so it is built in _march()
        self.trajectory = ParameterTrajectory(particle)
        self.scheme = make_scheme(self.cfg)
        self.controller = make_controller(self.cfg, self.scheme)
        T = particle.temperature
        self.val_grid = validation_grid(self.cfg.evaluation.grid_size).to(self.device) * T
        self.logx0 = float(self.cfg.evolution.logx_min)
        self.logx_max = float(self.cfg.evolution.logx_max)

        self.march_logx = []
        self.eval_x, self.xdependence = [], {}
        # boundary abundance at x0; the n(x)/n(x0) conservation test references it (the elastic
        # collision conserves comoving number exactly, so the excursion is a pure solver-error meter)
        self.n_start = None
        self.e_start = None
        self.boundary = None  # post-pretrain export (mixture.npz), filled by train()
        # not in _march(): the pretrain curves need somewhere to land when the march is empty
        self.telemetry = Telemetry(
            1,
            clock_label=r"$x$ (freeze-out clock)",
            log_clock=True,
            batchsize=self.cfg.training.batchsize,
        )

    def make_closure(self):
        # pretrain may use a smaller batch than the march (training.pretrain_batchsize)
        bs = self.cfg.training.pretrain_batchsize or self.cfg.training.batchsize
        return equilibrium_pretrain_closure(
            self.particles, self.condition0, bs, self.condition_prior
        )

    @torch.no_grad()
    def validate(self, step):
        self.particles.eval()
        particle = self.particles[0]
        particle.set_logx(self.logx0)
        particle.prepare(self.condition0)
        y = self.val_grid
        return self._record_validation(
            step, *self._residual_metrics(particle.live_g(y) - particle.equilibrium_g(y))
        )

    def train(self):
        particle = self.particles[0]
        particle.set_logx(self.logx0)
        particle.use_equilibrium_self_energy = (
            True  # pretrain: self-consistent equilibrium thermal mass
        )
        super().train()  # equilibrium fit at x0 (the boundary condition)
        self._check_pretrain_gate()
        self.trajectory.snapshot(self.logx0)  # after the gate: a gate retry retrains the params
        # the fit, before the march touches it; a species with no gamma mixture (EquilibriumParticle)
        # has nothing to export and the plotter gates on `boundary`
        if hasattr(particle, "export_mixture"):
            self.boundary = particle.export_mixture(
                self.val_grid,
                meta={
                    "exp_name": self.cfg.exp_name,
                    "run_name": self.cfg.run_name,
                    "logx": self.logx0,
                    "seed": self.cfg.seed,
                    # paper/equilibrium.pdf is built from this npz, and paper/README.md's rule is
                    # that every beans-produced npz names the tree it came from
                    "beans_git_sha": git_sha(),
                },
            )
        particle.use_equilibrium_self_energy = False  # march: in-medium lagged occupation
        self._measure_start()  # AFTER the flip: the march's own regime, else n/n0 starts off 1.0
        self._march()  # the march reuses the pretrain optimizer settings unchanged

    def _measure_start(self):
        # conserved references for the march's n(x)/n(x0) and e(x)/e(x0) solver-error meters
        particle = self.particles[0]
        particle.set_logx(self.logx0)
        particle.prepare(self.condition0)
        self.n_start = particle.get_number_density().mean().item()
        self.e_start = particle.get_energy_density().mean().item()

    def _check_pretrain_gate(self):
        # The march preserves the x0 boundary condition, so refuse to march a pretrain that missed
        # equilibrium. Gate on |n/n_eq - 1| at x0.
        def evaluate():
            particle = self.particles[0]
            particle.set_logx(self.logx0)
            particle.prepare(self.condition0)
            n = particle.get_number_density().mean().item()
            n_eq = particle.equilibrium_partner.get_number_density().mean().item()
            desc = (
                f"Pretrain gate at x0: n/n_eq={n / n_eq:.4f} (|rel|={abs(n / n_eq - 1.0):.2%}, "
                f"tol={float(self.cfg.pretrain.gate_tol):.2%})"
            )
            return abs(n / n_eq - 1.0), desc

        enforce_pretrain_gate(
            self,
            evaluate,
            fail_hint="boundary condition did not reach equilibrium; refusing to march a bad "
            "initial condition",
        )

    def _march(self):
        # logx_max == logx_min is the pretrain-only mode paper/equilibrium_runs.sh runs in, and it is
        # the only mode an Adam optimizer is legal in -- build_stepper refuses one outright.
        if self.logx_max <= self.logx0:
            LOGGER.info(f"Skipping march (logx_max={self.logx_max:.3g} <= logx0={self.logx0:.3g})")
            return
        particle = self.particles[0]
        self.stepper = build_stepper(
            self.cfg,
            particle,
            self.bath,
            self.optimizer,
            self.scheme,
            condition0=self.condition0,
            telemetry=self.telemetry,
            ip=0,
        )
        madnis_pretrain(
            self.stepper, self.bath, self.cfg, logx0=self.logx0, condition0=self.condition0
        )

        LOGGER.info(
            f"Marching logx: {self.logx0:.3f} -> {self.logx_max:.3f} "
            f"(integrator={self.cfg.evolution.integrator}, dlogx={self.cfg.evolution.dlogx}, "
            f"step_control={self.cfg.evolution.step_control})"
        )
        tol = float(self.cfg.evolution.pi.tol) if self.cfg.evolution.step_control == "pi" else None
        march = run_march(
            self.stepper,
            self.controller,
            self.trajectory,
            self.cfg.evolution,
            logx0=self.logx0,
            logx_max=self.logx_max,
            condition0=self.condition0,
            telemetry=self.telemetry,
        )
        held = committed = floor_commits = 0
        for logx_new, dlogx, last, slot in march:
            held_slot = slot.held
            extra = None
            # a held slot was rolled back to logx, so evaluating it at logx_new would move the mass
            # and report a WRONG n/e (committed_clock); leave the slot empty, telemetry back-pads
            if not held_slot:
                # evolution curve at the committed step (re-prepare at B=1; run_step left B=G)
                particle.set_logx(logx_new)
                particle.prepare(self.condition0)
                n = particle.get_number_density().mean().item()
                n_eq = particle.equilibrium_partner.get_number_density().mean().item()
                e = particle.get_energy_density().mean().item()
                self.march_logx.append(logx_new)
                self.telemetry.rec("n_over_n0", n / self.n_start)
                self.telemetry.rec("e_over_e0", e / self.e_start)
                self.telemetry.rec("n_over_neq", n / n_eq)  # freeze-out relic (physics result)
                extra = f"n/n_eq={n / n_eq:.3f}"
            self.telemetry.rec("dt", dlogx)
            log_step(
                LOGGER,
                self.telemetry,
                f"logx={logx_new:.3f}",
                last,
                extra=extra,
                tol=tol,
            )
            self.telemetry.end_step(math.exp(committed_clock(logx_new, dlogx, held_slot)))
            if held_slot:
                held += 1
            else:
                committed += 1
                floor_commits += slot.floor
        LOGGER.info(f"Finished marching {committed} committed steps ({held} held)")
        if committed and floor_commits / committed > 0.5:
            LOGGER.warning(
                f"{floor_commits}/{committed} committed steps were FLOOR-COMMITs "
                "(accepted despite err>tol): the march completed by tolerance relaxation, not "
                "convergence -- treat per-species accuracy with care."
            )

    @torch.no_grad()
    def evaluate(self):
        # walk x and build the xdependence feature curves (moments, (T,mu) fit, MC collision breakdown)
        if self.trajectory is None or not self.trajectory.logxs:
            LOGGER.info("No trajectory recorded (training disabled?); nothing to evaluate")
            return
        particle = self.particles[0]
        restore = self.trajectory.restore_nearest
        x_points = self.cfg.evaluation.x_points
        logxs = sorted(math.log(float(x)) for x in x_points) if x_points else self.trajectory.logxs
        Ns, nsamples = self.cfg.training.batchsize, self.cfg.evaluation.nsamples

        self.eval_x = []
        feats = {}
        LOGGER.info("Evaluation walk (x, n, n/n0, n/n_eq, gain/H, loss/H, |C/H|):")
        for logx in logxs:
            restore(logx, self.condition0)
            x = math.exp(logx)
            point = xdependence_point(
                particle, self.val_grid, n_start=self.n_start, e_start=self.e_start
            )
            # re-prepare at B=Ns for the collision (set_logx persists from restore)
            particle.prepare(self.condition0.expand(Ns, -1))
            y_s = broadcast_(particle.sample(1)[0].reshape(-1).detach())  # shared across ranks
            bd = self.bath.get_collision_breakdown(y_s, nsamples, ip=0)
            self.eval_x.append(x)
            for k, v in point.items():
                record_feature(feats, k, v)
            collision_breakdown_features(feats, bd)
            LOGGER.info(
                f"  x={x:.3e}  n={point['n']:.4e}  n/n0={point['n_over_n_start']:6.3f}  "
                f"n/n_eq={point['n_over_n_eq']:6.3f}  gain/H={bd.gain.mean().item():.2e}  "
                f"loss/H={bd.loss.mean().item():.2e}  |C/H|={bd.net.abs().mean().item():.2e}"
            )
        self.xdependence = feats

    @torch.no_grad()
    def _eval_setpoints(self):
        # learned-vs-equilibrium distribution (+ Phi fits) at each x setpoint, keyed by x
        if self.trajectory is None or not self.trajectory.logxs:
            return {}
        restore = self.trajectory.restore_nearest
        z = validation_grid(self.cfg.evaluation.grid_size).to(self.device)
        particle = self.particles[0]
        out = {}
        for logx in setpoint_logxs(self.cfg, self.trajectory):
            restore(logx, self.condition0)
            out[math.exp(logx)] = setpoint_vals(particle, z)
        restore(self.logx0, self.condition0)  # leave the particle at the boundary
        return out

    def plot_training(self):
        self._render_plots(
            dict(
                train_loss=self.train_loss,
                val_loss=self.val_loss,
                train_lr=self.train_lr,
                train_metrics=self.train_metrics,
                march_logx=self.march_logx,
                telemetry=self.telemetry,
                boundary=self.boundary,
                setpoints=self._eval_setpoints(),
                multi=False,
            ),
            "Creating training plots",
        )

    def plot(self):
        self._render_plots(
            dict(
                eval_x=self.eval_x,
                xdependence=self.xdependence,
                multi=False,
            )
        )
