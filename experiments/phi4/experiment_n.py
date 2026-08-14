"""phi4_n freeze-out experiment: N coupled species marched jointly (multi-particle twin of Phi4SingleExperiment)."""

import math
import random

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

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
    log_step,
    madnis_pretrain,
    make_controller,
    make_scheme,
    run_march,
)


class Phi4NExperiment(BaseExperiment):
    _plotter = staticmethod(plotter)
    _MARCH_REF_ATTRS = ("n_start", "e_start")  # per-species lists here

    def init_physics_pre(self):
        # clone cfg.particle0 num_particles times, each with a seeded-Gaussian temperature.
        # Own stream label: NParticles seeds its coupling draws from the same model.seed, and a bare
        # Random(seed) there would hand species i the SAME standardized deviate as coupling pair i --
        # confounding "hot species" with "strongly-coupled species", the axis phi4_n_thermalize measures.
        m = self.cfg.model
        rng = random.Random(f"phi4_n temperature {m.seed}")
        template = self.cfg.particle0
        for ip in range(m.num_particles):
            p = OmegaConf.to_container(template, resolve=True)
            p["is_boson"] = m.is_boson
            p["mass"] = m.mass
            p["mass0"] = m.mass0
            p["dofs"] = m.dofs
            T = m.temperature_mean
            p["temperature"] = max(1e-6, rng.gauss(T, T * m.temperature_std_rel))
            self.cfg.particles.modules.append(OmegaConf.create(p))
            LOGGER.info(f"Generated particle {ip}: T={p['temperature']:.4e}")

    def init_physics_post(self):
        n = len(self.particles)
        self.bath = instantiate(
            self.cfg.bath,
            particles=self.particles,
            madnis=self.cfg.collision.madnis,
        )
        self.rho0 = torch.zeros(1, self.particles[0].num_rho, device=self.device)

        # ODEStepper needs self.optimizer, so it is built in _march()
        self.trajectory = ParameterTrajectory(self.particles, particles=list(self.particles))
        self.scheme = make_scheme(self.cfg)
        self.controller = make_controller(self.cfg, self.scheme)
        self.val_grids = [
            validation_grid(self.cfg.evaluation.grid_size).to(self.device) * p.temperature
            for p in self.particles
        ]
        self.logx0 = float(self.cfg.evolution.logx_min)
        self.logx_max = float(self.cfg.evolution.logx_max)

        self.march_logx = []
        self.n_start = None  # per-species boundary abundance n(x0) for the conservation test
        self.e_start = None  # per-species boundary energy density e(x0) for the total-energy test
        self.telemetry = None  # Telemetry collector, built once _march() runs
        self.eval_x = []
        self.xdependence = [{} for _ in range(n)]

    def make_closure(self):
        # pretrain may use a smaller batch than the march (training.pretrain_batchsize)
        bs = self.cfg.training.pretrain_batchsize or self.cfg.training.batchsize
        return equilibrium_pretrain_closure(self.particles, self.rho0, bs)

    @torch.no_grad()
    def validate(self, step):
        self.particles.eval()
        residuals = []
        for ip, p in enumerate(self.particles):
            p.set_logx(self.logx0)
            p.prepare(self.rho0)
            y = self.val_grids[ip]
            # g_measure units (g_weight == y^2 at p=1) to match p.equilibrium_g under eta/energy.
            pred = p.g_weight(y) * p.get_f(y.unsqueeze(0)).squeeze(0)
            residuals.append(pred - p.equilibrium_g(y))
        return self._record_validation(step, *self._residual_metrics(*residuals))

    def train(self):
        for p in self.particles:
            p.set_logx(self.logx0)
            p.use_equilibrium_self_energy = (
                True  # pretrain: self-consistent equilibrium thermal mass
            )
        super().train()  # equilibrium fit at x0 (the boundary condition), all species
        self._check_pretrain_gate()
        self.trajectory.snapshot(self.logx0)  # after the gate: a gate retry retrains the params
        for p in self.particles:
            p.use_equilibrium_self_energy = False  # march: in-medium lagged occupation
        self._measure_start()  # AFTER the flip: the march's own regime, else n/n0 starts off 1.0
        self._march()

    def _measure_start(self):
        # per-species conserved references for the march's n(x)/n(x0) and total-energy meters
        self.n_start, self.e_start = [], []
        for p in self.particles:
            p.set_logx(self.logx0)
            p.prepare(self.rho0)
            self.n_start.append(p.get_number_density().mean().item())
            self.e_start.append(p.get_energy_density().mean().item())

    def _check_pretrain_gate(self):
        # refuse to march if any species missed equilibrium at x0; gate on max_ip |n/n_eq - 1|
        def evaluate():
            rels = []
            for p in self.particles:
                p.set_logx(self.logx0)
                p.prepare(self.rho0)
                n = p.get_number_density().mean().item()
                n_eq = p.equilibrium_partner.get_number_density().mean().item()
                rels.append(abs(n / n_eq - 1.0))
            desc = (
                f"Pretrain gate at x0: max|n/n_eq-1|={max(rels):.2%} over "
                f"{len(self.particles)} species (per-species {[f'{r:.2%}' for r in rels]}, "
                f"tol={float(self.cfg.pretrain.gate_tol):.2%})"
            )
            return max(rels), desc

        enforce_pretrain_gate(
            self,
            evaluate,
            fail_hint="a boundary condition did not reach equilibrium; refusing to march a bad "
            "initial condition",
        )

    def _march(self):
        # the stepper evolves ALL species jointly (ip=None)
        self.telemetry = Telemetry(
            len(self.particles),
            clock_label=r"$x$ (freeze-out clock)",
            log_clock=True,
            batchsize=self.cfg.training.batchsize,
        )
        self.stepper = build_stepper(
            self.cfg,
            self.particles,
            self.bath,
            self.optimizer,
            self.scheme,
            rho0=self.rho0,
            telemetry=self.telemetry,
        )
        madnis_pretrain(self.stepper, self.bath, self.cfg, logx0=self.logx0, rho0=self.rho0)

        LOGGER.info(
            f"Marching logx: {self.logx0:.3f} -> {self.logx_max:.3f} "
            f"({len(self.particles)} species, integrator={self.cfg.evolution.integrator}, "
            f"dlogx={self.cfg.evolution.dlogx}, step_control={self.cfg.evolution.step_control})"
        )
        tol = float(self.cfg.evolution.pi.tol) if self.cfg.evolution.step_control == "pi" else None
        march = run_march(
            self.stepper,
            self.controller,
            self.trajectory,
            self.cfg.evolution,
            logx0=self.logx0,
            logx_max=self.logx_max,
            rho0=self.rho0,
            telemetry=self.telemetry,
        )
        held = committed = floor_commits = 0
        for logx_new, dlogx, last, slot in march:
            held_slot = slot.held
            extra = None
            # a held slot was rolled back to logx, so evaluating it at logx_new would move the mass
            # and report WRONG n/e (committed_clock); leave the slot empty, telemetry back-pads
            if not held_slot:
                # per-species evolution curve at the committed step (re-prepare at B=1; run_step
                # left B=Ns)
                for p in self.particles:
                    p.set_logx(logx_new)
                    p.prepare(self.rho0)
                self.march_logx.append(logx_new)
                ratios, cons, ns, es = [], [], [], []
                for ip, p in enumerate(self.particles):
                    n = p.get_number_density().mean().item()
                    n_eq = p.equilibrium_partner.get_number_density().mean().item()
                    ratios.append(n / n_eq)
                    cons.append(n / self.n_start[ip])
                    ns.append(n)
                    es.append(p.get_energy_density().mean().item())
                # aggregate conservation: species-changing processes ("all") only conserve the TOTAL
                # number/energy, so per-species n/n0 is a meter for self/elastic only.
                self.telemetry.rec("n_over_n0", sum(ns) / sum(self.n_start))
                self.telemetry.rec("e_over_e0", sum(es) / sum(self.e_start))
                self.telemetry.rec_species("n_over_n0_species", cons)
                self.telemetry.rec_species("n_over_neq_species", ratios)  # per-species relic
                cons_s = " ".join(f"{c:.5f}" for c in cons)
                ratios_s = " ".join(f"{r:.5f}" for r in ratios)
                extra = f"n/n0=[{cons_s}] n/n_eq=[{ratios_s}]"
            self.telemetry.rec("dt", dlogx)
            log_step(LOGGER, self.telemetry, f"logx={logx_new:.3f}", last, extra=extra, tol=tol)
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
        # walk x and build the per-species xdependence feature curves (moments, (T,mu) fit, MC collision)
        if self.trajectory is None or not self.trajectory.logxs:
            LOGGER.info("No trajectory recorded (training disabled?); nothing to evaluate")
            return
        n = len(self.particles)
        restore = self.trajectory.restore_nearest
        x_points = self.cfg.evaluation.x_points
        logxs = sorted(math.log(float(x)) for x in x_points) if x_points else self.trajectory.logxs
        Ns, nsamples = self.cfg.training.batchsize, self.cfg.evaluation.nsamples

        self.eval_x = []
        feats = [{} for _ in range(n)]
        LOGGER.info("Evaluation walk (x; per-species n, n_eq, n/n_eq, gain/H, loss/H, |C/H|):")
        for logx in logxs:
            restore(logx, self.rho0)
            x = math.exp(logx)
            points = [
                xdependence_point(
                    p, self.val_grids[ip], n_start=self.n_start[ip], e_start=self.e_start[ip]
                )
                for ip, p in enumerate(self.particles)
            ]
            # re-prepare ALL species at B=Ns for the coupled collision (set_logx persists from restore)
            for p in self.particles:
                p.prepare(self.rho0.expand(Ns, -1))
            self.eval_x.append(x)
            parts = []
            for ip, p in enumerate(self.particles):
                y_s = broadcast_(p.sample(1)[0].reshape(-1).detach())  # shared across ranks
                bd, per = self.bath.get_collision_breakdown(y_s, nsamples, ip=ip, by_process=True)
                for k, v in points[ip].items():
                    record_feature(feats[ip], k, v)
                # per-process contribution pages only when there is something to split
                # (processes=all attaches several terms per species; processes=self just one)
                collision_breakdown_features(
                    feats[ip], bd, per_process=per if len(per) > 1 else None
                )
                parts.append(
                    f"p{ip}: n/n_eq={points[ip]['n_over_n_eq']:.3f} |C/H|={bd.net.abs().mean().item():.2e}"
                )
            LOGGER.info(f"  x={x:.3e}  " + "  ".join(parts))
        self.xdependence = feats

    @torch.no_grad()
    def _eval_setpoints(self):
        # per-species learned-vs-equilibrium distribution (+ Phi fit) at each setpoint, keyed x -> {ip -> vals}
        if self.trajectory is None or not self.trajectory.logxs:
            return {}
        restore = self.trajectory.restore_nearest
        z = validation_grid(self.cfg.evaluation.grid_size).to(self.device)
        out = {}
        for logx in setpoint_logxs(self.cfg, self.trajectory):
            restore(logx, self.rho0)
            out[math.exp(logx)] = {ip: setpoint_vals(p, z) for ip, p in enumerate(self.particles)}
        restore(self.logx0, self.rho0)  # leave the species at the boundary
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
                setpoints=self._eval_setpoints(),
                multi=True,
            ),
            "Creating training plots",
        )

    def plot(self):
        m = self.cfg.model
        n = len(self.particles)
        self._render_plots(
            dict(
                eval_x=self.eval_x,
                xdependence=self.xdependence,
                # thermalization-rate check: per-species boundary T0, plus a conjectured decay rate
                # (overlaid against the empirical fit for comparison, not assumed correct).
                # Gamma/H at x=1: Gamma/H grows LINEARLY in x (get_hubble's mP_eff = mP*x/mass0), so
                # int (Gamma/H) dlogx = rate*(x - x0) -- the linear-in-x exponent plots.py fits.
                t0_species=[p.temperature for p in self.particles],
                thermalize_rate_theory=math.sqrt(n)
                * m.coupling_mean**2
                * m.mP
                / (m.mass0 * m.temperature_mean),
                multi=True,
            )
        )
