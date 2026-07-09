"""phi4_n freeze-out experiment: N coupled species marched jointly (multi-particle twin of Phi4SingleExperiment)."""

import math
import os
import random

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from beans.ode import ParameterTrajectory
from beans.ode.monitor import ConservationMonitor
from beans.pretrain import equilibrium_pretrain_closure
from experiments.base_experiment import BaseExperiment
from experiments.detbal.plots import get_z_test
from experiments.distributed import broadcast_
from experiments.logger import LOGGER
from experiments.phi4.eval_utils import (
    collision_breakdown_features,
    record_feature,
    restore_fn,
    setpoint_logxs,
    setpoint_vals,
    xdependence_point,
)
from experiments.phi4.plots import plotter
from experiments.utils import build_stepper, make_controller, make_scheme, run_march


class Phi4NExperiment(BaseExperiment):
    def init_physics_pre(self):
        # clone cfg.particle0 num_particles times, each with a seeded-Gaussian temperature
        m = self.cfg.model
        rng = random.Random(m.seed)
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
        self.bath = instantiate(self.cfg.bath, particles=self.particles, use_gpu=self.cfg.gpus != 0)
        self.rho0 = torch.zeros(1, self.particles[0].num_rho, device=self.device)

        # ODEStepper needs self.optimizer, so it is built in _march()
        self.trajectory = ParameterTrajectory(self.particles, particles=list(self.particles))
        self.scheme = make_scheme(self.cfg)
        self.controller = make_controller(self.cfg, self.scheme)
        self.val_grids = [
            get_z_test(self.cfg.evaluation.grid_size).to(self.device) * p.temperature
            for p in self.particles
        ]
        self.logx0 = float(self.cfg.evolution.logx_min)
        self.logx_max = float(self.cfg.evolution.logx_max)

        self.march_logx = []
        self.march_history = []  # per-Picard-iteration records (iteration-wise stepping plots)
        self.march_steps = [[] for _ in range(n)]  # per-species scalar-summary records (step-wise plots)
        self.march_totals = []  # aggregate (summed-over-species) conservation records (step-wise plot)
        self.n_start = None  # per-species boundary abundance n(x0) for the conservation test
        self.e_start = None  # per-species boundary energy density e(x0) for the total-energy test
        self.monitor = None  # ConservationMonitor once _march() runs, when telemetry.enabled
        self.eval_x = []
        self.xdependence = [{} for _ in range(n)]

    def make_closure(self):
        return equilibrium_pretrain_closure(self.particles, self.rho0, self.cfg.training.batchsize)

    @torch.no_grad()
    def validate(self, step):
        self.particles.eval()
        val_loss = 0.0
        for ip, p in enumerate(self.particles):
            p.set_logx(self.logx0)
            p.prepare(self.rho0)
            y = self.val_grids[ip]
            pred = y**2 * p.get_f(y.unsqueeze(0)).squeeze(0)
            val_loss += 0.5 * ((pred - p.equilibrium_y2f(y)) ** 2).sum().item()
        self.val_loss.append(val_loss)
        self.val_metrics["step"].append(step)
        return val_loss

    def train(self):
        for p in self.particles:
            p.set_logx(self.logx0)
            p.use_equilibrium_self_energy = (
                True  # pretrain: self-consistent equilibrium thermal mass
            )
        super().train()  # equilibrium fit at x0 (the boundary condition), all species
        self.trajectory.snapshot(self.logx0)
        self._check_pretrain_gate()
        for p in self.particles:
            p.use_equilibrium_self_energy = False  # march: in-medium lagged occupation
        self._march()

    def _check_pretrain_gate(self):
        # refuse to march if any species missed equilibrium at x0; gate on max_ip |n/n_eq - 1|
        rels = []
        self.n_start = []  # per-species boundary abundance for the conservation test n(x)/n(x0)
        self.e_start = []  # per-species boundary energy density for the total-energy test
        for p in self.particles:
            p.set_logx(self.logx0)
            p.prepare(self.rho0)
            n = p.get_number_density().mean().item()
            n_eq = p.equilibrium_partner.get_number_density().mean().item()
            self.n_start.append(n)
            self.e_start.append(p.get_energy_density().mean().item())
            rels.append(abs(n / n_eq - 1.0))
        rel = max(rels)
        self.pretrain_gate_rel = rel
        self.pretrain_gate_passed = rel < float(self.cfg.pretrain.gate_tol)
        msg = (
            f"Pretrain gate at x0: max|n/n_eq-1|={rel:.2%} over {len(self.particles)} species "
            f"(per-species {[f'{r:.2%}' for r in rels]}, tol={float(self.cfg.pretrain.gate_tol):.2%}) "
            f"-> {'PASS' if self.pretrain_gate_passed else 'FAIL'}"
        )
        if self.pretrain_gate_passed:
            LOGGER.info(msg)
        elif self.cfg.pretrain.gate_strict:
            raise RuntimeError(
                msg + " -- a boundary condition did not reach equilibrium; refusing to march a bad "
                "initial condition (set pretrain.gate_strict=false to march anyway)."
            )
        else:
            LOGGER.warning(msg + " -- marching anyway (pretrain.gate_strict=false)")

    def _march(self):
        # the stepper evolves ALL species jointly (ip=None)
        self.stepper = build_stepper(
            self.cfg, self.particles, self.bath, self.optimizer, self.scheme, rho0=self.rho0
        )

        LOGGER.info(
            f"Marching logx: {self.logx0:.3f} -> {self.logx_max:.3f} "
            f"({len(self.particles)} species, integrator={self.cfg.evolution.integrator}, "
            f"dlogx={self.cfg.evolution.dlogx}, step_control={self.cfg.evolution.step_control})"
        )
        march = run_march(
            self.stepper,
            self.controller,
            self.trajectory,
            self.cfg.evolution,
            logx0=self.logx0,
            logx_max=self.logx_max,
            rho0=self.rho0,
        )
        tel = self.cfg.get("telemetry", {})
        monitor = (
            ConservationMonitor(LOGGER, log_stride=tel.get("log_stride", 0))
            if tel.get("enabled", False)
            else None
        )
        self.monitor = monitor
        for logx_new, dlogx, last, retries in march:
            # per-species evolution curve at the committed step (re-prepare at B=1; run_step left B=Ns)
            for p in self.particles:
                p.set_logx(logx_new)
                p.prepare(self.rho0)
            self.march_logx.append(logx_new)
            self.march_history.append(last.get("history", []))

            ratios, cons, ns, es = [], [], [], []
            for ip, p in enumerate(self.particles):
                n = p.get_number_density().mean().item()
                n_eq = p.equilibrium_partner.get_number_density().mean().item()
                ratios.append(n / n_eq)
                cons.append(n / self.n_start[ip])
                ns.append(n)
                es.append(p.get_energy_density().mean().item())
                self.march_steps[ip].append(
                    {
                        "x": math.exp(logx_new),
                        "iters": last["iters"],
                        "retries": retries,
                        "dlogx": dlogx,
                        "mse": last["mse"],
                        "err2": last.get("err2"),
                        "cfl": last.get("cfl"),
                        "redchi2": last["val"],
                        "snr": last.get("snr"),
                        "n_over_n0": cons[-1],
                        "n_over_neq": ratios[-1],  # the freeze-out relic (physics result)
                        # _eta_telemetry is computed for particles[0] only; attach to species 0
                        # so it isn't misread as per-species data
                        "eta_diag": last.get("eta_diag") if ip == 0 else None,
                    }
                )
            # aggregate conservation: species-changing processes ("all") only conserve the TOTAL
            # number/energy, so per-species n/n0 is a meter for self/elastic only
            self.march_totals.append(
                {
                    "x": math.exp(logx_new),
                    "n_total_over_n0": sum(ns) / sum(self.n_start),
                    "e_total_over_e0": sum(es) / sum(self.e_start),
                }
            )

            cfl = f", cfl={last['cfl']:.1%}" if last.get("cfl") is not None else ""
            ed = last.get("eta_diag")
            beta = f", dbeta={ed['dbeta']:+.2e}" if ed is not None and ed.get("dbeta") else ""
            eta = (
                f", dcorr={ed['dcorr']:+.2e}{beta}, res_frac={ed['res_frac']:+.2f}, "
                f"res_n={ed['res_n']:+.1e}, res_E={ed['res_E']:+.1e}"
                if ed is not None
                else ""
            )
            ratios_s = " ".join(f"{r:.3f}" for r in ratios)
            cons_s = " ".join(f"{c:.3f}" for c in cons)
            msg = (
                f"logx={logx_new:.3f}: {last['iters']} iters [{last['flag']}], "
                f"n/n0=[{cons_s}], n/n_eq=[{ratios_s}]{cfl}, mse={last['mse']:.3g}{eta}"
            )
            if last["converged"]:
                LOGGER.info(msg)
            elif last.get("rolled_back"):
                LOGGER.warning(
                    msg + " -- step HELD (Picard non-contractive; rolled back to last good state)"
                )
            else:
                LOGGER.info(msg + " -- committed at dlogx floor (err2 > tol)")
            if monitor is not None:  # every committed step (run_march yields only commits)
                monitor.update(last.get("telemetry"))
        LOGGER.info(f"Finished marching {len(self.march_logx)} steps")
        if monitor is not None:
            monitor.summary()

    def _init_metrics(self):
        from beans.natgrad import NaturalGradientOptimizer

        if self.cfg.training.mode == "natgrad":
            available = {"step_scale", *NaturalGradientOptimizer.DIAGNOSTIC_KEYS}
            # pretraining.pdf page order: descent health, step length, solver conditioning, niche last
            order = [
                "step_scale",
                "metric_norm_sq",
                "sigma_max",
                "sigma_min",
                "rank",
                "n_truncated",
                "scale",
                "cap_active",
            ]
            train_keys = [k for k in order if k in available]
            train_keys += [k for k in available if k not in order]  # any new key falls through last
        else:
            train_keys = []
        return {k: [] for k in train_keys}

    @torch.no_grad()
    def evaluate(self):
        # walk x and build the per-species xdependence feature curves (moments, (T,mu) fit, MC collision)
        if not getattr(self, "trajectory", None) or not self.trajectory.logxs:
            LOGGER.info("No trajectory recorded (training disabled?); nothing to evaluate")
            return
        n = len(self.particles)
        restore = restore_fn(self.cfg, self.trajectory)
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
                xdependence_point(p, self.val_grids[ip], n_start=self.n_start[ip])
                for ip, p in enumerate(self.particles)
            ]
            # re-prepare ALL species at B=Ns for the coupled collision (set_logx persists from restore)
            for p in self.particles:
                p.prepare(self.rho0.expand(Ns, -1))
            self.eval_x.append(x)
            parts = []
            for ip, p in enumerate(self.particles):
                y_s = broadcast_(p.sample(1)[0].reshape(-1).detach())  # shared across ranks
                bd = self.bath.get_collision_breakdown(y_s, nsamples, ip=ip)
                for k, v in points[ip].items():
                    record_feature(feats[ip], k, v)
                collision_breakdown_features(feats[ip], bd)
                parts.append(
                    f"p{ip}: n/n_eq={points[ip]['n_over_n_eq']:.3f} |C/H|={bd.net.abs().mean().item():.2e}"
                )
            LOGGER.info(f"  x={x:.3e}  " + "  ".join(parts))
        self.xdependence = feats

    @torch.no_grad()
    def _eval_setpoints(self):
        # per-species learned-vs-equilibrium distribution (+ Phi fit) at each setpoint, keyed x -> {ip -> vals}
        if not getattr(self, "trajectory", None) or not self.trajectory.logxs:
            return {}
        restore = restore_fn(self.cfg, self.trajectory)
        z = get_z_test(self.cfg.evaluation.grid_size).to(self.device)
        out = {}
        for logx in setpoint_logxs(self.cfg, self.trajectory):
            restore(logx, self.rho0)
            out[math.exp(logx)] = {ip: setpoint_vals(p, z) for ip, p in enumerate(self.particles)}
        restore(self.logx0, self.rho0)  # leave the species at the boundary
        return out

    def plot(self):
        plot_path = os.path.join(self.cfg.run_dir, f"plots_{self.cfg.run_idx}")
        os.makedirs(plot_path, exist_ok=True)
        LOGGER.info(f"Creating plots in {plot_path}")
        m = self.cfg.model
        n = len(self.particles)
        plot_dict = dict(
            train_loss=self.train_loss,
            val_loss=self.val_loss,
            train_lr=self.train_lr,
            train_metrics=self.train_metrics,
            march_logx=self.march_logx,
            march_history=self.march_history,
            march_steps=self.march_steps,
            march_totals=self.march_totals,
            setpoints=self._eval_setpoints(),
            eval_x=self.eval_x,
            xdependence=self.xdependence,
            # thermalization-rate check: per-species boundary T0, plus a conjectured decay rate
            # (overlaid against the empirical fit for comparison, not assumed correct)
            t0_species=[p.temperature for p in self.particles],
            thermalize_rate_theory=math.sqrt(n) * m.coupling_mean**2 * m.mP / m.temperature_mean,
            multi=True,
        )
        plotter(self.cfg, plot_path, plot_dict)
