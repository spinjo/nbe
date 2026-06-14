"""phi4 freeze-out experiment: pretrain equilibrium y^2*f at x0, then march in logx via ODEStepper."""

import math
import os

import torch
from hydra.utils import instantiate

from beans.ode import AdaptiveStep, EulerTarget, FixedStep, ODEStepper, ParameterTrajectory
from beans.pretrain import equilibrium_pretrain_closure
from experiments.base_experiment import BaseExperiment
from experiments.detbal.plots import get_z_test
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


class Phi4SingleExperiment(BaseExperiment):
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
        self.bath = instantiate(self.cfg.bath, particles=self.particles, use_gpu=self.cfg.gpus != 0)
        self.rho0 = torch.zeros(1, particle.num_rho, device=self.device)

        # ODEStepper needs self.optimizer, so it is built in _march()
        self.trajectory = ParameterTrajectory(particle)
        self.target_builder = self._make_target_builder()
        self.controller = self._make_controller()
        T = particle.temperature
        self.val_grid = get_z_test(self.cfg.evaluation.grid_size).to(self.device) * T
        self.logx0 = self._resolve_logx0()
        self.logx_max = float(self.cfg.evolution.logx_max)

        self.march_logx, self.march_val, self.march_iters = [], [], []
        self.march_converged, self.march_n, self.march_n_eq = [], [], []
        self.march_history = []
        self.eval_x, self.xdependence = [], {}

    def _resolve_logx0(self):
        # Pick logx0 so the boundary relativisticness m(x0)/T = exp(logx0)*mass/(mass0*T) <= mT0_target.
        # Massless (m/T=0) or null target -> literal logx0.
        ev, m = self.cfg.evolution, self.cfg.model
        mT0 = ev.get("mT0_target", None)
        if mT0 is None or float(m.mass) == 0.0:
            return float(ev.logx0)
        logx0 = math.log(float(mT0) * float(m.mass0) * float(m.temperature) / float(m.mass))
        LOGGER.info(
            f"Resolved logx0={logx0:.3f} from mT0_target={float(mT0):.1e} "
            f"(mass={float(m.mass)}, mass0={float(m.mass0)}, T={float(m.temperature)})"
        )
        return logx0

    def _make_target_builder(self):
        integrator = self.cfg.evolution.integrator
        if integrator == "euler":
            return EulerTarget()
        raise NotImplementedError(f"integrator {integrator!r} not implemented (Euler only)")

    def _make_controller(self):
        ev = self.cfg.evolution
        if ev.step_control == "fixed":
            return FixedStep(ev.dlogx)
        if ev.step_control == "adaptive":
            return AdaptiveStep(
                ev.dlogx,
                dlogx_min=ev.dlogx_min,
                dlogx_max=ev.dlogx_max,
                shrink=ev.shrink,
                grow=ev.grow,
                grow_below=self.cfg.picard.max_iters // 2,
            )
        raise NotImplementedError(f"step_control {ev.step_control!r} not implemented")

    def make_closure(self):
        return equilibrium_pretrain_closure(self.particles, self.rho0, self.cfg.training.batchsize)

    @torch.no_grad()
    def validate(self, step):
        self.particles.eval()
        particle = self.particles[0]
        particle.set_logx(self.logx0)
        particle.prepare(self.rho0)
        y = self.val_grid
        pred = y**2 * particle.get_f(y.unsqueeze(0)).squeeze(0)
        val_loss = 0.5 * ((pred - particle.equilibrium_y2f(y)) ** 2).sum().item()
        self.val_loss.append(val_loss)
        self.val_metrics["step"].append(step)
        return val_loss

    def train(self):
        particle = self.particles[0]
        particle.set_logx(self.logx0)
        super().train()  # equilibrium fit at x0 (the boundary condition)
        self.trajectory.snapshot(self.logx0)
        self._check_pretrain_gate()
        self._march()

    def _check_pretrain_gate(self):
        # The march preserves the x0 boundary condition, so refuse to march a pretrain that missed
        # equilibrium. Gate on |n/n_eq - 1| at x0.
        particle = self.particles[0]
        particle.set_logx(self.logx0)
        particle.prepare(self.rho0)
        n = particle.get_number_density().mean().item()
        n_eq = particle.equilibrium_partner.get_number_density().mean().item()
        rel = abs(n / n_eq - 1.0)
        self.pretrain_gate_rel = rel
        self.pretrain_gate_passed = rel < float(self.cfg.pretrain.gate_tol)
        msg = (
            f"Pretrain gate at x0: n/n_eq={n / n_eq:.4f} (|rel|={rel:.2%}, "
            f"tol={float(self.cfg.pretrain.gate_tol):.2%}) -> "
            f"{'PASS' if self.pretrain_gate_passed else 'FAIL'}"
        )
        if self.pretrain_gate_passed:
            LOGGER.info(msg)
        elif self.cfg.pretrain.gate_strict:
            raise RuntimeError(
                msg + " -- boundary condition did not reach equilibrium; refusing to march a bad "
                "initial condition (set pretrain.gate_strict=false to march anyway)."
            )
        else:
            LOGGER.warning(msg + " -- marching anyway (pretrain.gate_strict=false)")

    def _march(self):
        particle = self.particles[0]
        self.stepper = ODEStepper(
            particle,
            self.bath,
            self.optimizer,
            self.target_builder,
            rho0=self.rho0,
            batchsize=self.cfg.training.batchsize,
            nsamples=self.cfg.collision.nsamples,
            max_iters=self.cfg.picard.max_iters,
            patience=self.cfg.picard.patience,
            tol=self.cfg.picard.tol,
            weighting=self.cfg.collision.weighting,
            weight_rel_floor=self.cfg.collision.weight_rel_floor,
            chi2_tol=self.cfg.picard.chi2_tol,
            ip=0,
        )

        LOGGER.info(
            f"Marching logx: {self.logx0:.3f} -> {self.logx_max:.3f} "
            f"(dlogx={self.cfg.evolution.dlogx}, step_control={self.cfg.evolution.step_control})"
        )
        # adaptive: a non-converged step is rolled back and re-run at a shrunk dlogx (fixed always commits)
        ev = self.cfg.evolution
        retry = ev.step_control == "adaptive"
        max_retries, dlogx_min = (int(ev.max_retries), float(ev.dlogx_min)) if retry else (0, 0.0)

        logx, last = self.logx0, None
        while logx < self.logx_max - 1e-12:
            dlogx = self.controller.next_dlogx(last)
            attempt = 0
            while True:
                logx_new = min(logx + dlogx, self.logx_max)
                last = self.stepper.run_step(logx, logx_new)
                if last["converged"] or attempt >= max_retries or dlogx <= dlogx_min * (1 + 1e-9):
                    break
                self.trajectory.restore_nearest(logx, self.rho0)
                dlogx = max(dlogx * float(ev.shrink), dlogx_min)
                self.controller.dlogx = dlogx
                attempt += 1
                LOGGER.info(
                    f"  retry {attempt}/{max_retries} at dlogx={dlogx:.3g} (Picard did not converge)"
                )
            self.trajectory.snapshot(logx_new)

            # evolution curve at the committed step (re-prepare at B=1; run_step left B=G)
            particle.set_logx(logx_new)
            particle.prepare(self.rho0)
            n = particle.get_number_density().mean().item()
            n_eq = particle.equilibrium_partner.get_number_density().mean().item()
            self.march_logx.append(logx_new)
            self.march_val.append(last["val"])
            self.march_iters.append(last["iters"])
            self.march_converged.append(last["converged"])
            self.march_history.append(last.get("history", []))
            self.march_n.append(n)
            self.march_n_eq.append(n_eq)
            msg = (
                f"logx={logx_new:.3f} (x={math.exp(logx_new):.3e}): {last['iters']} Picard iters, "
                f"redchi2={last['val']:.2f}, n={n:.3e} (n_eq={n_eq:.3e})"
            )
            if last["converged"]:
                LOGGER.info(msg)
            else:
                LOGGER.warning(msg + " -- Picard did NOT converge (dlogx too large?)")
            logx = logx_new
        LOGGER.info(f"Finished marching {len(self.march_logx)} steps")

    def _init_metrics(self):
        from beans.natgrad import NaturalGradientOptimizer

        if self.cfg.training.mode == "natgrad":
            train_keys = ["step_scale", *NaturalGradientOptimizer.DIAGNOSTIC_KEYS]
        else:
            train_keys = []
        return {k: [] for k in train_keys}

    @torch.no_grad()
    def evaluate(self):
        # walk x and build the xdependence feature curves (moments, (T,mu) fit, MC collision breakdown)
        if not getattr(self, "trajectory", None) or not self.trajectory.logxs:
            LOGGER.info("No trajectory recorded (training disabled?); nothing to evaluate")
            return
        particle = self.particles[0]
        restore = restore_fn(self.cfg, self.trajectory)
        x_points = self.cfg.evaluation.x_points
        logxs = sorted(math.log(float(x)) for x in x_points) if x_points else self.trajectory.logxs
        Ns, nsamples = self.cfg.training.batchsize, self.cfg.evaluation.nsamples

        self.eval_x = []
        feats = {}
        LOGGER.info("Evaluation walk (x, n, n_eq, n/n_eq, gain/H, loss/H, |C/H|):")
        for logx in logxs:
            restore(logx, self.rho0)
            x = math.exp(logx)
            point = xdependence_point(particle, self.val_grid)
            # re-prepare at B=Ns for the collision (set_logx persists from restore)
            particle.prepare(self.rho0.expand(Ns, -1))
            y_s = particle.sample(1)[0].reshape(-1).detach()
            bd = self.bath.get_collision_breakdown(y_s, nsamples, ip=0)
            self.eval_x.append(x)
            for k, v in point.items():
                record_feature(feats, k, v)
            collision_breakdown_features(feats, bd)
            LOGGER.info(
                f"  x={x:.3e}  n={point['n']:.4e}  n_eq={point['n_eq']:.4e}  "
                f"n/n_eq={point['n_over_n_eq']:6.3f}  gain/H={bd.gain.mean().item():.2e}  "
                f"loss/H={bd.loss.mean().item():.2e}  |C/H|={bd.net.abs().mean().item():.2e}"
            )
        self.xdependence = feats

    @torch.no_grad()
    def _eval_setpoints(self):
        # learned-vs-equilibrium distribution (+ Phi fits) at each x setpoint, keyed by x
        if not getattr(self, "trajectory", None) or not self.trajectory.logxs:
            return {}
        restore = restore_fn(self.cfg, self.trajectory)
        z = get_z_test(self.cfg.evaluation.grid_size).to(self.device)
        particle = self.particles[0]
        out = {}
        for logx in setpoint_logxs(self.cfg, self.trajectory):
            restore(logx, self.rho0)
            out[math.exp(logx)] = setpoint_vals(particle, z)
        restore(self.logx0, self.rho0)  # leave the particle at the boundary
        return out

    def plot(self):
        plot_path = os.path.join(self.cfg.run_dir, f"plots_{self.cfg.run_idx}")
        os.makedirs(plot_path, exist_ok=True)
        LOGGER.info(f"Creating plots in {plot_path}")
        plot_dict = dict(
            train_loss=self.train_loss,
            val_loss=self.val_loss,
            train_lr=self.train_lr,
            train_metrics=self.train_metrics,
            march_logx=self.march_logx,
            march_history=self.march_history,
            setpoints=self._eval_setpoints(),
            eval_x=self.eval_x,
            xdependence=self.xdependence,
            multi=False,
        )
        plotter(self.cfg, plot_path, plot_dict)
