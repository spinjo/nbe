"""Neff freeze-out: a learned neutrino marched in logx, coupled to a fixed-T equilibrium electron."""

import math
import os

import torch
from hydra.utils import instantiate

from beans.ode import AdaptiveStep, EulerTarget, FixedStep, ODEStepper, ParameterTrajectory
from beans.pretrain import equilibrium_pretrain_closure
from experiments.base_experiment import BaseExperiment
from experiments.detbal.plots import get_z_test
from experiments.logger import LOGGER
from experiments.neff.plots import plotter


class NeffNoMixingExperiment(BaseExperiment):
    def init_physics_pre(self):
        m = self.cfg.model
        nu = self.cfg.particles.modules[0]
        nu.is_boson = m.neutrino.is_boson
        nu.mass = m.neutrino.mass
        nu.mass0 = m.neutrino.mass0
        nu.dofs = m.neutrino.dofs
        nu.temperature = m.neutrino.temperature

        e = self.cfg.electron_particle
        e.is_boson = m.electron.is_boson
        e.mass = m.electron.mass
        e.mass0 = m.electron.mass0
        e.dofs = m.electron.dofs
        e.temperature = m.electron.temperature

    def init_physics_post(self):
        neutrino = self.particles[0]
        # equilibrium plasma partner: in the bath (photon Hubble + e-nu collision) but NOT self.particles
        self.electron = instantiate(self.cfg.electron_particle).to(self.device, dtype=self.dtype)
        self.neutrino_ip = 1  # neutrino's index in the bath's [electron, neutrino] list
        bath_particles = torch.nn.ModuleList([self.electron, neutrino])
        self.bath = instantiate(self.cfg.bath, particles=bath_particles, use_gpu=self.cfg.gpus != 0)
        self.rho0 = torch.zeros(1, neutrino.num_rho, device=self.device)

        # ODEStepper needs self.optimizer -> built in _march()
        self.trajectory = ParameterTrajectory(neutrino)
        self.target_builder = self._make_target_builder()
        self.controller = self._make_controller()
        T = neutrino.temperature
        self.val_grid = get_z_test(self.cfg.evaluation.grid_size).to(self.device) * T
        self.logx0 = float(self.cfg.evolution.logx0)
        self.logx_max = float(self.cfg.evolution.logx_max)

        self.march_logx, self.march_val, self.march_iters = [], [], []
        self.march_converged, self.march_n, self.march_n_eq = [], [], []
        self.eval_x, self.eval_n, self.eval_n_eq = [], [], []
        self.eval_coll, self.eval_coll_std = [], []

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
        neutrino = self.particles[0]
        neutrino.set_logx(self.logx0)
        self.electron.set_logx(self.logx0)
        super().train()  # equilibrium fit at x0 (the boundary condition)
        self.trajectory.snapshot(self.logx0)
        self._check_pretrain_gate()
        self._march()

    def _check_pretrain_gate(self):
        # the march preserves the x0 boundary condition; gate on |n/n_eq - 1| at x0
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
        neutrino = self.particles[0]
        # stepper marches the neutrino (ip=1) and prepares the electron alongside it each step
        self.stepper = ODEStepper(
            neutrino,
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
            ip=self.neutrino_ip,
        )

        LOGGER.info(
            f"Marching logx: {self.logx0:.3f} -> {self.logx_max:.3f} "
            f"(dlogx={self.cfg.evolution.dlogx}, step_control={self.cfg.evolution.step_control})"
        )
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
                # roll back to logx_minus and retry with a smaller step
                self.trajectory.restore_nearest(logx, self.rho0)
                dlogx = max(dlogx * float(ev.shrink), dlogx_min)
                self.controller.dlogx = dlogx
                attempt += 1
                LOGGER.info(
                    f"  retry {attempt}/{max_retries} at dlogx={dlogx:.3g} (Picard did not converge)"
                )
            self.trajectory.snapshot(logx_new)

            # evolution curve at the committed step (re-prepare at B=1; run_step left B=Ns)
            neutrino.set_logx(logx_new)
            neutrino.prepare(self.rho0)
            self.electron.set_logx(logx_new)
            self.electron.prepare(self.rho0)
            n = neutrino.get_number_density().mean().item()
            n_eq = neutrino.equilibrium_partner.get_number_density().mean().item()
            self.march_logx.append(logx_new)
            self.march_val.append(last["val"])
            self.march_iters.append(last["iters"])
            self.march_converged.append(last["converged"])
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
        # walk x and record n(x)/n_eq(x) plus a collision diagnostic |C/H| per x
        if not getattr(self, "trajectory", None) or not self.trajectory.logxs:
            LOGGER.info("No trajectory recorded (training disabled?); nothing to evaluate")
            return
        neutrino = self.particles[0]
        x_points = self.cfg.evaluation.x_points
        logxs = sorted(math.log(float(x)) for x in x_points) if x_points else self.trajectory.logxs
        Ns, nsamples = self.cfg.training.batchsize, self.cfg.evaluation.nsamples

        self.eval_x, self.eval_n, self.eval_n_eq = [], [], []
        self.eval_coll, self.eval_coll_std = [], []
        LOGGER.info("Evaluation walk (x, n, n_eq, n/n_eq, |C/H|):")
        for logx in logxs:
            self.trajectory.restore_nearest(logx, self.rho0)
            x = math.exp(logx)
            self.electron.set_logx(logx)
            self.electron.prepare(self.rho0)
            n = neutrino.get_number_density().mean().item()
            n_eq = neutrino.equilibrium_partner.get_number_density().mean().item()
            # re-prepare both at B=Ns for the collision
            neutrino.prepare(self.rho0.expand(Ns, -1))
            self.electron.prepare(self.rho0.expand(Ns, -1))
            y_s = neutrino.sample(1)[0].reshape(-1).detach()
            step = self.bath.get_collision_step_term(y_s, nsamples, ip=self.neutrino_ip)
            coll, coll_std = step.c_over_h.abs().mean().item(), step.std.mean().item()
            self.eval_x.append(x)
            self.eval_n.append(n)
            self.eval_n_eq.append(n_eq)
            self.eval_coll.append(coll)
            self.eval_coll_std.append(coll_std)
            LOGGER.info(
                f"  x={x:.3e}  n={n:.4e}  n_eq={n_eq:.4e}  n/n_eq={n / n_eq:6.3f}  "
                f"|C/H|={coll:.2e} +/- {coll_std:.2e}"
            )

    @torch.no_grad()
    def _y2f_snapshots(self, n_snap=5):
        # learned y^2*f at a few x spanning the trajectory, plus the x0 equilibrium target
        logxs = self.trajectory.logxs
        if not logxs:
            return {}
        sel_idx = torch.linspace(0, len(logxs) - 1, min(n_snap, len(logxs))).round().long().tolist()
        sel = [logxs[i] for i in dict.fromkeys(sel_idx)]  # dedupe, preserve order
        particle, y = self.particles[0], self.val_grid
        snaps = {}
        for logx in sel:
            self.trajectory.restore_nearest(logx, self.rho0)
            snaps[math.exp(logx)] = (
                (y**2 * particle.get_f(y.unsqueeze(0)).squeeze(0)).detach().cpu()
            )
        self.trajectory.restore_nearest(self.logx0, self.rho0)
        eq = particle.equilibrium_y2f(y).detach().cpu()
        return {"y": y.detach().cpu(), "snaps": snaps, "equilibrium": eq}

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
            march_n=self.march_n,
            march_n_eq=self.march_n_eq,
            march_val=self.march_val,
            march_iters=self.march_iters,
            march_converged=self.march_converged,
            eval_x=self.eval_x,
            eval_n=self.eval_n,
            eval_n_eq=self.eval_n_eq,
            eval_coll=self.eval_coll,
            eval_coll_std=self.eval_coll_std,
            y2f_snapshots=self._y2f_snapshots(),
        )
        plotter(self.cfg, plot_path, plot_dict)
