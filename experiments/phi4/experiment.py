"""phi4 freeze-out experiment: pretrain equilibrium y^2*f at x0, then march in logx via ODEStepper."""

import math
import os

import torch
from hydra.utils import instantiate

from beans.ode import ParameterTrajectory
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
from experiments.utils import build_stepper, make_controller, make_scheme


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
        self.scheme = make_scheme(self.cfg)
        self.controller = make_controller(self.cfg)
        T = particle.temperature
        self.val_grid = get_z_test(self.cfg.evaluation.grid_size).to(self.device) * T
        self.logx0 = float(self.cfg.evolution.logx_min)
        self.logx_max = float(self.cfg.evolution.logx_max)

        self.march_logx, self.march_val, self.march_iters = [], [], []
        self.march_converged, self.march_n, self.march_n_eq = [], [], []
        self.march_history = []  # per-Picard-iteration records (iteration-wise stepping plots)
        self.march_steps = []  # one scalar-summary record per committed x-step (step-wise plots)
        self.eval_x, self.xdependence = [], {}
        self.n_start = (
            None  # boundary abundance n(x0); the conservation test n(x)/n(x0) references it
        )

    def make_closure(self):
        # pretrain may use a smaller batch than the march (training.pretrain_batchsize); the small-batch
        # noisy regime is where SPRING/PRIME-SR drive the closure loss to the ~1e-12 floor.
        bs = self.cfg.training.get("pretrain_batchsize", None) or self.cfg.training.batchsize
        return equilibrium_pretrain_closure(self.particles, self.rho0, bs)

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
        particle.use_equilibrium_self_energy = (
            True  # pretrain: self-consistent equilibrium thermal mass
        )
        super().train()  # equilibrium fit at x0 (the boundary condition)
        self.trajectory.snapshot(self.logx0)
        self._check_pretrain_gate()
        particle.use_equilibrium_self_energy = False  # march: in-medium lagged occupation
        self._configure_stepping_optimizer()
        self._march()

    def _configure_stepping_optimizer(self):
        # The stepping loop can solve each implicit Picard step with a DIFFERENT inner optimizer step
        # than the pretrain. Two regimes, selected by evolution.inner_step:
        #   - line_search (default): adaptive full-GN step + backtracking. Robust to MC noise and
        #     reaches the freeze-out fixed point, but each step CHASES the noise -> roughened n(x).
        #   - a small fixed/trust-region step + SPRING/PRIME-SR momentum: the momentum FILTERS the
        #     noisy collision across Picard iters, so a small step converges to a steadier fixed point
        #     -> smoother stepped n(x). Needs enough Picard iters (small step under-relaxes per iter).
        # Momentum mode (prime_sr/fixed) is whatever the optimizer was built with in pretrain; here we
        # only toggle it on/off + set step_control/lr. Absent block -> the historical line_search force.
        from beans.natgrad import NaturalGradientOptimizer

        opt = self.optimizer
        if not isinstance(opt, NaturalGradientOptimizer):
            return
        cfg_inner = self.cfg.evolution.get("inner_step", None)
        mode, mu, nc_C, mu_max = None, None, None, None
        if cfg_inner is None:
            step_control = "line_search"
            use_momentum = False
            lr = float(self.cfg.evolution.get("march_lr", 1.0))
        else:
            step_control = cfg_inner.get("step_control", "line_search")
            mom = cfg_inner.get("momentum", False)  # false | true | "prime_sr" | "fixed"
            use_momentum = bool(mom) and str(mom).lower() not in ("false", "none", "off")
            if str(mom).lower() in ("prime_sr", "fixed"):
                mode = str(mom).lower()
            mu = cfg_inner.get("momentum_mu", None)
            lr = float(cfg_inner.get("lr", self.cfg.evolution.get("march_lr", 1.0)))
            nc_C = cfg_inner.get("norm_constraint_C", None)
            mu_max = cfg_inner.get("prime_sr_mu_max", None)
        LOGGER.info(
            f"Configuring stepping optimizer: step_control={step_control!r}, momentum={use_momentum} "
            f"(mode={mode or opt.momentum_mode!r}), lr={lr} (pretrain was "
            f"step_control={opt.step_control!r}, momentum={opt.use_momentum})"
        )
        opt.set_inner_step(
            step_control=step_control,
            use_momentum=use_momentum,
            lr=lr,
            momentum_mode=mode,
            momentum_mu=(float(mu) if mu is not None else None),
            norm_constraint_C=(float(nc_C) if nc_C is not None else None),
            prime_sr_mu_max=(float(mu_max) if mu_max is not None else None),
        )

    def _check_pretrain_gate(self):
        # The march preserves the x0 boundary condition, so refuse to march a pretrain that missed
        # equilibrium. Gate on |n/n_eq - 1| at x0.
        particle = self.particles[0]
        particle.set_logx(self.logx0)
        particle.prepare(self.rho0)
        n = particle.get_number_density().mean().item()
        n_eq = particle.equilibrium_partner.get_number_density().mean().item()
        self.n_start = n  # the conserved reference for the march's n(x)/n(x0) test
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
        self.stepper = build_stepper(
            self.cfg, particle, self.bath, self.optimizer, self.scheme, rho0=self.rho0, ip=0
        )

        LOGGER.info(
            f"Marching logx: {self.logx0:.3f} -> {self.logx_max:.3f} "
            f"(integrator={self.cfg.evolution.integrator}, dlogx={self.cfg.evolution.dlogx}, "
            f"step_control={self.cfg.evolution.step_control})"
        )
        # adaptive/pi: a rejected step is rolled back and re-run at a shrunk dlogx (fixed always commits)
        ev = self.cfg.evolution
        retry = ev.step_control in ("adaptive", "pi")
        max_retries, dlogx_min = (int(ev.max_retries), float(ev.dlogx_min)) if retry else (0, 0.0)

        node = self.stepper.prime_node(self.logx0)  # FSAL old-node seed (None for Euler)
        logx, last = self.logx0, None
        while logx < self.logx_max - 1e-12:
            dlogx = self.controller.next_dlogx(last)
            attempt = 0
            while True:
                logx_new = min(logx + dlogx, self.logx_max)
                last = self.stepper.run_step(logx, logx_new, old_node=node)
                if last["converged"] or attempt >= max_retries or dlogx <= dlogx_min * (1 + 1e-9):
                    break
                self.trajectory.restore_nearest(logx, self.rho0)
                dlogx = max(dlogx * float(ev.shrink), dlogx_min)
                self.controller.dlogx = dlogx
                attempt += 1
                LOGGER.info(
                    f"  retry {attempt}/{max_retries} at dlogx={dlogx:.3g} ({last['flag']})"
                )
            self.trajectory.snapshot(logx_new)
            if last.get("node") is not None:  # FSAL: refresh the old node only on commit
                node = last["node"]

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
            self.march_steps.append(
                {
                    "x": math.exp(logx_new),
                    "iters": last["iters"],
                    "retries": attempt,
                    "dlogx": logx_new - logx,
                    "mse": last["mse"],
                    "err2": last.get("err2"),
                    "cfl": last.get("cfl"),
                    "redchi2": last["val"],
                    "snr": last.get("snr"),
                    "n_over_n0": n / self.n_start,
                }
            )
            cfl = f", cfl={last['cfl']:.1%}" if last.get("cfl") is not None else ""
            # n/n0: number conservation (== 1 when the solve is good, the elastic collision is n-exact);
            # n/n_eq: the freeze-out relic; mse: normalized solve loss (1 = residual at the noise scale)
            msg = (
                f"logx={logx_new:.3f}: {last['iters']} iters [{last['flag']}], "
                f"n={n:.3e}, n/n0={n / self.n_start:.3f}, n/n_eq={n / n_eq:.3f}{cfl}, "
                f"mse={last['mse']:.3g}"
            )
            if last["converged"]:
                LOGGER.info(msg)
            else:
                LOGGER.warning(msg + " -- step REJECTED (dlogx too large?)")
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
        LOGGER.info("Evaluation walk (x, n, n/n0, n/n_eq, gain/H, loss/H, |C/H|):")
        for logx in logxs:
            restore(logx, self.rho0)
            x = math.exp(logx)
            point = xdependence_point(particle, self.val_grid, n_start=self.n_start)
            # re-prepare at B=Ns for the collision (set_logx persists from restore)
            particle.prepare(self.rho0.expand(Ns, -1))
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
            march_steps=self.march_steps,
            setpoints=self._eval_setpoints(),
            eval_x=self.eval_x,
            xdependence=self.xdependence,
            multi=False,
        )
        plotter(self.cfg, plot_path, plot_dict)
