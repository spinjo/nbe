"""Neff freeze-out: a learned neutrino marched in logx, coupled to a fixed-T equilibrium electron."""

import math
import os

import torch
from hydra.utils import instantiate

from beans.ode import ParameterTrajectory
from beans.ode.monitor import ConservationMonitor
from beans.pretrain import equilibrium_pretrain_closure
from experiments.base_experiment import BaseExperiment
from experiments.detbal.plots import get_z_test
from experiments.distributed import broadcast_
from experiments.logger import LOGGER
from experiments.neff.plots import plotter
from experiments.utils import (
    StepEvents,
    build_stepper,
    enforce_pretrain_gate,
    format_step_line,
    log_step_events,
    make_controller,
    make_scheme,
    run_march,
)


def _eta_scalar(eta, key):
    """Species-0 scalar from eta_diag's per-species gn_n/gn_E/pin_n/pin_E lists."""
    if eta is None:
        return None
    v = eta.get(key)
    return v[0] if v is not None else None


def _log_debug_step(logger, last):
    """DEBUG companion line: drift_z, pin_n/E, pin_frac, gn_n/E (species-0), plus a madnis flow-
    trainer fragment (last Picard iteration's fold) when training is on. Skipped entirely when both
    eta_diag and madnis diagnostics are absent."""
    eta = last.get("eta_diag")
    m = (last.get("history") or [{}])[-1]
    madnis_loss_pre = m.get("madnis_loss_pre")
    if eta is None and madnis_loss_pre is None:
        return
    dz = last.get("drift_z")

    def fmt(v):
        return f"{v:+.2e}" if v is not None else "n/a"

    parts = []
    if eta is not None:
        parts.append(
            f"drift_z={f'{dz:.2f}' if dz is not None else 'n/a'} "
            f"pin_n={fmt(_eta_scalar(eta, 'pin_n'))} pin_E={fmt(_eta_scalar(eta, 'pin_E'))} "
            f"pin_frac={eta['pin_frac']:+.2f} gn_n={fmt(_eta_scalar(eta, 'gn_n'))} "
            f"gn_E={fmt(_eta_scalar(eta, 'gn_E'))}"
        )
    clip = last.get("clip")
    if clip:  # worst species by capped-weight mass: share-cap (frac/mass) + min ESS
        cf, cm, _ = max(clip, key=lambda c: c[1])
        parts.append(f"cap={cf:.1e}/{cm:.1e} ess={min(c[2] for c in clip):.0f}")
    if madnis_loss_pre is not None:
        parts.append(
            f"madnis_loss={madnis_loss_pre:.3e}->{fmt(m.get('madnis_loss_post'))} "
            f"scale={fmt(m.get('madnis_step_scale'))} rank={m.get('madnis_rank')}"
        )
    logger.debug("    " + " ".join(parts))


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
        self.bath = instantiate(
            self.cfg.bath,
            particles=bath_particles,
            use_gpu=self.cfg.gpus != 0,
            madnis=self.cfg.collision.get("madnis", None),
        )
        self.rho0 = torch.zeros(1, neutrino.num_rho, device=self.device)

        # ODEStepper needs self.optimizer -> built in _march()
        self.trajectory = ParameterTrajectory(neutrino)
        self.scheme = make_scheme(self.cfg)
        self.controller = make_controller(self.cfg, self.scheme)
        T = neutrino.temperature
        self.val_grid = get_z_test(self.cfg.evaluation.grid_size).to(self.device) * T
        self.logx0 = float(self.cfg.evolution.logx_min)
        self.logx_max = float(self.cfg.evolution.logx_max)

        self.march_logx = []
        self.march_steps = []  # phi4-shaped flat list (single species; see plots() derivation)
        self.eval_x, self.eval_n, self.eval_n_eq = [], [], []
        self.n_start = None  # boundary abundance n(x0) for the conservation test
        self.e_start = None  # boundary energy density e(x0) for the e/e0 conservation test
        self.monitor = None  # ConservationMonitor once _march() runs, when telemetry.enabled
        self.eval_coll, self.eval_coll_std = [], []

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
        self._check_pretrain_gate()
        self.trajectory.snapshot(self.logx0)  # after the gate: a gate retry retrains the params
        self._march()

    def _check_pretrain_gate(self):
        # the march preserves the x0 boundary condition; gate on |n/n_eq - 1| at x0
        def evaluate():
            particle = self.particles[0]
            particle.set_logx(self.logx0)
            particle.prepare(self.rho0)
            n = particle.get_number_density().mean().item()
            n_eq = particle.equilibrium_partner.get_number_density().mean().item()
            self.n_start = n  # the conserved reference for the march's n(x)/n(x0) test
            self.e_start = particle.get_energy_density().mean().item()
            desc = (
                f"Pretrain gate at x0: n/n_eq={n / n_eq:.4f} (|rel|={abs(n / n_eq - 1.0):.2%}, "
                f"tol={float(self.cfg.pretrain.gate_tol):.2%})"
            )
            return abs(n / n_eq - 1.0), desc

        enforce_pretrain_gate(
            self,
            evaluate,
            lambda: BaseExperiment.train(self),
            fail_hint="boundary condition did not reach equilibrium; refusing to march a bad "
            "initial condition",
        )

    def _march(self):
        neutrino = self.particles[0]
        # stepper marches the neutrino (ip=1) and prepares the electron alongside it each step
        self.stepper = build_stepper(
            self.cfg,
            neutrino,
            self.bath,
            self.optimizer,
            self.scheme,
            rho0=self.rho0,
            ip=self.neutrino_ip,
        )

        LOGGER.info(
            f"Marching logx: {self.logx0:.3f} -> {self.logx_max:.3f} "
            f"(integrator={self.cfg.evolution.integrator}, dlogx={self.cfg.evolution.dlogx}, "
            f"step_control={self.cfg.evolution.step_control})"
        )
        tel = self.cfg.get("telemetry", {})
        monitor = (
            ConservationMonitor(LOGGER, log_stride=tel.get("log_stride", 0))
            if tel.get("enabled", False)
            else None
        )
        self.monitor = monitor
        tol = float(self.cfg.evolution.pi.tol) if self.cfg.evolution.step_control == "pi" else None
        march = run_march(
            self.stepper,
            self.controller,
            self.trajectory,
            self.cfg.evolution,
            logx0=self.logx0,
            logx_max=self.logx_max,
            rho0=self.rho0,
            monitor=monitor,
        )
        audit_since = StepEvents(0, 0, 0, 0, 0, 0)
        audited_step = -1
        counts = dict(healthy=0, noop=0, stall_held=0, resamples=0, jumps=0, pin_skips=0)
        logx_new = n_ratio = e_ratio = None
        for logx_new, dlogx, last, retries, events in march:
            # evolution curve at the committed step (re-prepare at B=1; run_step left B=Ns)
            neutrino.set_logx(logx_new)
            neutrino.prepare(self.rho0)
            self.electron.set_logx(logx_new)
            self.electron.prepare(self.rho0)
            n = neutrino.get_number_density().mean().item()
            n_eq = neutrino.equilibrium_partner.get_number_density().mean().item()
            e = neutrino.get_energy_density().mean().item()
            n_ratio, e_ratio = n / self.n_start, e / self.e_start
            self.march_logx.append(logx_new)
            eta = last.get("eta_diag")
            self.march_steps.append(
                {
                    "x": math.exp(logx_new),
                    "iters": last["iters"],
                    "retries_shrink": retries.shrink,
                    "retries_resample": retries.resample,
                    "dlogx": dlogx,
                    "fres": last["fres"],
                    "err": last.get("err"),
                    "cfl": last.get("cfl"),
                    "drift_z": last.get("drift_z"),
                    "flag": last["flag"],
                    "reason": last.get("reason"),
                    "converged": last["converged"],
                    "rolled_back": last.get("rolled_back", False),
                    "dn": last.get("dn"),
                    "dE": last.get("dE"),
                    "gn_n": _eta_scalar(eta, "gn_n"),
                    "gn_E": _eta_scalar(eta, "gn_E"),
                    "pin_n": _eta_scalar(eta, "pin_n"),
                    "pin_E": _eta_scalar(eta, "pin_E"),
                    "n": n,  # absolute number density (neff/plots.py's freezeout.pdf needs it)
                    "n_eq": n_eq,
                    "n_over_n0": n_ratio,
                    "n_over_neq": n / n_eq,
                    "e_over_e0": e_ratio,
                }
            )
            line = format_step_line(
                f"logx={logx_new:.3f}",
                dt=dlogx,
                iters=last["iters"],
                flag=last["flag"],
                reason=last.get("reason"),
                n_ratio=n_ratio,
                e_ratio=e_ratio,
                fres=last["fres"],
                dn=(last["dn"][0] if last.get("dn") is not None else None),
                dE=(last["dE"][0] if last.get("dE") is not None else None),
                cfl=last.get("cfl"),
                err=last.get("err"),
                extra=f"n/n_eq={n / n_eq:.3f}",
            )
            log_step_events(LOGGER, line, last, tol=tol)
            _log_debug_step(LOGGER, last)
            if (
                monitor is not None
            ):  # update() itself skips held/rolled-back steps (rec["rolled_back"])
                monitor.update(last, t=logx_new)
            if last.get("rolled_back"):
                counts["stall_held"] += 1
            elif last["flag"] == "healthy":
                counts["healthy"] += 1
            elif last["flag"] == "noop":
                counts["noop"] += 1
            counts["resamples"] += retries.resample
            counts["jumps"] += events.jump
            counts["pin_skips"] += events.pin_skip
            audit_since = StepEvents(*(a + b for a, b in zip(audit_since, events, strict=True)))
            if monitor is not None and monitor.log_stride > 0 and monitor.step > 0:
                if monitor.step % monitor.log_stride == 0 and monitor.step != audited_step:
                    LOGGER.info(
                        monitor.audit_line(logx_new, n_ratio, e_ratio, dict(audit_since._asdict()))
                    )
                    audited_step = monitor.step
                    audit_since = StepEvents(0, 0, 0, 0, 0, 0)
        if monitor is not None and monitor.step > 0 and monitor.step != audited_step:
            LOGGER.info(monitor.audit_line(logx_new, n_ratio, e_ratio, dict(audit_since._asdict())))
        if monitor is not None:
            monitor.summary()
        LOGGER.info(
            f"Finished marching {len(self.march_logx)} steps "
            f"(healthy={counts['healthy']} noop={counts['noop']} stall-held={counts['stall_held']} "
            f"resamples={counts['resamples']} jumps={counts['jumps']} pin-skips={counts['pin_skips']})"
        )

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
            y_s = broadcast_(neutrino.sample(1)[0].reshape(-1).detach())  # shared across ranks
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
            march_n=[s["n"] for s in self.march_steps],
            march_n_eq=[s["n_eq"] for s in self.march_steps],
            march_fres=[s["fres"] for s in self.march_steps],
            march_iters=[s["iters"] for s in self.march_steps],
            march_converged=[s["converged"] for s in self.march_steps],
            eval_x=self.eval_x,
            eval_n=self.eval_n,
            eval_n_eq=self.eval_n_eq,
            eval_coll=self.eval_coll,
            eval_coll_std=self.eval_coll_std,
            y2f_snapshots=self._y2f_snapshots(),
        )
        plotter(self.cfg, plot_path, plot_dict)
