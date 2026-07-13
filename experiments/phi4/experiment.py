"""phi4 freeze-out experiment: pretrain equilibrium y^2*f at x0, then march in logx via ODEStepper."""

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
from experiments.eval_utils import (
    collision_breakdown_features,
    record_feature,
    restore_fn,
    setpoint_logxs,
    setpoint_vals,
    xdependence_point,
)
from experiments.logger import LOGGER
from experiments.phi4.plots import plotter
from experiments.utils import (
    StepEvents,
    bath_number_changing,
    build_stepper,
    enforce_pretrain_gate,
    format_step_line,
    log_step_events,
    make_controller,
    make_scheme,
    run_march,
)


def _eta_scalar(eta, key):
    """Species-0 scalar from eta_diag's per-species list; eta_diag is None when factor-out is off."""
    if eta is None:
        return None
    v = eta.get(key)
    return v[0] if v is not None else None


def _log_debug_step(logger, last):
    """DEBUG companion line: drift_z, pin_n/E, pin_frac, gn_n/E (species-0), plus a madnis flow-
    trainer fragment (last Picard iteration's fold) when training is on; skipped entirely when both
    eta_diag and madnis diagnostics are absent (an all-n/a line is noise)."""
    eta = last.get("eta_diag")
    m = (last.get("history") or [{}])[-1]
    madnis_loss_pre = m.get("madnis_loss_pre")
    # don't skip the line just because ess is the only thing to report
    if eta is None and madnis_loss_pre is None and not last.get("ess"):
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
    ess = last.get("ess")
    if ess:  # smallest per-species effective sample size the solve saw
        parts.append(f"ess={min(ess):.0f}")
    if madnis_loss_pre is not None:
        parts.append(
            f"madnis_loss={madnis_loss_pre:.3e}->{fmt(m.get('madnis_loss_post'))} "
            f"scale={fmt(m.get('madnis_step_scale'))} rank={m.get('madnis_rank')}"
        )
    logger.debug("    " + " ".join(parts))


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
        self.bath = instantiate(
            self.cfg.bath,
            particles=self.particles,
            use_gpu=self.cfg.gpus != 0,
            madnis=self.cfg.collision.get("madnis", None),
        )
        self.rho0 = torch.zeros(1, particle.num_rho, device=self.device)

        # ODEStepper needs self.optimizer, so it is built in _march()
        self.trajectory = ParameterTrajectory(particle)
        self.scheme = make_scheme(self.cfg)
        self.controller = make_controller(self.cfg, self.scheme)
        T = particle.temperature
        self.val_grid = get_z_test(self.cfg.evaluation.grid_size).to(self.device) * T
        self.logx0 = float(self.cfg.evolution.logx_min)
        self.logx_max = float(self.cfg.evolution.logx_max)

        self.march_logx = []
        self.march_history = []  # per-Picard-iteration records (iteration-wise stepping plots)
        self.march_steps = []  # one scalar-summary record per committed x-step (step-wise plots)
        self.eval_x, self.xdependence = [], {}
        # boundary abundance at x0; the n(x)/n(x0) conservation test references it (the elastic
        # collision conserves comoving number exactly, so the excursion is a pure solver-error meter)
        self.n_start = None
        self.e_start = None
        self.monitor = None  # ConservationMonitor once _march() runs, when telemetry.enabled

    def make_closure(self):
        # pretrain may use a smaller batch than the march (training.pretrain_batchsize)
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
        self._check_pretrain_gate()
        self.trajectory.snapshot(self.logx0)  # after the gate: a gate retry retrains the params
        particle.use_equilibrium_self_energy = False  # march: in-medium lagged occupation
        self._march()  # the march reuses the pretrain optimizer settings unchanged

    def _check_pretrain_gate(self):
        # The march preserves the x0 boundary condition, so refuse to march a pretrain that missed
        # equilibrium. Gate on |n/n_eq - 1| at x0.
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
        particle = self.particles[0]
        self.stepper = build_stepper(
            self.cfg, particle, self.bath, self.optimizer, self.scheme, rho0=self.rho0, ip=0
        )

        LOGGER.info(
            f"Marching logx: {self.logx0:.3f} -> {self.logx_max:.3f} "
            f"(integrator={self.cfg.evolution.integrator}, dlogx={self.cfg.evolution.dlogx}, "
            f"step_control={self.cfg.evolution.step_control})"
        )
        tel = self.cfg.get("telemetry", {})
        monitor = (
            ConservationMonitor(
                LOGGER,
                log_stride=tel.get("log_stride", 0),
                number_changing=bath_number_changing(self.bath),
            )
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
        counts = dict(
            healthy=0, noop=0, stall_held=0, resamples=0, jumps=0, pin_skips=0, floor_commits=0
        )
        logx_new = n_ratio = e_ratio = None
        for logx_new, dlogx, last, retries, events in march:
            # evolution curve at the committed step (re-prepare at B=1; run_step left B=G)
            particle.set_logx(logx_new)
            particle.prepare(self.rho0)
            n = particle.get_number_density().mean().item()
            n_eq = particle.equilibrium_partner.get_number_density().mean().item()
            e = particle.get_energy_density().mean().item()
            n_ratio, e_ratio = n / self.n_start, e / self.e_start
            self.march_logx.append(logx_new)
            self.march_history.append(last.get("history", []))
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
                    "pin_frac": eta.get("pin_frac") if eta is not None else None,
                    "n_over_n0": n_ratio,
                    "n_over_neq": n / n_eq,  # the freeze-out relic (physics result)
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
            counts["floor_commits"] += events.floor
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
            try:  # a telemetry printer must never destroy run output (state save runs after this)
                monitor.summary()
            except Exception:
                LOGGER.exception("conservation telemetry summary failed; continuing to save/plots")
        LOGGER.info(
            f"Finished marching {len(self.march_logx)} steps "
            f"(healthy={counts['healthy']} noop={counts['noop']} stall-held={counts['stall_held']} "
            f"resamples={counts['resamples']} jumps={counts['jumps']} pin-skips={counts['pin_skips']} "
            f"floor-commits={counts['floor_commits']})"
        )
        _committed = counts["healthy"] + counts["noop"]
        if _committed and counts["floor_commits"] / _committed > 0.5:
            LOGGER.warning(
                f"{counts['floor_commits']}/{_committed} committed steps were FLOOR-COMMITs "
                "(accepted despite err>tol): the march completed by tolerance relaxation, not "
                "convergence -- treat per-species accuracy with care."
            )

    def _init_metrics(self):
        from beans.natgrad import NaturalGradientOptimizer

        if self.cfg.training.mode == "natgrad":
            available = {"step_scale", *NaturalGradientOptimizer.DIAGNOSTIC_KEYS}
            # pretraining.pdf page order by relevance: descent health, then step length, then solver
            # conditioning, then the niche norm-constraint-only / truncation keys last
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
            point = xdependence_point(
                particle, self.val_grid, n_start=self.n_start, e_start=self.e_start
            )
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
            monitor_history=self.monitor.history() if self.monitor else None,
            march_steps=self.march_steps,
            setpoints=self._eval_setpoints(),
            eval_x=self.eval_x,
            xdependence=self.xdependence,
            multi=False,
        )
        plotter(self.cfg, plot_path, plot_dict)
