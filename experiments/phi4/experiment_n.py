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
        self.bath = instantiate(
            self.cfg.bath,
            particles=self.particles,
            use_gpu=self.cfg.gpus != 0,
            madnis=self.cfg.collision.get("madnis", None),
        )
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
        self.march_steps = [
            [] for _ in range(n)
        ]  # per-species scalar-summary records (step-wise plots)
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
        self._check_pretrain_gate()
        self.trajectory.snapshot(self.logx0)  # after the gate: a gate retry retrains the params
        for p in self.particles:
            p.use_equilibrium_self_energy = False  # march: in-medium lagged occupation
        self._march()

    def _check_pretrain_gate(self):
        # refuse to march if any species missed equilibrium at x0; gate on max_ip |n/n_eq - 1|
        def evaluate():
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
            desc = (
                f"Pretrain gate at x0: max|n/n_eq-1|={max(rels):.2%} over "
                f"{len(self.particles)} species (per-species {[f'{r:.2%}' for r in rels]}, "
                f"tol={float(self.cfg.pretrain.gate_tol):.2%})"
            )
            return max(rels), desc

        enforce_pretrain_gate(
            self,
            evaluate,
            lambda: BaseExperiment.train(self),
            fail_hint="a boundary condition did not reach equilibrium; refusing to march a bad "
            "initial condition",
        )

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
            # per-species evolution curve at the committed step (re-prepare at B=1; run_step left B=Ns)
            for p in self.particles:
                p.set_logx(logx_new)
                p.prepare(self.rho0)
            self.march_logx.append(logx_new)
            self.march_history.append(last.get("history", []))

            eta = last.get("eta_diag")  # species-0 only, by construction (stepper.py)
            gn_n0, gn_E0 = _eta_scalar(eta, "gn_n"), _eta_scalar(eta, "gn_E")
            pin_n0, pin_E0 = _eta_scalar(eta, "pin_n"), _eta_scalar(eta, "pin_E")
            pin_frac0 = eta.get("pin_frac") if eta is not None else None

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
                        "dn": last.get("dn"),  # verbatim per-species list, shared (one joint step)
                        "dE": last.get("dE"),
                        "gn_n": gn_n0 if ip == 0 else None,
                        "gn_E": gn_E0 if ip == 0 else None,
                        "pin_n": pin_n0 if ip == 0 else None,
                        "pin_E": pin_E0 if ip == 0 else None,
                        "pin_frac": pin_frac0 if ip == 0 else None,
                        "n_over_n0": cons[-1],
                        "n_over_neq": ratios[-1],  # the freeze-out relic (physics result)
                    }
                )
            # aggregate conservation: species-changing processes ("all") only conserve the TOTAL
            # number/energy, so per-species n/n0 is a meter for self/elastic only
            n_ratio = sum(ns) / sum(self.n_start)
            e_ratio = sum(es) / sum(self.e_start)
            dn_total = sum(last["dn"]) if last.get("dn") is not None else None
            dE_total = sum(last["dE"]) if last.get("dE") is not None else None
            self.march_totals.append(
                {
                    "x": math.exp(logx_new),
                    "n_total_over_n0": n_ratio,
                    "e_total_over_e0": e_ratio,
                    "dn_total": dn_total,
                    "dE_total": dE_total,
                }
            )

            cons_s = " ".join(f"{c:.5f}" for c in cons)
            ratios_s = " ".join(f"{r:.5f}" for r in ratios)
            line = format_step_line(
                f"logx={logx_new:.3f}",
                dt=dlogx,
                iters=last["iters"],
                flag=last["flag"],
                reason=last.get("reason"),
                n_ratio=n_ratio,
                e_ratio=e_ratio,
                fres=last["fres"],
                dn=dn_total,
                dE=dE_total,
                cfl=last.get("cfl"),
                err=last.get("err"),
                extra=f"n/n0=[{cons_s}] n/n_eq=[{ratios_s}]",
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
            monitor_history=self.monitor.history() if self.monitor else None,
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
