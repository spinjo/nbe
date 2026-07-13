"""BEST benchmark: H=0 thermalization-in-a-box, static march in physical time t (no logx/Hubble; the
Boltzmann eq loses its clock at H=0, so t replaces logx as beans' march variable -- see
experiments/best/BEST_BENCHMARK_PLAN.md sec. 2). Reuses beans' ODEStepper/natgrad/pretrain stack
wholesale via experiments/utils.py; only the boundary condition (sigmoid, not equilibrium) and the
bath (StaticBox, no Hubble) are new."""

import math
import os

import torch
from hydra.utils import instantiate

from beans.ode import ParameterTrajectory
from beans.ode.monitor import ConservationMonitor
from experiments.base_experiment import BaseExperiment
from experiments.best.analytic import analytic_collision_2to2
from experiments.best.initial import f0, sigmoid_pretrain_closure, warm_start_eta
from experiments.best.plots import PROC_LABELS, block_targets, plotter, setpoint_vals
from experiments.detbal.plots import get_z_test
from experiments.distributed import broadcast_
from experiments.eval_utils import collision_breakdown_features, phi_fit, record_feature
from experiments.logger import LOGGER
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


class BestThermalizationExperiment(BaseExperiment):
    def init_physics_pre(self):
        m = self.cfg.model
        p0 = self.cfg.particles.modules[0]
        p0.is_boson = m.is_boson
        p0.mass = m.mass
        p0.mass0 = m.mass0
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

        self.trajectory = ParameterTrajectory(particle)
        self.scheme = make_scheme(self.cfg)
        self.controller = make_controller(self.cfg, self.scheme)
        # T=1 (a momentum unit, not the gas temperature -- see the plan's notation dictionary), so the
        # deterministic evaluation grid z==y directly.
        self.val_grid = get_z_test(self.cfg.evaluation.grid_size).to(self.device)
        self.t0 = 0.0
        self.t_max = float(self.cfg.evolution.t_max)
        # evolution.{dlogx,dlogx_min,dlogx_max,pi,...} are reused verbatim as the generic step-size
        # fields (run_march/build_stepper/make_controller hardcode those names); here they mean dt, not
        # dlog(m/T). t_max is best/'s own field (the march always starts at t0=0).

        self.march_t, self.march_n, self.march_e = [], [], []
        self.march_history = []
        self.march_steps = []
        self.n_start = None
        self.e_start = None
        self.monitor = None  # ConservationMonitor once _march() runs, when telemetry.enabled
        self.eval_t, self.xdependence = [], {}

    def make_closure(self):
        bs = self.cfg.training.get("pretrain_batchsize", None) or self.cfg.training.batchsize
        return sigmoid_pretrain_closure(self.particles, self.rho0, bs)

    @torch.no_grad()
    def validate(self, step):
        self.particles.eval()
        particle = self.particles[0]
        particle.set_logx(0.0)
        particle.prepare(self.rho0)
        y = self.val_grid
        pred = y**2 * particle.get_f(y.unsqueeze(0)).squeeze(0)
        target = y**2 * f0(y)
        val_loss = 0.5 * ((pred - target) ** 2).sum().item()
        self.val_loss.append(val_loss)
        self.val_metrics["step"].append(step)
        return val_loss

    def train(self):
        particle = self.particles[0]
        particle.set_logx(0.0)
        bs = self.cfg.training.get("pretrain_batchsize", None) or self.cfg.training.batchsize
        warm_start_eta(particle, self.rho0, bs)
        super().train()  # sigmoid fit at t=0 (the boundary condition)
        self._check_pretrain_gate()
        self.trajectory.snapshot(self.t0)  # after the gate: a gate retry retrains the params
        self._march()

    def _check_pretrain_gate(self):
        # Gate on the L2 residual to f0 (NOT n/n_eq -- there is no equilibrium reference here, see the
        # plan's notation dictionary: the gas has no well-defined T until it thermalizes).
        def evaluate():
            particle = self.particles[0]
            particle.set_logx(0.0)
            particle.prepare(self.rho0)
            y = self.val_grid
            pred = y**2 * particle.get_f(y.unsqueeze(0)).squeeze(0)
            target = y**2 * f0(y)
            rel = float(
                ((pred - target) ** 2).sum().sqrt() / target.square().sum().sqrt().clamp(min=1e-300)
            )
            self.n_start = particle.get_number_density().mean().item()
            self.e_start = particle.get_energy_density().mean().item()
            desc = (
                f"Pretrain gate at t=0: relative L2(y^2 f, y^2 f0)={rel:.2%} "
                f"(tol={float(self.cfg.pretrain.gate_tol):.2%})"
            )
            return rel, desc

        enforce_pretrain_gate(
            self,
            evaluate,
            lambda: BaseExperiment.train(self),
            fail_hint="boundary condition did not match the sigmoid IC; refusing to march",
        )

    def _march(self):
        if self.t_max <= self.t0:
            LOGGER.info(f"Skipping march (t_max={self.t_max:.3g} <= t0={self.t0:.3g})")
            return
        particle = self.particles[0]
        self.stepper = build_stepper(
            self.cfg, particle, self.bath, self.optimizer, self.scheme, rho0=self.rho0, ip=0
        )
        LOGGER.info(
            f"Marching t: {self.t0:.3g} -> {self.t_max:.3g} "
            f"(integrator={self.cfg.evolution.integrator}, dt={self.cfg.evolution.dlogx}, "
            f"step_control={self.cfg.evolution.step_control}), "
            f"n_start={self.n_start:.3e}, e_start={self.e_start:.3e}"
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
            logx0=self.t0,
            logx_max=self.t_max,
            rho0=self.rho0,
            monitor=monitor,
        )
        audit_since = StepEvents(0, 0, 0, 0, 0, 0)  # since the last audit_line() call
        audited_step = -1  # monitor.step value of the last audit_line() call
        counts = dict(
            healthy=0, noop=0, stall_held=0, resamples=0, jumps=0, pin_skips=0, floor_commits=0
        )
        t_new = n_ratio = e_ratio = None
        for t_new, dt, last, retries, events in march:
            particle.set_logx(
                t_new
            )  # inert (StaticParticle); kept for symmetry with run_march's API
            particle.prepare(self.rho0)
            n = particle.get_number_density().mean().item()
            e = particle.get_energy_density().mean().item()
            n_ratio, e_ratio = n / self.n_start, e / self.e_start
            self.march_t.append(t_new)
            self.march_history.append(last.get("history", []))
            self.march_n.append(n)
            self.march_e.append(e)
            eta = last.get("eta_diag")
            self.march_steps.append(
                {
                    "t": t_new,
                    "iters": last["iters"],
                    "retries_shrink": retries.shrink,
                    "retries_resample": retries.resample,
                    "dt": dt,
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
                    "e_over_e0": e_ratio,
                }
            )
            line = format_step_line(
                f"t={t_new:.3e}",
                dt=dt,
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
            )
            log_step_events(LOGGER, line, last, tol=tol)
            _log_debug_step(LOGGER, last)
            if (
                monitor is not None
            ):  # update() itself skips held/rolled-back steps (rec["rolled_back"])
                monitor.update(last, t=t_new)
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
                        monitor.audit_line(t_new, n_ratio, e_ratio, dict(audit_since._asdict()))
                    )
                    audited_step = monitor.step
                    audit_since = StepEvents(0, 0, 0, 0, 0, 0)
        if monitor is not None and monitor.step > 0 and monitor.step != audited_step:
            LOGGER.info(monitor.audit_line(t_new, n_ratio, e_ratio, dict(audit_since._asdict())))
        if monitor is not None:
            try:  # a telemetry printer must never destroy run output (state save runs after this)
                monitor.summary()
            except Exception:
                LOGGER.exception("conservation telemetry summary failed; continuing to save/plots")
        LOGGER.info(
            f"Finished marching {len(self.march_t)} steps "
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
            train_keys = ["step_scale", *NaturalGradientOptimizer.DIAGNOSTIC_KEYS]
        else:
            train_keys = []
        return {k: [] for k in train_keys}

    @torch.no_grad()
    def evaluate(self):
        if not getattr(self, "trajectory", None) or not self.trajectory.logxs:
            LOGGER.info("No trajectory recorded (training disabled?); nothing to evaluate")
            return
        if self.march_n:
            LOGGER.info(
                f"Recorded {len(self.trajectory.logxs)} states ({len(self.march_n)} committed "
                f"steps + t0 boundary); final n/n0={self.march_n[-1] / self.n_start:.4f}, "
                f"e/e0={self.march_e[-1] / self.e_start:.4f}"
            )
        else:
            LOGGER.info(f"Recorded {len(self.trajectory.logxs)} states (march skipped)")
        self.eval_t, self.xdependence = self._eval_xdependence()
        self.collision_data = self._eval_collision()

    def _snapshot_grid(self):
        # |p| grid for the snapshot/fit evaluations: [1e-2, 30] (the physically relevant regime;
        # p^2 f weight is negligible beyond -- get_z_test's default max of 100 is an empty tail
        # here). Log-spaced to resolve the low-p Bose pile-up.
        n_grid = self.cfg.evaluation.grid_size
        return (10 ** torch.linspace(-2, math.log10(30.0), n_grid)).to(self.device)

    @torch.no_grad()
    def _eval_xdependence(self):
        """phi4-style feature walk over the trajectory: fitted (T, mu) approach to the BE endpoint,
        conservation meters, moments, and the MC collision rates incl. per-process sizes."""
        if not getattr(self, "trajectory", None) or not self.trajectory.logxs:
            return [], {}
        particle = self.particles[0]
        t_points = self.cfg.evaluation.get("t_points", None)
        if t_points:
            targets = sorted(float(t) for t in t_points)
        else:
            # a full best march commits O(10^3) steps; walking each one is evaluation overkill
            ts_all = list(self.trajectory.logxs)
            idx = torch.linspace(0, len(ts_all) - 1, min(48, len(ts_all))).round().long().tolist()
            targets = [ts_all[i] for i in dict.fromkeys(idx)]
        Ns = self.cfg.training.batchsize
        nsamples = int(self.cfg.evaluation.get("nsamples", 2000))
        y_grid = self._snapshot_grid()
        eval_t, feats = [], {}
        LOGGER.info("Evaluation walk (t, T_fit, mu_fit, N/N0, E/E0, |C|):")
        for target in targets:
            t = self.trajectory.restore_nearest(target, self.rho0)
            if eval_t and t <= eval_t[-1]:  # neighboring targets snapped to the same state
                continue
            n = particle.get_number_density().mean().item()
            e = particle.get_energy_density().mean().item()
            # T=1 is best/'s momentum unit (there is no gas temperature until it thermalizes); the
            # fitted (T, mu) converge to the BE endpoint values as the box thermalizes
            fit = phi_fit(
                particle.get_f(y_grid.unsqueeze(0)).squeeze(0),
                particle.get_energy(y_grid),
                1.0,
                particle.sign,
                form="log",
            )
            point = {
                "temperature": fit["temperature"],
                "chem_potential": fit["chem_potential"],
                "n_over_n_start": n / self.n_start,
                "e_over_e_start": e / self.e_start,
                "n": n,
                "energy_density": e,
                "pressure_density": particle.get_pressure_density().mean().item(),
                "eta_density": particle.get_eta_density().mean().item(),
            }
            # re-prepare at B=Ns for the collision (phi4 pattern); y sampled from the particle
            particle.prepare(self.rho0.expand(Ns, -1))
            y_s = broadcast_(particle.sample(1)[0].reshape(-1).detach())  # shared across ranks
            bd, per = self.bath.get_collision_breakdown(y_s, nsamples, ip=0, by_process=True)
            eval_t.append(t)
            for k, v in point.items():
                record_feature(feats, k, v)
            collision_breakdown_features(
                feats, bd, per_process=per if len(per) > 1 else None, labels=PROC_LABELS
            )
            LOGGER.info(
                f"  t={t:.3e}  T_fit={fit['temperature']:.4f}  "
                f"mu_fit={fit['chem_potential']:+.4f}  N/N0={n / self.n_start:.4f}  "
                f"E/E0={e / self.e_start:.4f}  |C|={bd.net.abs().mean().item():.2e}"
            )
        self.trajectory.restore_nearest(self.t0, self.rho0)  # leave the particle at the boundary
        return eval_t, feats

    # BEST Fig 2 (right/massive panel): |p| range matches besthep.py's own examples (q_min=0.1,
    # q_max=50.0); grid size kept below besthep's own compare_rates.py (n_grid=200) since cost scales
    # as n_grid*nsamples and nsamples_collision is meant to be swept up to ~1e5.
    _COLLISION_P_MIN = 0.1
    _COLLISION_P_MAX = 50.0
    _COLLISION_N_GRID = 150
    # the semi-analytical integral's own internal (p2,p3,p4) integration domain must extend past the
    # plotted p1 range: momentum-conservation partners for a p1 near _COLLISION_P_MAX can exceed it, and
    # truncating the integration domain there undercounts them.
    _ANALYTIC_P_MAX = 2.0 * _COLLISION_P_MAX
    # n_F: the plain log-grid axis (p4 backward / p2 forward), matches besthep's own compare_rates.py.
    # n_sub: the t-substitution axis (p3, shared by both branches) resolving the p3=p1 kink -- see
    # experiments/best/analytic.py's module docstring.
    _ANALYTIC_N_F = 200
    _ANALYTIC_N_SUB = 200

    @torch.no_grad()
    def _eval_collision(self):
        """BEST Fig 2: |C[f](p)| at t=0 (the pretrained sigmoid boundary fit), swept over
        evaluation.nsamples_collision MC budgets, plus the paper's Sec IV semi-analytical benchmark
        curve (independent of nsamples -- computed once). Each MC total is drawn in chunks capped at
        collision.nsamples (via get_collision_breakdown's accumulate) to bound memory."""
        nsamples_list = self.cfg.evaluation.get("nsamples_collision", None)
        if not nsamples_list:
            return {}
        particle = self.particles[0]
        self.trajectory.restore_nearest(0.0, self.rho0)  # the pretrained (t=0) boundary condition
        n_grid = self._COLLISION_N_GRID
        y = (
            10
            ** torch.linspace(
                math.log10(self._COLLISION_P_MIN), math.log10(self._COLLISION_P_MAX), n_grid
            )
        ).to(self.device)
        particle.prepare(self.rho0.expand(n_grid, -1))  # B = n_grid
        chunk_nsamples = int(self.cfg.collision.nsamples)
        out = {}
        for nsamples in nsamples_list:
            nsamples = int(nsamples)
            per_chunk = min(nsamples, chunk_nsamples)
            accumulate = -(-nsamples // per_chunk)  # ceil division (beans/bath.py's own idiom)
            bd = self.bath.get_collision_breakdown(y, per_chunk, ip=0, accumulate=accumulate)
            out[nsamples] = {
                "y": y.detach().cpu(),
                "net": bd.net.detach().cpu(),
                "net_std": bd.net_std.detach().cpu(),
                "gain": bd.gain.detach().cpu(),
                "loss": bd.loss.detach().cpu(),
            }

        # semi-analytical overlay (Sec IV): re-prepares `particle` internally per p1-chunk, so this must
        # come after the MC loop above (which needs the particle prepared at B=n_grid throughout).
        multiplicity = self.bath.process_list_by_particle[0][0].multiplicity
        net_analytic = analytic_collision_2to2(
            y,
            particle,
            self.rho0,
            mass=float(self.cfg.model.mass),
            coupling=float(self.cfg.model.coupling),
            multiplicity=multiplicity,
            p_min=self._COLLISION_P_MIN,
            p_max=self._ANALYTIC_P_MAX,
            n_F=self._ANALYTIC_N_F,
            n_sub=self._ANALYTIC_N_SUB,
        )
        out["analytic"] = {"y": y.detach().cpu(), "net": net_analytic.detach().cpu()}
        return out

    @torch.no_grad()
    def _eval_setpoints(self):
        # learned distribution at the results.pdf snapshot times: the paper's Fig 3/4 t's (block 1)
        # plus the full-range block-2 targets (restore_nearest snaps each to the closest committed
        # step; the plotter re-derives the same per-block target lists from cfg)
        if not getattr(self, "trajectory", None) or not self.trajectory.logxs:
            return {}
        particle = self.particles[0]
        z = self._snapshot_grid()
        targets1, targets2 = block_targets(self.t_max)
        out = {}
        for target in sorted(set(targets1) | set(targets2)):
            t = self.trajectory.restore_nearest(target, self.rho0)  # returns the snapped time
            out[t] = setpoint_vals(particle, z)
        self.trajectory.restore_nearest(self.t0, self.rho0)  # leave the particle at the boundary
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
            march_t=self.march_t,
            march_steps=self.march_steps,
            march_history=self.march_history,
            monitor_history=self.monitor.history() if self.monitor else None,
            setpoints=self._eval_setpoints(),
            n_start=self.n_start,
            e_start=self.e_start,
            eval_t=self.eval_t,
            xdependence=self.xdependence,
            collision_data=getattr(self, "collision_data", {}),
        )
        plotter(self.cfg, plot_path, plot_dict)
