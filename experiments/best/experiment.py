"""BEST benchmark: H=0 thermalization-in-a-box, static march in physical time t (no logx/Hubble; the
Boltzmann eq loses its clock at H=0, so t replaces logx as beans' march variable). Reuses beans'
ODEStepper/natgrad/pretrain stack wholesale via experiments/utils.py; only the boundary condition
(sigmoid, not equilibrium) and the bath (StaticBox, no Hubble) are new."""

import math
import os
import subprocess
import time

import torch
from hydra.utils import instantiate

from beans.ode import ParameterTrajectory
from beans.pretrain import validation_grid
from beans.telemetry import Telemetry
from experiments.base_experiment import BaseExperiment
from experiments.best.analytic import analytic_collision_2to2
from experiments.best.export import write_collision_npz
from experiments.best.initial import f0, sigmoid_pretrain_closure, warm_start_eta
from experiments.best.plots import PROC_LABELS, block_targets, plotter, setpoint_vals
from experiments.distributed import broadcast_
from experiments.eval_utils import collision_breakdown_features, phi_fit, record_feature
from experiments.logger import LOGGER
from experiments.utils import (
    build_stepper,
    committed_clock,
    enforce_pretrain_gate,
    log_step,
    make_controller,
    make_scheme,
    reinit_pretrain_particles,
    run_march,
)


def _gate_val_fail(val_final, val_tol):
    """True if the pretrain val-loss floor gate should reject this basin (val_tol=None -> off)."""
    return val_tol is not None and val_final >= float(val_tol)


class BestThermalizationExperiment(BaseExperiment):
    _plotter = staticmethod(plotter)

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
            madnis=self.cfg.collision.madnis,
        )
        self.rho0 = torch.zeros(1, particle.num_rho, device=self.device)

        self.trajectory = ParameterTrajectory(particle)
        self.scheme = make_scheme(self.cfg)
        self.controller = make_controller(self.cfg, self.scheme)
        # T=1 (a momentum unit, not the gas temperature), so the deterministic evaluation grid z==y
        # directly.
        self.val_grid = validation_grid(self.cfg.evaluation.grid_size).to(self.device)
        self.t0 = 0.0
        self.t_max = float(self.cfg.evolution.t_max)
        # evolution.{dlogx,dlogx_min,dlogx_max,pi,...} are reused verbatim as the generic step-size
        # fields (run_march/build_stepper/make_controller hardcode those names); here they mean dt, not
        # dlog(m/T). t_max is best/'s own field (the march always starts at t0=0).

        self.march_t, self.march_n, self.march_e = [], [], []
        self.n_start = None
        self.e_start = None
        self.telemetry = None  # Telemetry collector, built once _march() runs
        self.eval_t, self.xdependence = [], {}

    def make_closure(self):
        bs = self.cfg.training.pretrain_batchsize or self.cfg.training.batchsize
        return sigmoid_pretrain_closure(self.particles, self.rho0, bs)

    @torch.no_grad()
    def validate(self, step):
        self.particles.eval()
        particle = self.particles[0]
        particle.set_logx(0.0)
        particle.prepare(self.rho0)
        y = self.val_grid
        # early-stop meter in the particle's g_measure units (g_weight == y^2 at p=1), so it tracks
        # the g-weighted training objective; the acceptance gate below stays in number units.
        gw = particle.g_weight(y)
        pred = gw * particle.get_f(y.unsqueeze(0)).squeeze(0)
        target = gw * f0(y)
        val_loss = 0.5 * ((pred - target) ** 2).sum().item()
        self.val_loss.append(val_loss)
        self.val_metrics["step"].append(step)
        return val_loss

    def train(self):
        particle = self.particles[0]
        particle.set_logx(0.0)
        bs = self.cfg.training.pretrain_batchsize or self.cfg.training.batchsize
        warm_start_eta(particle, self.rho0, bs)
        super().train()  # sigmoid fit at t=0 (the boundary condition)
        self._check_pretrain_gate()
        self.trajectory.snapshot(self.t0)  # after the gate: a gate retry retrains the params
        self._march()

    def _check_pretrain_gate(self):
        # Gate on the L2 residual to f0 (NOT n/n_eq -- there is no equilibrium reference here, the gas
        # has no well-defined T until it thermalizes).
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
            val_final = self.val_loss[-1] if self.val_loss else float("nan")
            val_min = min(self.val_loss) if self.val_loss else float("nan")
            # the L2-to-f0 residual is blind to bad natgrad basins (seed-fragile secular energy leak,
            # scan12): both clean and leaky seeds pass it at ~1e-4. The pretrain val loss floor
            # separates them by ~1-2 orders of magnitude, so gate on it too when a tol is set.
            val_tol = self.cfg.pretrain.gate_val_tol
            val_fail = _gate_val_fail(val_final, val_tol)
            desc = (
                f"Pretrain gate at t=0: relative L2(y^2 f, y^2 f0)={rel:.2%} "
                f"(tol={float(self.cfg.pretrain.gate_tol):.2%}) "
                f"val_loss(final={val_final:.3e}, min={val_min:.3e}"
                + (f", tol={float(val_tol):.3e}" if val_tol is not None else "")
                + ")"
            )
            return (math.inf if val_fail else rel), desc

        attempt = 0

        def retrain():
            nonlocal attempt
            attempt += 1
            if self.cfg.pretrain.reinit_on_retry:
                reinit_pretrain_particles(self, attempt)
                bs = self.cfg.training.pretrain_batchsize or self.cfg.training.batchsize
                warm_start_eta(
                    self.particles[0], self.rho0, bs
                )  # reinit wiped its correction; redo it
            BaseExperiment.train(self)

        enforce_pretrain_gate(
            self,
            evaluate,
            retrain,
            fail_hint="boundary condition did not match the sigmoid IC; refusing to march",
        )

    def _march(self):
        if self.t_max <= self.t0:
            LOGGER.info(f"Skipping march (t_max={self.t_max:.3g} <= t0={self.t0:.3g})")
            return
        particle = self.particles[0]
        self.telemetry = Telemetry(
            1,
            clock_label=r"$t$ (physical time)",
            log_clock=False,
            batchsize=self.cfg.training.batchsize,
        )
        self.stepper = build_stepper(
            self.cfg,
            particle,
            self.bath,
            self.optimizer,
            self.scheme,
            rho0=self.rho0,
            telemetry=self.telemetry,
            ip=0,
        )
        LOGGER.info(
            f"Marching t: {self.t0:.3g} -> {self.t_max:.3g} "
            f"(integrator={self.cfg.evolution.integrator}, dt={self.cfg.evolution.dlogx}, "
            f"step_control={self.cfg.evolution.step_control}), "
            f"n_start={self.n_start:.3e}, e_start={self.e_start:.3e}"
        )
        tol = float(self.cfg.evolution.pi.tol) if self.cfg.evolution.step_control == "pi" else None
        march = run_march(
            self.stepper,
            self.controller,
            self.trajectory,
            self.cfg.evolution,
            logx0=self.t0,
            logx_max=self.t_max,
            rho0=self.rho0,
            telemetry=self.telemetry,
        )
        held = committed = floor_commits = 0
        for t_new, dt, last, _retries, events in march:
            held_slot = bool(last.get("rolled_back"))
            particle.set_logx(
                t_new
            )  # inert (StaticParticle); kept for symmetry with run_march's API
            particle.prepare(self.rho0)
            n = particle.get_number_density().mean().item()
            e = particle.get_energy_density().mean().item()
            if not held_slot:  # a held slot's state sits at t, not t_new (see committed_clock), so
                # recording it would be a wrong n(t)/e(t), not just a mislabeled one
                self.march_t.append(t_new)
                self.march_n.append(n)
                self.march_e.append(e)
            self.telemetry.rec("n_over_n0", n / self.n_start)
            self.telemetry.rec("e_over_e0", e / self.e_start)
            self.telemetry.rec("dt", dt)
            log_step(LOGGER, self.telemetry, f"t={t_new:.3e}", last, tol=tol)
            self.telemetry.end_step(committed_clock(t_new, dt, held_slot))
            if held_slot:
                held += 1
            else:
                committed += 1
                floor_commits += events.floor
        LOGGER.info(f"Finished marching {committed} committed steps ({held} held)")
        if committed and floor_commits / committed > 0.5:
            LOGGER.warning(
                f"{floor_commits}/{committed} committed steps were FLOOR-COMMITs "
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
        t_collision = time.time()
        self.collision_data = self._eval_collision()
        self._save_collision_npz(time.time() - t_collision)

    def _snapshot_grid(self):
        # |p| grid for the snapshot/fit evaluations: [1e-2, 30] (the physically relevant regime;
        # p^2 f weight is negligible beyond -- the fit window's max of 100 is an empty tail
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
        t_points = self.cfg.evaluation.t_points
        if t_points:
            targets = sorted(float(t) for t in t_points)
        else:
            # a full best march commits O(10^3) steps; walking each one is evaluation overkill
            ts_all = list(self.trajectory.logxs)
            idx = torch.linspace(0, len(ts_all) - 1, min(48, len(ts_all))).round().long().tolist()
            targets = [ts_all[i] for i in dict.fromkeys(idx)]
        Ns = self.cfg.training.batchsize
        nsamples = int(self.cfg.evaluation.nsamples)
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

    # BEST Fig 2 (right/massive panel), reported on a subrange of the paper's grid
    # (arXiv:2603.28848 Sec. V.A runs q in [0.1, 50]): beyond y ~ 20 the rate is ~1e-11 of its peak
    # and the figure carries noise only. Must stay identical to P_MAX/N_GRID in
    # paper/best_baseline.py so beans' and BEST's y arrays match element-wise and the paper figure
    # never interpolates.
    _COLLISION_P_MIN = 0.1
    _COLLISION_P_MAX = 20.0
    _COLLISION_N_GRID = 100
    # The semi-analytical integral's own internal (p2,p3,p4) integration domain, fixed absolutely
    # rather than tied to _COLLISION_P_*: momentum-conservation partners for a p1 in the reported
    # range run past both ends, and truncating there undercounts them. Kept no WIDER than needed --
    # at fixed n a wider domain is a coarser grid.
    _ANALYTIC_P_MIN = 1e-6
    _ANALYTIC_P_MAX = 50.0
    # The only two discretized axes (the angular integral is closed-form): n_F the partner axis
    # (p4 backward / p2 forward), n_sub the t-substitution axis (p3, shared by both branches) that
    # resolves the p3=p1 kink -- see experiments/best/analytic.py's module docstring.
    _ANALYTIC_N_F = 800
    _ANALYTIC_N_SUB = 800
    # the learned-f curve walks the same (n_sub, n_F) grid through the mixture's log_prob, so it
    # needs tighter p1 chunking than f0's closed form
    _ANALYTIC_FIT_P1_CHUNK = 1
    # denser re-evaluation of the same curve, drawn as a smooth line; the ratio panels still divide
    # by the on-grid one, so this never enters a comparison
    _ANALYTIC_N_PLOT = 300

    @torch.no_grad()
    def _eval_collision(self):
        """BEST Fig 2: |C[f](p)| at t=0 (the pretrained sigmoid boundary fit), swept over
        evaluation.nsamples_collision MC budgets, plus the paper's Sec IV semi-analytical benchmark
        curve (independent of nsamples -- computed once). Each MC total is drawn in chunks capped at
        collision.nsamples (via get_collision_breakdown's accumulate) to bound memory."""
        nsamples_list = self.cfg.evaluation.nsamples_collision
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

        # semi-analytical overlay (Sec IV), on the CLOSED-FORM f0: this curve is the reference for
        # beans' own MC and for any other solver plotted against it, so it must not carry the
        # pretrain fit error. f_fn also makes it independent of `particle`'s prepared state.
        multiplicity = self.bath.process_list_by_particle[0][0].multiplicity

        def analytic_on(grid, f_fn=f0, p1_chunk=2):
            net = analytic_collision_2to2(
                grid,
                particle,
                self.rho0,
                mass=float(self.cfg.model.mass),
                coupling=float(self.cfg.model.coupling),
                multiplicity=multiplicity,
                p_min=self._ANALYTIC_P_MIN,
                p_max=self._ANALYTIC_P_MAX,
                n_F=self._ANALYTIC_N_F,
                n_sub=self._ANALYTIC_N_SUB,
                p1_chunk=p1_chunk,
                f_fn=f_fn,
            )
            return {"y": grid.detach().cpu(), "net": net.detach().cpu()}

        out["analytic"] = analytic_on(y)  # on-grid: the reference the ratio panels divide by
        y_dense = (
            10
            ** torch.linspace(
                math.log10(self._COLLISION_P_MIN),
                math.log10(self._COLLISION_P_MAX),
                self._ANALYTIC_N_PLOT,
            )
        ).to(self.device)
        out["analytic_dense"] = analytic_on(y_dense)  # off-grid: drawn as a line, never compared
        # same quadrature on the LEARNED f -- the quantity beans' MC estimates, so its offset from
        # `analytic` is the pretrain fit error expressed in C. f_fn=None re-`prepare`s the particle
        # internally, so this must come after the MC loop.
        out["analytic_fit"] = analytic_on(y, f_fn=None, p1_chunk=self._ANALYTIC_FIT_P1_CHUNK)
        return out

    def _save_collision_npz(self, wall_s):
        """Paper artefacts: one npz per collision curve in evaluation.collision_npz_dir, in
        paper/best_baseline.npz's format (p, C, C_std, meta). No-op when the key is null."""
        if not self.cfg.save or not self.is_master:
            return
        npz_dir = self.cfg.evaluation.collision_npz_dir
        if not npz_dir or not self.collision_data:
            return
        try:
            sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()[:7]
        except (subprocess.CalledProcessError, FileNotFoundError):
            sha = "unknown"

        meta_common = dict(
            source="beans experiments/best, config best_2to2_collision",
            beans_git_sha=sha,
            exp_name=self.cfg.exp_name,
            run_name=os.path.basename(self.cfg.run_dir),
            run_idx=self.cfg.run_idx,
            seed=self.cfg.seed,
            p_min=self._COLLISION_P_MIN,
            p_max=self._COLLISION_P_MAX,
            n_grid=self._COLLISION_N_GRID,
            mass=float(self.cfg.model.mass),
            coupling=float(self.cfg.model.coupling),
            multiplicity=self.bath.process_list_by_particle[0][0].multiplicity,
            f0="1/(1+exp((p-3)/2))",
            M_squared="coupling**2",
            # beans evaluates C on its LEARNED fit to f0, BEST on a log-grid interpolation of it;
            # this is the relative L2 of the fit, i.e. the honest size of beans' IC mismatch.
            pretrain_rel_l2=getattr(self, "pretrain_gate_rel", None),
            dtype=str(torch.get_default_dtype()).removeprefix("torch."),
            device=str(self.device),
            wall_s=round(wall_s, 1),
        )

        chunk_nsamples = int(self.cfg.collision.nsamples)
        analytic_meta = dict(
            analytic_p_min=self._ANALYTIC_P_MIN,
            analytic_p_max=self._ANALYTIC_P_MAX,
            n_F=self._ANALYTIC_N_F,
            n_sub=self._ANALYTIC_N_SUB,
            f_source="closed-form f0 (experiments/best/initial.py), NOT the learned fit",
            note="Sec IV semi-analytical benchmark (experiments/best/analytic.py); "
            "deterministic quadrature, so C_std is absent by design. Evaluated on the exact "
            "f0, so the MC curves' deviation from it includes the pretrain fit error "
            "(pretrain_rel_l2) on top of the MC error.",
        )
        meta_by_key = {
            "analytic": analytic_meta,
            "analytic_dense": dict(analytic_meta, off_grid="line only; never divided into"),
            "analytic_fit": dict(
                analytic_meta,
                f_source="the LEARNED fit (particle.get_f), NOT the closed-form f0",
                note="Same quadrature as `analytic`, on beans' pretrained f. The difference "
                "between the two IS the pretrain fit error expressed in C, and is what beans' "
                "MC residual converges to as nsamples grows.",
            ),
        }
        for ns in (k for k in self.collision_data if not isinstance(k, str)):
            per_chunk = min(int(ns), chunk_nsamples)
            accumulate = -(-int(ns) // per_chunk)
            meta_by_key[ns] = dict(
                nsamples_per_chunk=per_chunk,
                accumulate=accumulate,
                nsamples_drawn=per_chunk * accumulate,
                note="C_std is the 1-sigma standard error of the mean of the inner MC; it carries "
                "no estimate of the outer learned-f error (see pretrain_rel_l2).",
            )

        out_dir = os.path.join(self.cfg.base_dir, npz_dir)
        for path in write_collision_npz(out_dir, self.collision_data, meta_common, meta_by_key):
            LOGGER.info(f"Wrote collision npz {path}")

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

    def plot_training(self):
        self._render_plots(
            dict(
                train_loss=self.train_loss,
                val_loss=self.val_loss,
                train_lr=self.train_lr,
                train_metrics=self.train_metrics,
                march_t=self.march_t,
                telemetry=self.telemetry,
                setpoints=self._eval_setpoints(),
                n_start=self.n_start,
                e_start=self.e_start,
            ),
            "Creating training plots",
        )

    def plot(self):
        self._render_plots(
            dict(
                eval_t=self.eval_t,
                xdependence=self.xdependence,
                collision_data=getattr(self, "collision_data", {}),
            )
        )
