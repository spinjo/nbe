"""BEST benchmark: H=0 thermalization-in-a-box, static march in physical time t (no logx/Hubble; the
Boltzmann eq loses its clock at H=0, so t replaces logx as beans' march variable). Reuses beans'
ODEStepper/natgrad/pretrain stack wholesale via experiments/utils.py; only the boundary condition
(sigmoid, not equilibrium) and the bath (StaticBox, no Hubble) are new."""

import math
import os
import time

import numpy as np
import torch
from hydra.utils import instantiate

from beans.conditioning import ConditionPrior, LogAxis
from beans.distributed import broadcast_
from beans.logger import LOGGER
from beans.ode import ParameterTrajectory
from beans.pretrain import validation_grid
from beans.telemetry import Telemetry
from experiments.base_experiment import BaseExperiment
from experiments.best.analytic import analytic_collision_2to2
from experiments.best.export import write_collision_npz
from experiments.best.initial import f0, sigmoid_pretrain_closure, warm_start_eta
from experiments.best.plots import PROC_LABELS, plotter, setpoint_vals, snapshot_times
from experiments.eval_utils import (
    collision_breakdown_features,
    phi_fit,
    process_labels,
    record_feature,
)
from experiments.utils import (
    build_stepper,
    committed_clock,
    enforce_pretrain_gate,
    git_sha,
    log_step,
    madnis_pretrain,
    make_controller,
    make_scheme,
    reinit_pretrain_particles,
    report_floor_commits,
    run_march,
)


def _gate_val_fail(val_final, val_tol):
    """True if the pretrain val-loss floor gate should reject this basin (val_tol=None -> off)."""
    return val_tol is not None and val_final >= float(val_tol)


class BestThermalizationExperiment(BaseExperiment):
    _plotter = staticmethod(plotter)
    _MARCH_REF_ATTRS = ("n_start", "e_start", "n_start_lam", "e_start_lam")

    def init_physics_pre(self):
        m = self.cfg.model
        p0 = self.cfg.particles.modules[0]
        p0.is_boson = m.is_boson
        p0.mass = m.mass
        p0.mass0 = m.mass0
        p0.temperature = m.temperature
        p0.dofs = m.dofs
        # width is in decades of coupling^2, the flat rate factor; >0 turns on the condition input
        # and the MLP head, 0 drops the axis and keeps the direct params. coupling_support > 0 makes
        # the axis discrete on the eval grid, so the pin rows split per control point instead of
        # pinning the prior average (see beans/conditioning.py)
        width = float(m.log_coupling_width)
        self.condition_prior = ConditionPrior(
            coupling=LogAxis(width, support=int(m.coupling_support or 0)) if width > 0.0 else None
        )
        p0.condition_dim = self.condition_prior.dim

    def init_physics_post(self):
        particle = self.particles[0]
        self.collision_data = {}  # filled by evaluate(); empty when the collision eval is skipped
        self.collision_meta = {}  # per-curve chunking, recorded as it runs (never re-derived)
        self.bath = instantiate(
            self.cfg.bath,
            particles=self.particles,
            condition_prior=self.condition_prior,
            madnis=self.cfg.collision.madnis,
            allocate_dynamic=self.cfg.collision.allocate_dynamic,
        )
        n_lam = int(self.cfg.evaluation.num_couplings)
        assert not self.condition_prior.dim or n_lam % 2 == 1, (
            f"evaluation.num_couplings must be odd so both grids contain condition=0, got {n_lam}"
        )
        grid_kw = {"device": self.device, "dtype": self.dtype}
        self.eval_conditions = self.condition_prior.eval_grid(n_lam, **grid_kw)
        self.gate_conditions = self.condition_prior.gate_grid(n_lam, **grid_kw)
        self.eval_couplings = self._couplings(self.eval_conditions)
        self.gate_couplings = self._couplings(self.gate_conditions)

        # number-changing bath (2<->3) <=> more than one process on the observed particle; the BE
        # endpoint fit, the N/N0 labels and the analytic reference all key off this
        self.number_changing = len(self.bath.process_list_by_particle[0]) > 1
        self.trajectory = ParameterTrajectory(particle)
        self.scheme = make_scheme(self.cfg)
        self.controller = make_controller(self.cfg, self.scheme)
        # validation_grid is z = y/T; f0 and every boundary metric live in absolute momentum
        self.val_grid = validation_grid(self.cfg.evaluation.grid_size).to(self.device) * float(
            particle.temperature
        )
        self.t0 = 0.0
        self.t_max = float(self.cfg.evolution.t_max)
        # evolution.{dlogx,dlogx_min,dlogx_max,pi,...} are reused verbatim as the generic step-size
        # fields (run_march/build_stepper/make_controller hardcode those names); here they mean dt, not
        # dlog(m/T). t_max is best/'s own field (the march always starts at t0=0).

        self.march_t, self.march_n, self.march_e = [], [], []
        # one (K,) row per committed step -> coupling.pdf
        self.march_n_lam, self.march_e_lam, self.march_T_lam = [], [], []
        self.n_start_lam = self.e_start_lam = None
        self.gate_rel_by_coupling, self.gate_val_by_coupling = [], []
        self.n_start = None
        self.e_start = None
        self.pretrain_rel_l2 = None  # measured L2(y^2 f, y^2 f0); never overloaded by the val veto
        self.pretrain_val_failed = False
        self.telemetry = None  # Telemetry collector, built once _march() runs
        self.eval_t, self.xdependence = [], []

    def _couplings(self, condition):
        """The coupling each condition row stands for: |M|^2 = coupling^2 * the axis factor."""
        g = float(self.cfg.model.coupling)
        if "coupling" not in self.condition_prior:
            return [g] * condition.shape[0]
        return [g * float(v) ** 0.5 for v in self.condition_prior.value("coupling", condition)]

    @property
    def _pretrain_bs(self):
        return self.cfg.training.pretrain_batchsize or self.cfg.training.batchsize

    def make_closure(self):
        return sigmoid_pretrain_closure(
            self.particles, self.condition0, self._pretrain_bs, self.condition_prior
        )

    @torch.no_grad()
    def _boundary_metrics(self):
        """Per gate control point: (relative L2 of y^2 f vs y^2 f0, g-weighted val loss, g-weighted
        val MAE) on the deterministic grid; leaves the particle prepared at condition0. f0 is
        coupling-independent, so a conditional net must reproduce the same boundary condition at
        every condition."""
        particle = self.particles[0]
        particle.set_logx(0.0)
        y = self.val_grid
        f_ref = f0(y)
        target = y**2 * f_ref
        denom = target.square().sum().sqrt().clamp(min=particle.tiny)
        rels, vals, maes = [], [], []
        for i in range(self.gate_conditions.shape[0]):
            particle.prepare(self.gate_conditions[i : i + 1])
            f = particle.get_f(y.unsqueeze(0)).squeeze(0)
            # early-stop meter in the particle's tilted units (g_weight == y^2 at p=1), so it tracks
            # the g-weighted training objective; the L2 gate stays in number units.
            # Inside the loop: g_weight reads self.mass, which is (B,) from the live prepare.
            gw = particle.g_weight(y)
            rels.append(float(((y**2 * f - target) ** 2).sum().sqrt() / denom))
            val, mae = self._residual_metrics(gw * f - gw * f_ref)
            vals.append(val)
            maes.append(mae)
        particle.prepare(self.condition0)
        return rels, vals, maes

    @torch.no_grad()
    def _meters_by_coupling(self, with_fit=False):
        """(n, e, T_fit) over the eval coupling grid at the live state, by exact quadrature; leaves
        the particle prepared at condition0. T_fit is the BE-fit temperature, None unless asked."""
        particle = self.particles[0]
        particle.prepare(self.eval_conditions)
        n = particle.get_number_density().detach().cpu().numpy().copy()
        e = particle.get_energy_density().detach().cpu().numpy().copy()
        T = None
        if with_fit:
            # (K, G): the particle is prepared at K rows, so its per-row mass needs a grid with the
            # same row axis
            y = (
                self._snapshot_grid(self._MARCH_GRID_SIZE)
                .unsqueeze(0)
                .expand(self.eval_conditions.shape[0], -1)
            )
            f, energy = particle.get_f(y), particle.get_energy(y)
            T = [
                phi_fit(f[i], energy[i], 1.0, particle.sign, form="log")["temperature"]
                for i in range(f.shape[0])
            ]
        particle.prepare(self.condition0)
        return n, e, T

    @torch.no_grad()
    def validate(self, step):
        # WORST control point, not the mean: the boundary condition has to hold at every one, and
        # gate_val_tol applies the same reduction. Identical at num_couplings=1.
        self.particles.eval()
        _, vals, maes = self._boundary_metrics()
        i = int(np.argmax(vals))
        return self._record_validation(step, vals[i], maes[i])

    def train(self):
        particle = self.particles[0]
        particle.set_logx(0.0)
        warm_start_eta(particle, self.condition0)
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
            # the boundary condition must hold at EVERY control point, so gate on the worst one
            self.gate_rel_by_coupling, self.gate_val_by_coupling, _ = self._boundary_metrics()
            rel = max(self.gate_rel_by_coupling)
            particle.prepare(self.condition0)
            self.n_start = particle.get_number_density().mean().item()
            self.e_start = particle.get_energy_density().mean().item()
            self.n_start_lam, self.e_start_lam, _ = self._meters_by_coupling()
            # both gates read the SAME freshly measured state: val_loss[-1] is up to
            # validate_interval iterations stale, and a retry must be judged on the basin it landed
            # in, not on wherever the last validation tick happened to fall.
            val_now = max(self.gate_val_by_coupling)
            val_min = min(self.val_loss) if self.val_loss else float("nan")
            # the L2-to-f0 residual is blind to bad natgrad basins (seed-fragile secular energy leak,
            # scan12): both clean and leaky seeds pass it at ~1e-4. The pretrain val loss floor
            # separates them by ~1-2 orders of magnitude, so gate on it too when a tol is set.
            val_tol = self.cfg.pretrain.gate_val_tol
            val_fail = _gate_val_fail(val_now, val_tol)
            # the two verdicts stay separate: `rel` is the measured L2 the npz reports, `val_fail`
            # is an independent veto. Only the value handed BACK to the gate merges them.
            self.pretrain_rel_l2 = rel
            self.pretrain_val_failed = val_fail
            lam_worst = self.gate_couplings[int(np.argmax(self.gate_rel_by_coupling))]
            worst = (
                ""
                if not self.condition_prior.dim
                else f" worst over {len(self.gate_couplings)} couplings (lambda={lam_worst:.3g})"
            )
            desc = (
                f"Pretrain gate at t=0: relative L2(y^2 f, y^2 f0)={rel:.2%}{worst} "
                f"(tol={float(self.cfg.pretrain.gate_tol):.2%}) "
                f"val_loss(now={val_now:.3e}, hist_min={val_min:.3e}"
                + (f", tol={float(val_tol):.3e}" if val_tol is not None else "")
                + ")"
            )
            return (math.inf if val_fail else rel), desc

        attempt = 0

        def retrain():  # reinit wipes the eta correction; redo it
            nonlocal attempt
            attempt += 1
            if self.cfg.pretrain.reinit_on_retry:
                reinit_pretrain_particles(self, attempt)
                warm_start_eta(self.particles[0], self.condition0)
            BaseExperiment.train(self)

        enforce_pretrain_gate(
            self,
            evaluate,
            retrain,
            fail_hint="boundary condition did not match the sigmoid IC; refusing to march",
        )

    def _march(self):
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
            condition0=self.condition0,
            telemetry=self.telemetry,
            ip=0,
            condition_prior=self.condition_prior,
        )
        # BEFORE the t_max gate: best_*_collision has no march, and its t=0 benchmark is exactly the
        # curve the trained flow has to be measured on -- plain and MadNIS-sampled at one budget is
        # the figure. The flow never touches the particles, so a skipped march is unaffected.
        madnis_pretrain(
            self.stepper, self.bath, self.cfg, logx0=self.t0, condition0=self.condition0
        )
        if self.t_max <= self.t0:
            LOGGER.info(f"Skipping march (t_max={self.t_max:.3g} <= t0={self.t0:.3g})")
            return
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
            condition0=self.condition0,
            telemetry=self.telemetry,
        )
        held = committed = floor_commits = 0
        for t_new, dt, last, slot in march:
            held_slot = slot.held
            particle.set_logx(
                t_new
            )  # inert (StaticParticle); kept for symmetry with run_march's API
            particle.prepare(self.condition0)
            n = particle.get_number_density().mean().item()
            e = particle.get_energy_density().mean().item()
            if not held_slot:  # a held slot's state sits at t, not t_new (see committed_clock), so
                # recording it would be a wrong n(t)/e(t), not just a mislabeled one
                self.march_t.append(t_new)
                self.march_n.append(n)
                self.march_e.append(e)
                if self.condition_prior.dim:  # per-coupling meters for coupling.pdf
                    n_lam, e_lam, T_lam = self._meters_by_coupling(with_fit=True)
                    self.march_n_lam.append(n_lam)
                    self.march_e_lam.append(e_lam)
                    self.march_T_lam.append(T_lam)
            self.telemetry.rec("n_over_n0", n / self.n_start)
            self.telemetry.rec("e_over_e0", e / self.e_start)
            self.telemetry.rec("dt", dt)
            log_step(LOGGER, self.telemetry, f"t={t_new:.3e}", last, tol=tol)
            self.telemetry.end_step(committed_clock(t_new, dt, held_slot))
            if held_slot:
                held += 1
            else:
                committed += 1
                floor_commits += slot.floor
        LOGGER.info(f"Finished marching {committed} committed steps ({held} held)")
        report_floor_commits(self.cfg, committed, floor_commits)

    @torch.no_grad()
    def evaluate(self):
        if self.trajectory is None or not self.trajectory.logxs:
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

    _MARCH_GRID_SIZE = 128  # per-step BE fit: 2 parameters, run on every committed step

    def _snapshot_grid(self, n_grid=None):
        # |p| grid for the snapshot/fit evaluations: [1e-2, 30] (the physically relevant regime;
        # p^2 f weight is negligible beyond -- the fit window's max of 100 is an empty tail
        # here). Log-spaced to resolve the low-p Bose pile-up.
        n_grid = self.cfg.evaluation.grid_size if n_grid is None else n_grid
        return (10 ** torch.linspace(-2, math.log10(30.0), n_grid)).to(self.device)

    @torch.no_grad()
    def _eval_xdependence(self):
        """phi4-style feature walk over the trajectory: fitted (T, mu) approach to the BE endpoint,
        conservation meters, moments, and the MC collision rates incl. per-process sizes."""
        if self.trajectory is None or not self.trajectory.logxs:
            return [], []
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
        eval_t, feats = (
            [],
            {},
        )  # at condition0 only; the coupling axis comes off the march, not this walk
        LOGGER.info("Evaluation walk (t, T_fit, mu_fit, N/N0, E/E0, |C|):")
        for target in targets:
            t = self.trajectory.restore_nearest(target, self.condition0)
            if eval_t and t <= eval_t[-1]:  # neighboring targets snapped to the same state
                continue
            eval_t.append(t)
            n = particle.get_number_density().mean().item()
            e = particle.get_energy_density().mean().item()
            # T=1 is best/'s momentum unit (there is no gas temperature until it thermalizes);
            # the fitted (T, mu) converge to the BE endpoint values as the box thermalizes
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
            particle.prepare(self.condition0.expand(Ns, -1))
            y_s = broadcast_(particle.sample(1)[0].reshape(-1).detach())  # shared across ranks
            bd, per = self.bath.get_collision_breakdown(y_s, nsamples, ip=0, by_process=True)
            for k, v in point.items():
                record_feature(feats, k, v)
            collision_breakdown_features(
                feats,
                bd,
                per_process=per if len(per) > 1 else None,
                labels=process_labels(self.bath, by_repr=PROC_LABELS),
            )
            LOGGER.info(
                f"  t={t:.3e}  T_fit={fit['temperature']:.4f}  "
                f"mu_fit={fit['chem_potential']:+.4f}  "
                f"N/N0={point['n_over_n_start']:.4f}  "
                f"E/E0={point['e_over_e_start']:.4f}  |C|={bd.net.abs().mean().item():.2e}"
            )
        self.trajectory.restore_nearest(
            self.t0, self.condition0
        )  # leave the particle at the boundary
        return eval_t, [feats]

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
        evaluation.nsamples_collision MC budgets, plus -- for 2->2 only -- the semi-analytical
        benchmark curve (independent of nsamples, computed once). Each MC total is drawn in chunks
        capped at collision.nsamples (via get_collision_breakdown's accumulate) to bound memory, so
        a budget that is not a multiple of the chunk size is ROUNDED UP; the curve is keyed,
        labelled and exported by the count actually drawn."""
        nsamples_list = self.cfg.evaluation.nsamples_collision
        if not nsamples_list:
            return {}
        particle = self.particles[0]
        self.trajectory.restore_nearest(
            self.t0, self.condition0
        )  # the pretrained (t=0) boundary condition
        n_grid = self._COLLISION_N_GRID
        y = (
            10
            ** torch.linspace(
                math.log10(self._COLLISION_P_MIN), math.log10(self._COLLISION_P_MAX), n_grid
            )
        ).to(self.device)
        # at condition0, which is what the semi-analytical overlay and the npz meta are stamped with
        particle.prepare(self.condition0.expand(n_grid, -1))  # B = n_grid
        chunk_nsamples = int(self.cfg.collision.nsamples)
        out = {}
        for requested in nsamples_list:
            requested = int(requested)
            per_chunk = min(requested, chunk_nsamples)
            accumulate = -(-requested // per_chunk)  # ceil division (beans/bath.py's own idiom)
            drawn = per_chunk * accumulate
            if drawn != requested:
                LOGGER.info(
                    f"Collision budget {requested} is not a multiple of the {per_chunk}-sample "
                    f"chunk; drawing (and reporting) {drawn}"
                )
            bd = self.bath.get_collision_breakdown(y, per_chunk, ip=0, accumulate=accumulate)
            # keyed by the REQUESTED budget: two entries can round up to the same drawn count, and
            # keying by that would silently drop one curve's MC work and one npz
            out[requested] = {
                "y": y.detach().cpu(),
                "net": bd.net.detach().cpu(),
                "net_std": bd.net_std.detach().cpu(),
            }
            self.collision_meta[requested] = dict(
                nsamples_drawn=drawn, nsamples_per_chunk=per_chunk, accumulate=accumulate
            )

        # analytic.py implements the benchmark for 2->2 only, so the number-changing bath has no
        # reference curve: its MC error is the whole story there (which is exactly what
        # paper/best_collision.py's sigma_bar reports, on both processes) and plots.py's
        # `data.get("analytic")` already degrades gracefully.
        if self.number_changing:
            return out

        # semi-analytical overlay on the CLOSED-FORM f0: this curve is the reference for beans' own
        # MC and for any other solver plotted against it, so it must not carry the pretrain fit
        # error. f_fn also makes it independent of `particle`'s prepared state. The mass comes off
        # the LIVE particle, so the reference describes the same physical system the MC ran on.
        multiplicity = self.bath.process_list_by_particle[0][0].multiplicity
        mass_phys = float(particle.get_mass().mean())

        def analytic_on(grid, f_fn=f0, p1_chunk=2):
            net = analytic_collision_2to2(
                grid,
                particle,
                self.condition0,
                mass=mass_phys,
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
        # the same quadrature on the LEARNED f, so its offset from `analytic` is the pretrain fit
        # error expressed in C. f_fn=None re-`prepare`s the particle internally, so this must come
        # after the MC loop.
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
        meta_common = dict(
            source=f"beans experiments/best, config {self.cfg.exp_name}",
            beans_git_sha=git_sha(),
            exp_name=self.cfg.exp_name,
            run_name=os.path.basename(self.cfg.run_dir),
            run_idx=self.cfg.run_idx,
            seed=self.cfg.seed,
            p_min=self._COLLISION_P_MIN,
            p_max=self._COLLISION_P_MAX,
            n_grid=self._COLLISION_N_GRID,
            mass=float(self.particles[0].get_mass().mean()),
            coupling=float(self.cfg.model.coupling),
            log_coupling_width=float(self.cfg.model.log_coupling_width),
            # every curve here is at condition=0 alone, i.e. `coupling` above; the run's other
            # points are recorded for provenance only (coupling.npz is the coupling-resolved view)
            run_eval_couplings=list(self.eval_couplings),
            # one entry per process on the observed particle: [2] for 2->2, [2, 3] for the 2->3
            # cannibal's two identical-particle slots (experiments/best/bath.py)
            multiplicities=[p.multiplicity for p in self.bath.process_list_by_particle[0]],
            f0="1/(1+exp((p-3)/2))",
            M_squared="coupling**2",
            # beans evaluates C on its LEARNED fit to f0, BEST on a log-grid interpolation of it;
            # this is the relative L2 of the fit, i.e. the honest size of beans' IC mismatch.
            pretrain_rel_l2=self.pretrain_rel_l2,
            pretrain_val_failed=bool(self.pretrain_val_failed),
            dtype=str(torch.get_default_dtype()).removeprefix("torch."),
            device=str(self.device),
            wall_s=round(wall_s, 1),
        )

        # the analytic entries are inert when the curves are absent (2->3): write_collision_npz only
        # looks meta up for keys `collision_data` actually holds
        analytic_meta = dict(
            analytic_p_min=self._ANALYTIC_P_MIN,
            analytic_p_max=self._ANALYTIC_P_MAX,
            n_F=self._ANALYTIC_N_F,
            n_sub=self._ANALYTIC_N_SUB,
            f_source="closed-form f0 (experiments/best/initial.py), NOT the learned fit",
            note="semi-analytical benchmark (experiments/best/analytic.py); "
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
                "between the two IS the pretrain fit error expressed in C. The MC path clamps "
                "every leg at f_eval_floor, so this is not the MC's own integrand.",
            ),
        }
        for ns, chunking in self.collision_meta.items():
            meta_by_key[ns] = dict(
                chunking,
                note="`nsamples` is the REQUESTED budget; `nsamples_drawn` is what the chunking "
                "rounded it up to (nsamples_per_chunk*accumulate). "
                "C_std is the 1-sigma standard error of the mean of the inner MC; it carries "
                "no estimate of the outer learned-f error (see pretrain_rel_l2).",
            )

        out_dir = os.path.join(self.cfg.base_dir, npz_dir)
        paths = write_collision_npz(
            out_dir,
            self.collision_data,
            meta_common,
            meta_by_key,
            prefix=self.cfg.evaluation.collision_npz_prefix,
        )
        for path in paths:
            LOGGER.info(f"Wrote collision npz {path}")

    @torch.no_grad()
    def _eval_setpoints(self):
        # learned distribution at the results.pdf snapshot times, at condition0; restore_nearest
        # snaps each
        # target to the closest committed step and the plotter re-derives the same list from cfg
        if self.trajectory is None or not self.trajectory.logxs:
            return {}
        particle = self.particles[0]
        z = self._snapshot_grid()
        out = {}
        for target in snapshot_times(self.t_max):
            t = self.trajectory.restore_nearest(target, self.condition0)  # returns the snapped time
            out[t] = setpoint_vals(particle, z)
        self.trajectory.restore_nearest(
            self.t0, self.condition0
        )  # leave the particle at the boundary
        return out

    def plot_training(self):
        self._render_plots(
            dict(
                train_loss=self.train_loss,
                val_loss=self.val_loss,
                train_lr=self.train_lr,
                train_metrics=self.train_metrics,
                march_t=self.march_t,
                number_changing=self.number_changing,
                telemetry=self.telemetry,
                setpoints=self._eval_setpoints(),
                n_start=self.n_start,
                e_start=self.e_start,
                couplings=self.eval_couplings,
                march_n_lam=self.march_n_lam,
                march_e_lam=self.march_e_lam,
                march_T_lam=self.march_T_lam,
                n_start_lam=self.n_start_lam,
                e_start_lam=self.e_start_lam,
                gate_couplings=self.gate_couplings,
                gate_rel_by_coupling=self.gate_rel_by_coupling,
                gate_val_by_coupling=self.gate_val_by_coupling,
            ),
            "Creating training plots",
        )

    def plot(self):
        self._render_plots(
            dict(
                eval_t=self.eval_t,
                xdependence=self.xdependence,
                collision_data=self.collision_data,
                couplings=self.eval_couplings,
                number_changing=self.number_changing,
            )
        )
