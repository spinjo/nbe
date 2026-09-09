"""BEST benchmark: H=0 thermalization-in-a-box, marched in physical time t (the Boltzmann eq loses
its clock at H=0, so t takes logx's place in the generic step-size machinery). Only the boundary
condition (sigmoid, not equilibrium) and the bath (StaticBox, no Hubble) are new."""

import math
import time

import numpy as np
import torch

from beans.conditioning import ConditionPrior, LogAxis
from beans.distributed import broadcast_
from beans.logger import LOGGER
from beans.pretrain import pretrain_batches
from experiments.base_experiment import BaseExperiment, apply_species_spec
from experiments.best.analytic import analytic_collision_2to2
from experiments.best.export import (
    COLLISION_N_GRID,
    COLLISION_P_MAX,
    COLLISION_P_MIN,
    save_collision_npz,
)
from experiments.best.initial import f0, sigmoid_target, warm_start_eta
from experiments.best.plots import PROC_LABELS, eval_plotter, train_plotter
from experiments.eval_utils import (
    collision_breakdown_features,
    learned_vals,
    phi_fit,
    process_labels,
    record_feature,
    xdependence_point,
)
from experiments.march_experiment import MarchingExperiment
from experiments.pretrain import enforce_pretrain_gate

# the semi-analytical quadrature's own (p2, p3, p4) domain: partners of a reported p1 run past both
# ends of COLLISION_P_*, but no wider than needed -- at fixed n a wider domain is a coarser grid
ANALYTIC_P_MIN = 1e-6
ANALYTIC_P_MAX = 50.0
# the only two discretized axes (the angular integral is closed-form): n_F the partner axis, n_sub
# the t-substitution axis that resolves the p3=p1 kink -- see best/analytic.py
ANALYTIC_N_F = 800
ANALYTIC_N_SUB = 800
ANALYTIC_N_PLOT = 300  # denser re-evaluation drawn as a line; never divided into


def snapshot_times(t_max):
    """5 evenly spaced snapshot t's; at t_max=2e4 the paper's (0, 5e3, 1e4, 1.5e4, 2e4)."""
    return [i * float(t_max) / 4 for i in range(5)]


class BestThermalizationExperiment(MarchingExperiment):
    _train_plotter = staticmethod(train_plotter)
    _eval_plotter = staticmethod(eval_plotter)
    _MARCH_REF_ATTRS = (*MarchingExperiment._MARCH_REF_ATTRS, "n_start_lam", "e_start_lam")
    CLOCK = "t"
    CLOCK_FMT = ".3e"
    CLOCK_LABEL = r"$t$ (physical time)"
    LOG_CLOCK = False
    RELIC_METER = False  # thermalizing box: no equilibrium reference until it has thermalized

    def init_physics_pre(self):
        m = self.cfg.model
        p0 = apply_species_spec(self.cfg.particles.modules[0], m)
        # >0 turns on the continuous coupling axis and the MLP head, 0 keeps the direct params
        width = float(m.log_coupling_width)
        self.condition_prior = ConditionPrior(coupling=LogAxis(width) if width > 0.0 else None)
        p0.condition_dim = self.condition_prior.dim

    def init_physics_post(self):
        self.collision_data = {}  # filled by evaluate(); empty when the collision eval is skipped
        self.bath = self._make_bath(self.particles, condition_prior=self.condition_prior)
        self._init_march()
        self.eval_couplings = self._couplings(self.eval_conditions)
        self.gate_couplings = self._couplings(self.gate_conditions)
        # more than one process on the observed particle means a number-changing bath (2<->3)
        self.number_changing = len(self.bath.process_list_by_particle[0]) > 1

        # one (K,) row per committed step -> coupling.pdf
        self.march_n_lam, self.march_e_lam, self.march_T_lam = [], [], []
        self.n_start_lam = self.e_start_lam = None
        self.gate_rel_by_coupling, self.gate_val_by_coupling = [], []
        self.pretrain_rel_l2 = None  # measured L2(y^2 f, y^2 f0); never overloaded by the val veto
        self.pretrain_val_failed = False

    def _clock_range(self):
        return 0.0, float(self.cfg.evolution.t_max)

    def _condition_counts(self):
        return {"coupling": int(self.cfg.evaluation.num_couplings)}, None

    def _couplings(self, condition):
        """The coupling each condition row stands for: |M|^2 = coupling^2 * the axis factor."""
        g = float(self.cfg.model.coupling)
        if "coupling" not in self.condition_prior:
            return [g] * condition.shape[0]
        return [g * float(v) ** 0.5 for v in self.condition_prior.value("coupling", condition)]

    def make_batch(self):
        """Fit BEST's non-thermal f0, not the equilibrium occupancy every other experiment uses."""
        return pretrain_batches(
            self.particles,
            self.condition0,
            self.cfg.training.batchsize,
            self.condition_prior,
            sigmoid_target,
        )

    def _pretrain_prepare(self):
        super()._pretrain_prepare()
        warm_start_eta(self.particles[0], self.condition0)

    @torch.no_grad()
    def _boundary_metrics(self):
        """Per gate control point: (relative L2 of y^2 f vs y^2 f0, g-weighted val loss, g-weighted
        val MAE) on the deterministic grid; leaves the particle prepared at condition0. f0 is
        coupling-independent, so a conditional net must reproduce it at every condition."""
        particle = self.particles[0]
        particle.set_logx(self.logx0)
        y = self.val_grids[0]
        f_ref = f0(y)
        target = y**2 * f_ref
        denom = target.square().sum().sqrt().clamp(min=particle.tiny)
        rels, vals, maes = [], [], []
        for i in range(self.gate_conditions.shape[0]):
            particle.prepare(self.gate_conditions[i : i + 1])
            f = particle.get_f(y.unsqueeze(0)).squeeze(0)
            # the early-stop meter lives in the particle's tilted units so it tracks the training
            # objective, while the L2 gate stays in number units; g_weight reads the live row mass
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
        n = particle.get_number_density().detach().cpu().numpy()
        e = particle.get_energy_density().detach().cpu().numpy()
        T = None
        if with_fit:
            # (K, G): the particle carries a per-row mass, so the grid needs the same row axis;
            # 128 points is enough for the 2-parameter BE fit run on every committed step
            y = self._snapshot_grid(128).unsqueeze(0).expand(self.eval_conditions.shape[0], -1)
            f, energy = particle.get_f(y), particle.get_energy(y)
            T = [
                phi_fit(f[i], energy[i], 1.0, particle.sign)["temperature"]
                for i in range(f.shape[0])
            ]
        particle.prepare(self.condition0)
        return n, e, T

    @torch.no_grad()
    def validate(self):
        # the worst control point, not the mean: gate_val_tol applies the same reduction
        self.particles.eval()
        _, vals, maes = self._boundary_metrics()
        i = int(np.argmax(vals))
        return self._record_validation(vals[i], maes[i])

    def _check_pretrain_gate(self):
        # gate on the L2 residual to f0, not n/n_eq: the gas has no well-defined T until it
        # thermalizes, so there is no equilibrium reference here
        def evaluate():
            self.gate_rel_by_coupling, self.gate_val_by_coupling, _ = self._boundary_metrics()
            rel = max(self.gate_rel_by_coupling)
            # freshly measured, not val_loss[-1]: a retry must be judged on the basin it landed in
            val_now = max(self.gate_val_by_coupling)
            val_min = min(self.val_loss) if self.val_loss else float("nan")
            # the L2 residual is blind to bad natgrad basins; the val-loss floor separates them
            val_tol = self.cfg.pretrain.gate_val_tol
            val_fail = val_tol is not None and val_now >= float(val_tol)
            self.pretrain_rel_l2 = rel
            self.pretrain_val_failed = val_fail
            lam_worst = self.gate_couplings[int(np.argmax(self.gate_rel_by_coupling))]
            worst = (
                f" worst over {len(self.gate_couplings)} couplings (lambda={lam_worst:.3g})"
                if self.condition_prior.dim
                else ""
            )
            val_txt = f", tol={float(val_tol):.3e}" if val_tol is not None else ""
            desc = (
                f"Pretrain gate at t=0: relative L2(y^2 f, y^2 f0)={rel:.2%}{worst} "
                f"(tol={float(self.cfg.pretrain.gate_tol):.2%}) "
                f"val_loss(now={val_now:.3e}, hist_min={val_min:.3e}{val_txt})"
            )
            return (math.inf if val_fail else rel), desc

        def retrain():
            if self.cfg.pretrain.reinit_on_retry:  # the reinit wiped the eta correction; redo it
                warm_start_eta(self.particles[0], self.condition0)
            BaseExperiment.train(self)  # the x0 fit alone, not the gate/march template

        enforce_pretrain_gate(
            self,
            evaluate,
            retrain,
            fail_hint="boundary condition did not match the sigmoid IC; refusing to march",
        )

    def post_pretrain(self):
        super().post_pretrain()
        if self.condition_prior.dim:  # the x0 anchors coupling.pdf divides by
            self.n_start_lam, self.e_start_lam, _ = self._meters_by_coupling()

    def _record_start(self):
        LOGGER.info(f"Marching from n_start={self.n_start:.3e}, e_start={self.e_start:.3e}")

    def _append_march_curves(self, t, dt, state):
        if self.condition_prior.dim:  # per-coupling meters for coupling.pdf
            n_lam, e_lam, T_lam = self._meters_by_coupling(with_fit=True)
            self.march_n_lam.append(n_lam)
            self.march_e_lam.append(e_lam)
            self.march_T_lam.append(T_lam)

    def _evaluate(self):
        LOGGER.info(f"Evaluating {len(self.trajectory.logxs)} recorded states")
        self.eval_x, self.xdependence = self._eval_xdependence()
        t_collision = time.time()
        self.collision_data, drawn_nsamples = self._eval_collision()
        save_collision_npz(self, drawn_nsamples, time.time() - t_collision)

    def _log_grid(self, p_min, p_max, n_grid):
        return torch.logspace(math.log10(p_min), math.log10(p_max), n_grid, device=self.device)

    def _snapshot_grid(self, n_grid=None):
        # log-spaced [1e-2, 30]: beyond that the p^2 f weight is negligible, and the log spacing
        # resolves the low-p Bose pile-up
        n_grid = self.cfg.evaluation.grid_size if n_grid is None else n_grid
        return self._log_grid(1e-2, 30.0, n_grid)

    def _eval_logxs(self):
        # a full best march commits O(10^3) steps; walking each one is evaluation overkill
        ts_all = list(self.trajectory.logxs)
        idx = torch.linspace(0, len(ts_all) - 1, min(48, len(ts_all))).round().long().tolist()
        return [ts_all[i] for i in dict.fromkeys(idx)]

    @torch.no_grad()
    def _eval_xdependence(self):
        """phi4-style feature walk over the trajectory: fitted (T, mu) approach to the BE endpoint,
        conservation meters, moments, and the MC collision rates incl. per-process sizes."""
        particle = self.particles[0]
        Ns = self.cfg.training.batchsize
        nsamples = int(self.cfg.evaluation.nsamples)
        y_grid = self._snapshot_grid()
        eval_t, feats = [], {}
        LOGGER.info("Evaluation walk (t, T_fit, mu_fit, N/N0, E/E0, |C|):")
        # at condition0 only; the coupling axis comes off the march, not this walk
        for target in self._eval_logxs():
            t = self.trajectory.restore_nearest(target)
            if eval_t and t <= eval_t[-1]:  # neighboring targets snapped to the same state
                continue
            eval_t.append(t)
            # (T, mu) come off the Phi slope alone, so they are the gas' own even though
            # particle.temperature is only best/'s momentum unit: the BE endpoint as t -> inf
            point = xdependence_point(particle, y_grid, self.n_start, self.e_start)
            for key in ("n_eq", "n_over_n_eq", "m_over_T"):
                del point[key]  # no equilibrium reference in the box, and m/T is fixed at H=0
            # re-prepare at B=Ns for the collision (phi4 pattern); y sampled from the particle
            particle.prepare(self.condition0.expand(Ns, -1))
            y_s = broadcast_(particle.sample(1)[0].reshape(-1).detach())  # shared across ranks
            bd, per = self.bath.get_collision_breakdown(y_s, nsamples, ip=0)
            for k, v in point.items():
                record_feature(feats, k, v)
            collision_breakdown_features(
                feats,
                bd,
                self.bath.get_hubble().mean().item(),
                per_process=per if len(per) > 1 else None,
                labels=process_labels(self.bath, by_repr=PROC_LABELS),
            )
            LOGGER.info(
                f"  t={t:.3e}  T_fit={point['temperature']:.4f}  "
                f"mu_fit={point['chem_potential']:+.4f}  "
                f"N/N0={point['n_over_n_start']:.4f}  "
                f"E/E0={point['e_over_e_start']:.4f}  |C|={bd.net.abs().mean().item():.2e}"
            )
        self.trajectory.restore_nearest(self.logx0)  # leave it at the boundary
        return eval_t, [feats]

    @torch.no_grad()
    def _eval_collision(self):
        """BEST Fig 2: ({curve key -> |C[f](p)| at t=0}, {MC budget -> samples drawn}), swept
        over evaluation.nsamples_collision, plus -- for 2->2 only -- the semi-analytical benchmark.

        Each MC total is drawn in chunks capped at collision.nsamples to bound memory, so a budget
        that is not a multiple of the chunk size is rounded up; the requested budget stays the key,
        and the drawn count is what the npz meta reports."""
        nsamples_list = self.cfg.evaluation.nsamples_collision
        if not nsamples_list:
            return {}, {}
        particle = self.particles[0]
        self.trajectory.restore_nearest(self.logx0)  # the t=0 boundary condition
        y = self._log_grid(COLLISION_P_MIN, COLLISION_P_MAX, COLLISION_N_GRID)
        # at condition0, which is what the semi-analytical overlay and the npz meta are stamped with
        particle.prepare(self.condition0.expand(COLLISION_N_GRID, -1))
        chunk_nsamples = int(self.cfg.collision.nsamples)
        out, drawn_nsamples = {}, {}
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
            bd, _ = self.bath.get_collision_breakdown(y, per_chunk, ip=0, accumulate=accumulate)
            # keyed by the requested budget: two entries can round up to the same drawn count, and
            # keying by that would silently drop one curve's MC work and one npz
            out[requested] = {
                "y": y.detach().cpu(),
                "net": bd.net.detach().cpu(),
                "net_std": bd.net_std.detach().cpu(),
            }
            drawn_nsamples[requested] = drawn

        # analytic.py implements the benchmark for 2->2 only; plots.py's data.get("analytic") and
        # paper/best_collision.py's sigma_bar both degrade gracefully without it
        if self.number_changing:
            return out, drawn_nsamples

        # semi-analytical overlay on the closed-form f0: as the reference every MC curve is judged
        # against, it must not carry the pretrain fit error. The mass comes off the live particle.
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
                p_min=ANALYTIC_P_MIN,
                p_max=ANALYTIC_P_MAX,
                n_F=ANALYTIC_N_F,
                n_sub=ANALYTIC_N_SUB,
                p1_chunk=p1_chunk,
                f_fn=f_fn,
            )
            return {"y": grid.detach().cpu(), "net": net.detach().cpu()}

        out["analytic"] = analytic_on(y)  # on-grid: the reference the ratio panels divide by
        y_dense = self._log_grid(COLLISION_P_MIN, COLLISION_P_MAX, ANALYTIC_N_PLOT)
        out["analytic_dense"] = analytic_on(y_dense)
        # the same quadrature on the learned f, so its offset from `analytic` is the pretrain fit
        # error expressed in C. f_fn=None re-prepares the particle, so this follows the MC loop, and
        # walking the grid through the mixture needs tighter p1 chunking than f0's closed form.
        out["analytic_fit"] = analytic_on(y, f_fn=None, p1_chunk=1)
        return out, drawn_nsamples

    @torch.no_grad()
    def _eval_setpoints(self):
        # restore_nearest snaps each target to the closest committed step; the keys are snapped
        if not self.trajectory.logxs:
            return {}
        particle = self.particles[0]
        y = self._snapshot_grid()
        y_host = y.detach().cpu()
        out = {}
        for target in snapshot_times(self.logx_max):
            t = self.trajectory.restore_nearest(target)  # the snapped time
            _, vals = learned_vals(particle, y)
            out[t] = {"y": y_host, **vals}
        self.trajectory.restore_nearest(self.logx0)  # leave it at the boundary
        return out

    def _training_plot_extra(self):
        return dict(
            number_changing=self.number_changing,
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
        )

    def _plot_extra(self):
        return dict(
            collision_data=self.collision_data,
            couplings=self.eval_couplings,
            number_changing=self.number_changing,
        )
