"""BEST benchmark: H=0 thermalisation in a box, marched in physical time t in logx's place, from a
sigmoid boundary condition instead of equilibrium."""

import math
import time

import numpy as np
import torch

from experiments.base_experiment import BaseExperiment, apply_species_spec
from experiments.eval_utils import learned_vals, phi_fit, validation_grid
from experiments.march_experiment import MarchingExperiment
from experiments.pretrain import enforce_pretrain_gate
from experiments.thermalisation.analytic import analytic_collision_2to2
from experiments.thermalisation.export import (
    COLLISION_N_GRID,
    COLLISION_P_MIN,
    save_collision_npz,
)
from experiments.thermalisation.plots import eval_plotter, train_plotter
from nbe.condition import ConditionPrior, LogAxis
from nbe.pretrain import TARGET_REL_FLOOR

ANALYTIC_N_DENSE = 300  # a smoother line for the figure; never divided into


def f0(y):
    """Non-thermal sigmoid initial distribution (BEST examples/2to2m1.py::init_f)."""
    return 1.0 / (1.0 + ((y - 3.0) / 2.0).exp())


@torch.no_grad()
def warm_start_eta(particle, condition0):
    """Rescale eta onto f0 by a* = int g dy / int g^2/t dy, the pretrain objective's minimizer."""
    particle.prepare(condition0)
    y = validation_grid().to(condition0) * particle.temperature
    t = particle.g_weight(y) * f0(y)
    t = t.clamp(min=TARGET_REL_FLOOR * t.max())
    g = particle.live_g(y)
    num, den = float(torch.trapezoid(g, y)), float(torch.trapezoid(g * g / t, y))
    particle.shift_corr(math.log(num / den))


class ThermalisationExperiment(MarchingExperiment):
    _train_plotter = staticmethod(train_plotter)
    _eval_plotter = staticmethod(eval_plotter)
    CLOCK = "t"
    CLOCK_FMT = ".3e"
    CLOCK_LABEL = r"$t$ (physical time)"
    LOG_CLOCK = False
    RELIC_METER = False  # no equilibrium reference until the box has thermalised

    def init_physics_pre(self):
        m = self.cfg.model
        p0 = apply_species_spec(self.cfg.particles.modules[0], m)
        width = float(m.log_coupling_width)  # 0 keeps the direct params
        self.condition_prior = ConditionPrior(coupling=LogAxis(width) if width > 0.0 else None)
        p0.condition_dim = self.condition_prior.dim

    def init_physics_post(self):
        self.bath = self._make_bath(self.particles, condition_prior=self.condition_prior)
        self._init_march()
        self.eval_couplings = self._couplings(self.eval_conditions)
        self.gate_couplings = self._couplings(self.gate_conditions)
        self.number_changing = any(n_in != n_out for n_in, n_out in self.bath.leg_counts)

        # one (K,) row per committed step, for coupling.pdf
        self.march_n_lam, self.march_e_lam, self.march_T_lam = [], [], []
        self.n_start_lam = self.e_start_lam = None
        self.gate_rel_by_coupling, self.gate_val_by_coupling = [], []

    def _clock_range(self):
        return 0.0, float(self.cfg.evolution.t_max)

    def _condition_counts(self):
        return {"coupling": int(self.cfg.evaluation.num_coupling)}, None

    def _couplings(self, condition):
        """The coupling each condition row stands for: |M|^2 = coupling^2 * the axis factor."""
        g = float(self.cfg.model.coupling)
        if "coupling" not in self.condition_prior:
            return [g] * condition.shape[0]
        return [g * float(v) ** 0.5 for v in self.condition_prior.value("coupling", condition)]

    def _boundary_target(self, particle, y):
        # weighted like fit_quantity: a plain y^2*f0 fits f0*E^(1-p) at p != 1 and fails the gate
        return particle.g_weight(y) * f0(y)

    def _pretrain_prepare(self):
        super()._pretrain_prepare()
        warm_start_eta(self.particles[0], self.condition0)

    @torch.no_grad()
    def _boundary_metrics(self):
        """Per gate row: rel. L2(y^2 f, y^2 f0), g-weighted val loss and MAE; ends at condition0."""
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
            gw = particle.g_weight(y)
            rels.append(float(((y**2 * f - target) ** 2).sum().sqrt() / denom))
            val, mae = self._residual_metrics(gw * f - gw * f_ref)
            vals.append(val)
            maes.append(mae)
        particle.prepare(self.condition0)
        return rels, vals, maes

    @torch.no_grad()
    def _meters_by_coupling(self, with_fit=False):
        """(n, e, T_fit) over the eval coupling rows, T_fit only if asked; ends at condition0."""
        particle = self.particles[0]
        particle.prepare(self.eval_conditions)
        n = particle.get_number_density().detach().cpu().numpy()
        e = particle.get_energy_density().detach().cpu().numpy()
        T = None
        if with_fit:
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
        # the worst row, as gate_val_tol
        _, vals, maes = self._boundary_metrics()
        i = int(np.argmax(vals))
        return self._record_validation(vals[i], maes[i])

    def _check_pretrain_gate(self):
        # the L2 residual to f0 gates; the val loss catches the bad natgrad basins L2 is blind to
        def evaluate():
            self.gate_rel_by_coupling, self.gate_val_by_coupling, _ = self._boundary_metrics()
            rel = max(self.gate_rel_by_coupling)
            val_now = max(self.gate_val_by_coupling)
            val_tol = self.cfg.pretrain.gate_val_tol
            val_fail = val_tol is not None and val_now >= float(val_tol)
            desc = (
                f"Pretrain gate at t=0: relative L2(y^2 f, y^2 f0) {rel:.2%}, val_loss "
                f"{val_now:.3e}, tol {float(self.cfg.pretrain.gate_tol):.2%}"
            )
            return (math.inf if val_fail else rel), desc

        def retrain():
            if self.cfg.pretrain.reinit_on_retry:  # the reinit wiped the eta correction
                warm_start_eta(self.particles[0], self.condition0)
            BaseExperiment.train(self)

        enforce_pretrain_gate(self, evaluate, retrain)

    def post_pretrain(self):
        super().post_pretrain()
        if self.condition_prior.dim:
            self.n_start_lam, self.e_start_lam, _ = self._meters_by_coupling()

    def _append_march_curves(self, t, dt, state):
        if self.condition_prior.dim:
            n_lam, e_lam, T_lam = self._meters_by_coupling(with_fit=True)
            self.march_n_lam.append(n_lam)
            self.march_e_lam.append(e_lam)
            self.march_T_lam.append(T_lam)

    def _evaluate(self):
        super()._evaluate()
        t_collision = time.time()
        curves, drawn_nsamples = self._eval_collision()
        save_collision_npz(self, curves, drawn_nsamples, time.time() - t_collision)

    def _log_grid(self, p_min, p_max, n_grid):
        return torch.logspace(math.log10(p_min), math.log10(p_max), n_grid, device=self.device)

    def _snapshot_grid(self, n_grid=None):
        # log spacing resolves the low-p Bose pile-up
        n_grid = self.cfg.evaluation.grid_size if n_grid is None else n_grid
        return self._log_grid(1e-2, 30.0, n_grid)

    def _eval_logxs(self):
        # a march commits O(10^3) steps; 48 resolve the relaxation
        ts_all = list(self.trajectory.logxs)
        idx = torch.linspace(0, len(ts_all) - 1, min(48, len(ts_all))).round().long().tolist()
        return [ts_all[i] for i in dict.fromkeys(idx)]

    @torch.no_grad()
    def _eval_collision(self):
        """BEST Fig 2 at t=0: ({budget or analytic key -> C[f](p)}, {budget -> samples drawn});
        budgets round up to whole collision.nsamples chunks."""
        nsamples_list = self.cfg.evaluation.nsamples_collision
        if not nsamples_list:
            return {}, {}
        particle = self.particles[0]
        self.trajectory.restore_nearest(self.logx0)
        p_max = self.cfg.evaluation.collision_p_max
        y = self._log_grid(COLLISION_P_MIN, p_max, COLLISION_N_GRID)
        particle.prepare(self.condition0.expand(COLLISION_N_GRID, -1))
        chunk_nsamples = int(self.cfg.collision.nsamples)
        out, drawn_nsamples = {}, {}
        for requested in nsamples_list:
            requested = int(requested)
            per_chunk = min(requested, chunk_nsamples)
            accumulate = -(-requested // per_chunk)
            bd, _ = self.bath.get_collision_breakdown(y, per_chunk, ip=0, accumulate=accumulate)
            # keyed by the requested budget: two budgets can round up to the same drawn count
            out[requested] = {
                "y": y.detach().cpu(),
                "net": bd.net.detach().cpu(),
                "net_std": bd.net_std.detach().cpu(),
            }
            drawn_nsamples[requested] = per_chunk * accumulate

        if self.bath.leg_counts != [(2, 2)]:
            return out, drawn_nsamples

        # on the closed-form f0, not the fit
        multiplicity = self.bath.process_list_by_particle[0][0].count
        mass = float(particle.get_mass().mean())
        coupling = float(self.cfg.model.coupling)

        def analytic_on(grid):
            net = analytic_collision_2to2(grid, f0, mass, coupling, multiplicity, particle.tiny)
            return {"y": grid.detach().cpu(), "net": net.detach().cpu()}

        out["analytic"] = analytic_on(y)
        y_dense = self._log_grid(COLLISION_P_MIN, p_max, ANALYTIC_N_DENSE)
        out["analytic_dense"] = analytic_on(y_dense)
        return out, drawn_nsamples

    @torch.no_grad()
    def _eval_setpoints(self):
        if not self.trajectory.logxs:
            return {}
        particle = self.particles[0]
        y = self._snapshot_grid()
        y_host = y.detach().cpu()
        out = {}
        # the paper's (0, 5e3, 1e4, 1.5e4, 2e4) at t_max=2e4, snapped to the committed steps
        for target in [i * self.logx_max / 4 for i in range(5)]:
            t = self.trajectory.restore_nearest(target)
            vals = learned_vals(particle, y)
            out[t] = {"y": y_host, **vals}
        self.trajectory.restore_nearest(self.logx0)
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
        return dict(number_changing=self.number_changing)
