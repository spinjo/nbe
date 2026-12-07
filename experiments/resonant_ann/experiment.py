"""Resonant annihilation (2103.01944 Sec. 5.1, DRAKE's VRES model): Dirac chi against one Dirac flavour f at the SM
temperature, chi chibar <-> f fbar through a narrow s-channel vector and chi f elastic, marched in logx = ln(x0 a)
from equilibrium at x0 = 10. model.variant picks chi as in forbidden_dm: fbe = learned f(p); nbe = kinetic
equilibrium at the bath T, mu learned (Eq. (9)); cbe = its own T and mu (Eqs. (10, 11)). Clock, readouts (Y, y,
Omega_chi h^2 per species) and stepping are forbidden_dm's; rho(delta) comes from rho_delta.csv (impl D8)."""

import json
import math

import numpy as np
import torch
from omegaconf import open_dict
from scipy.interpolate import CubicSpline

from beans.condition import ConditionPrior, LinearAxis
from experiments.base_experiment import apply_species_spec
from experiments.forbidden_dm.experiment import ForbiddenDMExperiment
from experiments.gstar import DOF, SMClock
from experiments.logger import LOGGER
from experiments.provenance import run_meta, save_npz

from .bath import partner_fermion
from .nbe import OMEGA_PER_Y, RHO_TABLE, MomentumTransferRate
from .plots import eval_plotter, train_plotter

TABLE_CARD = dict(
    m_gev=1000.0, r=0.4, gamma_t=1e-5
)  # the card rho_delta.csv was written for (nbe.write_rho_table)


class RhoOfDelta:
    """rho(delta) at (Omega_chi h^2)_nBE = 0.060 from RHO_TABLE: a cubic spline of ln rho through the nodes; per element
    of a tensor (a conditional march's rows) linear in torch on the spline resampled at d_delta, so rows need no host
    sync. Between the nodes near delta 0 the spline is off by <= 5e-4 in rho (2e-3 in Omega; impl Sr2 U1)."""

    def __init__(self, path=RHO_TABLE, d_delta=1e-5):
        d, rho = np.loadtxt(
            path, delimiter=",", comments="#", skiprows=2, usecols=(0, 1), unpack=True
        )
        self.bounds = (float(d[0]), float(d[-1]))
        self._spline = CubicSpline(d, np.log(rho))
        self.d_delta = float(d_delta)
        self._log_rho = self._spline(np.arange(d[0], d[-1] + 0.5 * d_delta, d_delta))
        self._tables = {}

    def __call__(self, delta):
        """rho at a float, or per element of a tensor delta (inside the table)."""
        if not torch.is_tensor(delta):
            assert self.bounds[0] <= delta <= self.bounds[1], (
                f"delta = {delta} outside the table {self.bounds}"
            )
            return float(np.exp(self._spline(delta)))
        key = (delta.device, delta.dtype)
        if key not in self._tables:
            self._tables[key] = torch.as_tensor(
                self._log_rho, device=delta.device, dtype=delta.dtype
            )
        table = self._tables[key]
        u = ((delta - self.bounds[0]) / self.d_delta).clamp(0, table.numel() - 1)
        i = u.floor().long().clamp(max=table.numel() - 2)
        return (table[i] + (u - i) * (table[i + 1] - table[i])).exp()


class ResonantAnnExperiment(ForbiddenDMExperiment):
    _train_plotter = staticmethod(train_plotter)
    _eval_plotter = staticmethod(eval_plotter)

    def init_physics_pre(self):
        m = self.cfg.model
        assert m.variant in self.VARIANTS, f"model.variant must be one of {self.VARIANTS}"
        if m.variant != "fbe":
            with open_dict(self.cfg):
                self.cfg.particle0 = self.cfg[m.variant]
        assert m.delta_bounds is None or m.variant == "fbe", (
            "a conditional march (model.delta_bounds) runs the fbe only: nbe / cbe are direct runs (as forbidden_dm)"
        )
        p0 = apply_species_spec(self.cfg.particles.modules[0], m)
        self.condition_prior = ConditionPrior(
            delta=None if m.delta_bounds is None else LinearAxis(*m.delta_bounds)
        )
        p0.condition_dim = self.condition_prior.dim
        self.m_gev = float(m.m_gev)
        self.clock = SMClock(x0=math.exp(float(self.cfg.evolution.logx_min)), m=self.m_gev)

    def _fokker_planck(self, m, r, delta, rho):
        """model.elastic: None for the exact elastic term; for fokker_planck, gamma(logx) of Eq. (6) in H's comoving rate
        units (gamma a / T_ref, SMClock.hubble's), rho^4 times the rho = 1 table (impl D12). Direct runs only."""
        assert m.elastic in ("exact", "fokker_planck"), "model.elastic: exact | fokker_planck"
        if m.elastic == "exact":
            return None
        assert not callable(delta), "FP: direct runs only (gamma is tabulated for one delta)"
        table, clock, scale = (
            MomentumTransferRate(self.m_gev, r, delta),
            self.clock,
            rho**4 / self.m_gev,
        )

        def gamma_of(logx):
            return scale * table(clock.x_phys(logx)) * math.exp(logx)

        return gamma_of

    def _condition_counts(self):
        return {"delta": int(self.cfg.evaluation.num_delta)}, None

    def init_physics_post(self):
        m, prior = self.cfg.model, self.condition_prior
        r, gamma_t = float(m.r), float(m.gamma_t)
        card = dict(m_gev=self.m_gev, r=r, gamma_t=gamma_t)
        if "delta" in prior:
            assert m.rho is None, (
                "a conditional march takes rho(delta) from the table (model.rho null)"
            )
            assert card == TABLE_CARD, f"rho_delta.csv is for {TABLE_CARD}, not {card}"
            rho_of = RhoOfDelta()
            lo, hi = (float(v) for v in m.delta_bounds)
            assert rho_of.bounds[0] <= lo and hi <= rho_of.bounds[1], (
                "delta_bounds outside the rho table"
            )

            def delta(condition):
                return prior.value("delta", condition)

            def rho(condition):
                return rho_of(delta(condition))
        elif m.rho is None:
            assert card == TABLE_CARD, (
                f"rho_delta.csv is for {TABLE_CARD}; pass model.rho for {card}"
            )
            delta = float(m.delta)
            rho = RhoOfDelta()(delta)
        else:
            delta, rho = float(m.delta), float(m.rho)
        self.partner = partner_fermion(r, self.clock).to(self.device, dtype=self.dtype)
        self.bath = self._make_bath(
            [*self.particles, self.partner],
            r=r,
            delta=delta,
            gamma_t=gamma_t,
            rho=rho,
            clock=self.clock,
            elastic_scale=float(m.elastic_scale),
            fokker_planck=self._fokker_planck(m, r, delta, rho),
        )
        self._init_march()
        rows = self.eval_conditions
        self.delta, self.rho = (
            v(rows).reshape(-1).tolist() if callable(v) else [v] * rows.shape[0]
            for v in (delta, rho)
        )
        if len(self.delta) == 1:
            point = f"delta {self.delta[0]:.4g}, rho {self.rho[0]:.6g}"
        else:
            point = (
                f"delta {min(self.delta):.4g}..{max(self.delta):.4g} ({len(self.delta)} rows), rho(delta) "
                f"{min(self.rho):.4g}..{max(self.rho):.4g}"
            )
        LOGGER.info(
            f"resonant_ann: {m.variant}, m_chi {self.m_gev:.4g} GeV, r {r:.4g}, gamma_t {gamma_t:.3g}, {point} "
            f"({'model.rho' if m.rho is not None else 'rho_delta.csv'})"
        )
        self.entropy = (
            2 * math.pi**2 / 45 * float(DOF.h_eff(self.clock.T_ref))
        )  # comoving s in T_ref^3
        self.curves = {k: [] for k in ("x_clock", "x_phys", "Y", "y")}

    def _save_yields(self):
        cfg, m = self.cfg, self.cfg.model
        if not cfg.save or not self.curves["Y"]:
            return
        arrays = {k: np.asarray(v) for k, v in self.curves.items()}  # Y, y: (T, K)
        omega = OMEGA_PER_Y * self.m_gev / 100.0 * arrays["Y"][-1]
        arrays.update(omega_h2=omega, delta=np.asarray(self.delta), rho=np.asarray(self.rho))
        meta = dict(
            run_meta(cfg, device=self.device, wall_s=self.march_wall_s),
            variant=str(m.variant),
            m_gev=self.m_gev,
            r=float(m.r),
            gamma_t=float(m.gamma_t),
            delta_bounds=None if m.delta_bounds is None else [float(v) for v in m.delta_bounds],
            rho_source="model.rho" if m.rho is not None else "rho_delta.csv",
            x0=self.clock.x0,
            omega_per_Y=OMEGA_PER_Y * self.m_gev / 100.0,
        )
        for k, d in enumerate(self.delta):
            LOGGER.info(
                f"delta = {d:.4g}, x_phys = {arrays['x_phys'][-1]:.5g}: Y = {arrays['Y'][-1][k]:.6e}, "
                f"Omega h^2 = {omega[k]:.6g}"
            )
        arrays["meta"] = json.dumps(meta)
        LOGGER.info(f"Wrote yield npz {save_npz(cfg.run_dir, 'yields', arrays)}")

    def _training_plot_extra(self):
        return dict(curves=self.curves, delta=self.delta)
