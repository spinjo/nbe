"""Sub-threshold scalar DM (2103.01944 Sec. 5.3, DRAKE's TH model): phi1 against phi2 at the SM temperature,
phi1 phi1 <-> phi2 phi2 and phi1 phi2 elastic, marched in logx = ln(x0 a) from
equilibrium at x0 = 10 to full freeze-out. model.variant picks phi1: fbe = learned f(p); nbe = kinetic
equilibrium at the bath T, mu learned (Eq. (9)); cbe = kinetic equilibrium with its own T and mu (Eqs. (10, 11)).
Readouts per eval row: Y = n/s, y = m T_chi / s^(2/3) (T_chi = P/n), and Omega h^2 at the end."""

import json
import math
from pathlib import Path

import numpy as np
import torch
from omegaconf import open_dict
from scipy.interpolate import CubicSpline

from beans.condition import ConditionPrior, LinearAxis
from beans.particle import EquilibriumParticle
from experiments.base_experiment import apply_species_spec
from experiments.gstar import DOF, SMClock
from experiments.logger import LOGGER
from experiments.march_experiment import MarchingExperiment
from experiments.provenance import run_meta, save_npz

from .bath import partner_scalar
from .plots import eval_plotter, train_plotter

# Omega h^2 = OMEGA_PER_Y (m / 100 GeV) Y with DRAKE's constants (T0 2.725 K, h_eff(T0) 3.9387,
# rho_c/h^2 1.05368e-5 GeV/cm^3; D5)
OMEGA_PER_Y = 2.7633e10
LAMBDA_TABLE = Path(__file__).with_name("lambda_r.csv")


class LambdaOfR:
    """lambda(r) at (Omega h^2)_nBE = 0.12 from LAMBDA_TABLE (D4): a cubic spline of ln lambda through the 0.01 nodes,
    resampled at dr and interpolated linearly in torch, so the nodes are exact and rows need no host sync."""

    def __init__(self, path=LAMBDA_TABLE, dr=1e-4):
        r, v = np.loadtxt(path, delimiter=",", skiprows=1, usecols=(0, 1), unpack=True)
        self.bounds = (float(r[0]), float(r[-1]))
        self.dr = float(dr)
        self.r = np.arange(r[0], r[-1] + 0.5 * dr, dr)
        self.log_v = CubicSpline(r, np.log(v))(self.r)
        self._tables = {}

    def __call__(self, r):
        """lambda at a float, or per element of a tensor r."""
        if not torch.is_tensor(r):
            assert self.bounds[0] <= r <= self.bounds[1], f"r = {r} outside the table {self.bounds}"
            return float(np.exp(np.interp(r, self.r, self.log_v)))
        key = (r.device, r.dtype)
        if key not in self._tables:
            self._tables[key] = torch.as_tensor(self.log_v, device=r.device, dtype=r.dtype)
        table = self._tables[key]
        u = ((r - self.bounds[0]) / self.dr).clamp(0, table.numel() - 1)
        i = u.floor().long().clamp(max=table.numel() - 2)
        t = u - i
        return (table[i] + t * (table[i + 1] - table[i])).exp()


class ForbiddenDMExperiment(MarchingExperiment):
    _train_plotter = staticmethod(train_plotter)
    _eval_plotter = staticmethod(eval_plotter)
    VARIANTS = ("fbe", "nbe", "cbe")

    def init_physics_pre(self):
        m = self.cfg.model
        assert m.variant in self.VARIANTS, f"model.variant must be one of {self.VARIANTS}"
        if m.variant != "fbe":
            with open_dict(self.cfg):
                self.cfg.particle0 = self.cfg[m.variant]
        assert m.r_bounds is None or m.variant == "fbe", (
            "a conditional march (model.r_bounds) runs the fbe only: nbe / cbe are direct runs (impl doc Y1-Y10)"
        )
        p0 = apply_species_spec(self.cfg.particles.modules[0], m)
        self.condition_prior = ConditionPrior(
            r=None if m.r_bounds is None else LinearAxis(*m.r_bounds)
        )
        p0.condition_dim = self.condition_prior.dim
        self.m_gev = float(m.m_gev)
        x0 = math.exp(float(self.cfg.evolution.logx_min))
        self.clock = SMClock(x0=x0, m=self.m_gev)

    def _r_of(self, condition):
        return self.condition_prior.value("r", condition)

    def init_particles(self):
        super().init_particles()
        p0 = self.particles[0]
        if isinstance(p0, EquilibriumParticle):
            p0.clock = self.clock  # nbe: phi1 at the bath T; cbe: its n_eq reference

    def _condition_counts(self):
        e = self.cfg.evaluation
        return {"r": int(e.num_r)}, None

    def init_physics_post(self):
        m, prior = self.cfg.model, self.condition_prior
        lam_of_r = LambdaOfR()
        if "r" in prior:
            assert m.lam is None, (
                "a conditional march takes lambda(r) from the table (model.lam null)"
            )
            lo, hi = (float(v) for v in m.r_bounds)
            assert lam_of_r.bounds[0] <= lo and hi <= lam_of_r.bounds[1], (
                "r_bounds outside the lambda table"
            )

            r_of = self._r_of

            def lam(condition):
                return lam_of_r(r_of(condition))
        else:
            r_of = None
            lam = float(m.lam) if m.lam is not None else lam_of_r(float(m.r))
        self.partner = partner_scalar(float(m.r), self.clock, bool(m.mb_partners), r_of=r_of).to(
            self.device, dtype=self.dtype
        )
        self.bath = self._make_bath([*self.particles, self.partner], lam=lam, clock=self.clock)
        self._init_march()
        rows = self.eval_conditions
        self.r, self.lam = (
            v(rows).reshape(-1).tolist() if callable(v) else [v] * rows.shape[0]
            for v in (r_of if r_of is not None else float(m.r), lam)
        )
        if len(self.r) == 1:
            point = f"r {self.r[0]:.4g}, lambda {self.lam[0]:.4g}"
        else:
            point = (
                f"r {min(self.r):.4g}..{max(self.r):.4g}, lambda(r) "
                f"{min(self.lam):.4g}..{max(self.lam):.4g}"
            )
        partners = "MB" if m.mb_partners else "Bose"
        LOGGER.info(
            f"forbidden_dm: {m.variant}, m_chi {self.m_gev:.4g} GeV, {point}, {partners} partner"
        )
        self.entropy = (
            2 * math.pi**2 / 45 * float(DOF.h_eff(self.clock.T_ref))
        )  # comoving s in T_ref^3
        self.curves = {k: [] for k in ("x_clock", "x_phys", "Y", "y")}  # Y, y: (K,) per step

    @torch.no_grad()
    def _append_readout(self, logx):
        particle = self.particles[0]
        particle.set_logx(logx)
        particle.prepare(self.eval_conditions)
        n = particle.get_number_density().reshape(-1)
        P = particle.get_pressure_density().reshape(-1)
        particle.prepare(self.condition0)
        x = math.exp(logx)
        self.curves["x_clock"].append(x)
        self.curves["x_phys"].append(self.clock.x_phys(logx))
        self.curves["Y"].append((n / self.entropy).tolist())
        self.curves["y"].append((x * P / n / self.entropy ** (2 / 3)).tolist())

    def _record_start(self):
        self._append_readout(self.logx_start)

    def _append_march_curves(self, logx, dlogx, state):
        self._append_readout(logx)

    def train(self):
        super().train()
        self._save_yields()

    def _save_yields(self):
        cfg, m = self.cfg, self.cfg.model
        if not cfg.save or not self.curves["Y"]:
            return
        arrays = {k: np.asarray(v) for k, v in self.curves.items()}  # Y, y: (T, K)
        omega = OMEGA_PER_Y * self.m_gev / 100.0 * arrays["Y"][-1]
        arrays.update(
            omega_h2=omega,
            r=np.asarray(self.r),
            lam=np.asarray(self.lam),
        )
        meta = dict(
            run_meta(cfg, device=self.device, wall_s=self.march_wall_s),
            variant=str(m.variant),
            m_gev=self.m_gev,
            r_bounds=None if m.r_bounds is None else [float(v) for v in m.r_bounds],
            lam_source="model.lam" if m.lam is not None else "lambda_r.csv",
            x0=self.clock.x0,
            omega_per_Y=OMEGA_PER_Y * self.m_gev / 100.0,
        )
        for k, r in enumerate(self.r):
            LOGGER.info(
                f"r = {r:.4g}, x_phys = {arrays['x_phys'][-1]:.5g}: Y = {arrays['Y'][-1][k]:.6e}, Omega h^2 = {omega[k]:.6g}"
            )
        arrays["meta"] = json.dumps(meta)
        LOGGER.info(f"Wrote yield npz {save_npz(cfg.run_dir, 'yields', arrays)}")

    def _training_plot_extra(self):
        return dict(curves=self.curves, r=self.r)
