"""Sub-threshold scalar DM (2103.01944 Sec. 5.3, DRAKE's TH model): phi1 against phi2 at the SM
temperature, marched in logx = ln(x0 a) from equilibrium at x0 = 10 to freeze-out. model.variant:
learned learns f(p); eq_mu is kinetic equilibrium at the bath T with mu learned (Eq. (9)); eq_muT
has its own T and mu (Eqs. (10, 11)). Readouts per eval row: Y = n/s, y = m T_phi1 / s^(2/3)
(T_phi1 = P/n), and Omega h^2 at the end."""

import json
import math
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf, open_dict
from scipy.interpolate import CubicSpline

from experiments.base_experiment import apply_species_spec
from experiments.gstar import OMEGA_PER_Y, SMClock
from experiments.logger import LOGGER
from experiments.march_experiment import MarchingExperiment
from experiments.provenance import run_meta, save_npz
from nbe.condition import ConditionPrior, LinearAxis
from nbe.particle import EquilibriumParticle

from .bath import partner_scalar
from .plots import train_plotter

LAMBDA_TABLE = Path(__file__).with_name("lambda_r.csv")
LAMBDA_DR = 1e-4


class LambdaOfR:
    """lambda(r) at (Omega h^2)_nBE = 0.12 from LAMBDA_TABLE, solved in DRAKE's nBE conventions
    (Maxwell-Boltzmann, Gondolo-Gelmini <sigma v>, Drees g*): a cubic spline of ln lambda
    through the 0.01 nodes, resampled at LAMBDA_DR and interpolated linearly on the device, so
    tensor rows need no host sync."""

    def __init__(self, device, dtype):
        r, v = np.loadtxt(LAMBDA_TABLE, delimiter=",", skiprows=1, unpack=True)
        self.bounds = (float(r[0]), float(r[-1]))
        fine = np.arange(r[0], r[-1] + 0.5 * LAMBDA_DR, LAMBDA_DR)
        log_v = CubicSpline(r, np.log(v))(fine)
        self.table = torch.as_tensor(log_v, device=device, dtype=dtype)

    def __call__(self, r):
        """lambda per element of a tensor r, clamped to the table."""
        table = self.table
        u = ((r - self.bounds[0]) / LAMBDA_DR).clamp(0, table.numel() - 1)
        i = u.floor().long().clamp(max=table.numel() - 2)
        t = u - i
        return (table[i] + t * (table[i + 1] - table[i])).exp()


class SubthresholdExperiment(MarchingExperiment):
    _train_plotter = staticmethod(train_plotter)
    VARIANTS = ("learned", "eq_mu", "eq_muT")

    def init_physics_pre(self):
        m = self.cfg.model
        assert m.variant in self.VARIANTS, f"model.variant must be one of {self.VARIANTS}"
        if m.variant != "learned":
            with open_dict(self.cfg):
                self.cfg.particle0 = self.cfg[m.variant]
        p0 = apply_species_spec(self.cfg.particles.modules[0], m)
        assert m.r_bounds is None or m.variant == "learned", (
            "a conditional march (model.r_bounds) runs variant learned only"
        )
        self.condition_prior = ConditionPrior(
            r=None if m.r_bounds is None else LinearAxis(*m.r_bounds)
        )
        p0.condition_dim = self.condition_prior.dim
        self.m_gev = float(m.m_gev)
        self.clock = SMClock(x0=math.exp(float(self.cfg.evolution.logx_min)), m=self.m_gev)

    def init_particles(self):
        super().init_particles()
        p0 = self.particles[0]
        if isinstance(p0, EquilibriumParticle):
            p0.clock = self.clock  # eq_mu: phi1 at the bath T; eq_muT: its n_eq reference

    def _condition_counts(self):
        return {"r": int(self.cfg.evaluation.num_r)}, None

    def init_physics_post(self):
        m, prior = self.cfg.model, self.condition_prior
        like = dict(device=self.device, dtype=self.dtype)
        lam_of_r = LambdaOfR(**like)
        lo, hi = m.r_bounds if "r" in prior else (m.r, m.r)
        assert lam_of_r.bounds[0] <= lo and hi <= lam_of_r.bounds[1], "r outside the lambda table"
        if "r" in prior:

            def r_of(condition):
                return prior.value("r", condition)

            def lam(condition):
                return lam_of_r(r_of(condition))
        else:
            r_of, lam = None, lam_of_r(torch.tensor(float(m.r), **like)).item()
        self.partner = partner_scalar(float(m.r), self.clock, mb=False, r_of=r_of).to(**like)
        self.bath = self._make_bath([*self.particles, self.partner], lam=lam, clock=self.clock)
        self._init_march()
        r_rows = r_of(self.eval_conditions) if r_of else torch.tensor([float(m.r)], **like)
        self.r, self.lam = r_rows.reshape(-1).tolist(), lam_of_r(r_rows).reshape(-1).tolist()

        def span(v):
            return f"{v[0]:.4g}" if len(v) == 1 else f"{min(v):.4g}..{max(v):.4g}"

        LOGGER.info(
            f"subthreshold: {m.variant}, m_phi1 {self.m_gev:.4g} GeV, r {span(self.r)}, "
            f"lambda {span(self.lam)}"
        )
        self.entropy = (
            2 * math.pi**2 / 45 * float(self.clock.dof.h_eff(self.clock.T_ref))
        )  # T_ref^3 units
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
        cfg = self.cfg
        if not cfg.save or not self.curves["Y"]:
            return
        arrays = {k: np.asarray(v) for k, v in self.curves.items()}  # Y, y: (T, K)
        omega = OMEGA_PER_Y * self.m_gev * arrays["Y"][-1]
        arrays.update(
            omega_h2=omega,
            r=np.asarray(self.r),
            lam=np.asarray(self.lam),
        )
        meta = dict(
            run_meta(cfg, device=self.device, wall_s=self.march_wall_s),
            **OmegaConf.to_container(cfg.model, resolve=True),
            x0=self.clock.x0,
            omega_per_Y=OMEGA_PER_Y * self.m_gev,
        )
        for k, r in enumerate(self.r):
            LOGGER.info(
                f"r = {r:.4g}, x_phys = {arrays['x_phys'][-1]:.5g}: "
                f"Y = {arrays['Y'][-1][k]:.6e}, Omega h^2 = {omega[k]:.6g}"
            )
        arrays["meta"] = json.dumps(meta)
        LOGGER.info(f"Wrote yield npz {save_npz(cfg.run_dir, 'yields', arrays)}")

    def _training_plot_extra(self):
        return dict(curves=self.curves, rows=[f"r = {r:.3g}" for r in self.r])
