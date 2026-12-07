"""Electrophilic Co-SIMP (2002.04038): chi chi e <-> chibar e against e+- at the photon T with
the prescribed density, plus chi chi -> chi chi at kappa_self x the paper's sigma_self; marched
in logx = ln(M/T) from equilibrium. model.variant: fbe = learned f(p); nbe = learned mu at the
bath T; cbe = learned T and mu. Readouts per step: Y = n/s and T_chi/T = P/n."""

import json
import math

import numpy as np
import torch
from omegaconf import open_dict

from experiments.base_experiment import apply_species_spec
from experiments.logger import LOGGER
from experiments.march_experiment import MarchingExperiment
from experiments.provenance import run_meta, save_npz

from . import reference
from .bath import Electron
from .plots import eval_plotter, train_plotter


class CosimpExperiment(MarchingExperiment):
    _train_plotter = staticmethod(train_plotter)
    _eval_plotter = staticmethod(eval_plotter)
    VARIANTS = ("fbe", "nbe", "cbe")

    def init_physics_pre(self):
        m = self.cfg.model
        assert m.variant in self.VARIANTS, f"model.variant must be one of {self.VARIANTS}"
        if m.variant != "fbe":
            with open_dict(self.cfg):
                self.cfg.particle0 = self.cfg[m.variant]
        apply_species_spec(self.cfg.particles.modules[0], m)
        self.m_gev = float(m.m_gev)

    def init_physics_post(self):
        m = self.cfg.model
        sigma_v2 = float(m.sigma_v2)
        self.sigma_self = float(m.kappa_self) * reference.sigma_self_paper(self.m_gev, sigma_v2)
        self.electron = Electron(self.m_gev).to(self.device, dtype=self.dtype)
        self.bath = self._make_bath(
            [*self.particles, self.electron],
            mP=reference.MP / self.m_gev,
            gstar=reference.GSTAR,
            coefficient=reference.amplitude_coefficient(self.m_gev, sigma_v2),
            m_gev=self.m_gev,
            self_amplitude=reference.self_amplitude(self.m_gev, self.sigma_self),
        )
        self._init_march()
        self.entropy = reference.entropy(1.0)
        self.curves = {k: [] for k in ("z", "Y", "T_chi")}
        LOGGER.info(
            f"cosimp: {m.variant}, M {self.m_gev:.4g} GeV, <sigma v^2>_0 {sigma_v2:.4g} GeV^-5, "
            f"sigma_self {self.sigma_self * reference.GEV2_CM2:.4g} cm^2 "
            f"(kappa_self {float(m.kappa_self):.4g})"
        )

    @torch.no_grad()
    def _append_readout(self, logx):
        particle = self.particles[0]
        particle.set_logx(logx)
        particle.prepare(self.condition0)
        n = float(particle.get_number_density().reshape(-1)[0])
        P = float(particle.get_pressure_density().reshape(-1)[0])
        self.curves["z"].append(math.exp(logx))
        self.curves["Y"].append(n / self.entropy)
        self.curves["T_chi"].append(P / n)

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
        arrays = {k: np.asarray(v) for k, v in self.curves.items()}
        arrays["Y_eq"] = np.array(
            [reference.yield_eq(self.m_gev, self.m_gev / z) for z in arrays["z"]]
        )
        meta = dict(
            run_meta(cfg, device=self.device, wall_s=self.march_wall_s),
            variant=str(m.variant),
            m_gev=self.m_gev,
            sigma_v2=float(m.sigma_v2),
            kappa_self=float(m.kappa_self),
            gstar=reference.GSTAR,
            gstar_s=reference.GSTAR_S,
        )
        LOGGER.info(
            f"z = {arrays['z'][-1]:.5g}: Y = {arrays['Y'][-1]:.6e}, M Y / (M Y)_relic = "
            f"{self.m_gev * arrays['Y'][-1] / reference.M_Y_RELIC:.6g}, "
            f"T_chi/T = {arrays['T_chi'][-1]:.5g}"
        )
        arrays["meta"] = json.dumps(meta)
        LOGGER.info(f"Wrote yield npz {save_npz(cfg.run_dir, 'yields', arrays)}")

    def _training_plot_extra(self):
        return dict(curves=self.curves)
