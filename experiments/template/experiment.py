"""Template experiment, the starting point for a new one: freeze-out of a scalar chi by
chi chi <-> psi psi, with elastic scattering chi psi <-> chi psi, on a bath scalar psi; marched in
logx = ln(m_chi/T) from equilibrium. Readout per step: the yield Y = n/s."""

import json
import math

import numpy as np
import torch

from experiments.base_experiment import apply_species_spec
from experiments.logger import LOGGER
from experiments.march_experiment import MarchingExperiment
from experiments.provenance import run_meta, save_npz
from nbe.particle import EquilibriumParticle

from .plots import train_plotter


class TemplateExperiment(MarchingExperiment):
    _train_plotter = staticmethod(train_plotter)

    def init_physics_pre(self):
        # before the species are built: complete their config nodes from the model block
        apply_species_spec(self.cfg.particles.modules[0], self.cfg.model.chi)

    def init_physics_post(self):
        # the evolved species exist: add the bath species, the bath, then the stepping
        m = self.cfg.model
        psi = EquilibriumParticle(**m.psi, temperature=1.0).to(self.device, dtype=self.dtype)
        # evolved species first, in the order of cfg.particles; index = position in this list
        self.bath = self._make_bath(
            [*self.particles, psi], mP=m.mP, gstar=m.gstar, amplitude=m.amplitude
        )
        self._init_march()
        self.entropy = 2 * math.pi**2 / 45 * m.gstar  # comoving entropy density, T0 = 1
        self.curves = {k: [] for k in ("x", "Y")}
        LOGGER.info(f"template: lambda^2 {m.amplitude:.4g}, m_psi/m_chi {m.psi.mass:.4g}")

    @torch.no_grad()
    def _append_readout(self, logx):
        particle = self.particles[0]
        particle.set_logx(logx)
        particle.prepare(self.condition0)
        n = float(particle.get_number_density().reshape(-1)[0])
        self.curves["x"].append(math.exp(logx))
        self.curves["Y"].append(n / self.entropy)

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
        LOGGER.info(f"x = {arrays['x'][-1]:.5g}: Y = {arrays['Y'][-1]:.6e}")
        meta = dict(
            run_meta(cfg, device=self.device, wall_s=self.march_wall_s),
            amplitude=float(m.amplitude),
            mP=float(m.mP),
            gstar=float(m.gstar),
        )
        arrays["meta"] = json.dumps(meta)
        LOGGER.info(f"Wrote yield npz {save_npz(cfg.run_dir, 'yields', arrays)}")

    def _training_plot_extra(self):
        return dict(curves=self.curves)
