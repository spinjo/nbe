"""phi4_n freeze-out experiment: N coupled species marched jointly (multi-particle twin of Phi4SingleExperiment)."""

import random

from omegaconf import OmegaConf

from beans.logger import LOGGER
from experiments.march_experiment import MarchingExperiment
from experiments.phi4.plots import eval_plotter, train_plotter
from experiments.provenance import apply_species_spec


class Phi4NExperiment(MarchingExperiment):
    _train_plotter = staticmethod(train_plotter)
    _eval_plotter = staticmethod(eval_plotter)
    PRETRAIN_SELF_ENERGY = True
    SETPOINTS_MULTI = True
    SPECIES_METERS = True

    def init_physics_pre(self):
        # clone cfg.particle0 num_particles times, each with a seeded-Gaussian temperature. The
        # stream is labelled because NParticles draws its couplings from the same model.seed: a bare
        # Random(seed) would hand species i the same deviate as coupling pair i, confounding "hot
        # species" with "strongly-coupled species".
        m = self.cfg.model
        rng = random.Random(f"phi4_n temperature {m.seed}")
        template = self.cfg.particle0
        for ip in range(m.num_particles):
            p = OmegaConf.to_container(template, resolve=True)
            T = m.temperature_mean
            apply_species_spec(p, m, temperature=max(1e-6, rng.gauss(T, T * m.temperature_std_rel)))
            self.cfg.particles.modules.append(OmegaConf.create(p))
            LOGGER.info(f"Generated particle {ip}: T={p['temperature']:.4e}")

    def init_physics_post(self):
        self.bath = self._make_bath(self.particles)
        self._init_march()

    def _training_plot_extra(self):
        return dict(boundary=None)  # no per-species mixture export in the N-species march
