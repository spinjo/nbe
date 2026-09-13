"""phi4_n freeze-out experiment: N coupled species marched jointly, the multi-particle twin of
Phi4SingleExperiment."""

import random

from omegaconf import OmegaConf

from experiments.base_experiment import apply_species_spec
from experiments.logger import LOGGER
from experiments.march_experiment import MarchingExperiment
from experiments.phi4.plots import eval_plotter, train_plotter


class Phi4NExperiment(MarchingExperiment):
    _train_plotter = staticmethod(train_plotter)
    _eval_plotter = staticmethod(eval_plotter)
    PRETRAIN_SELF_ENERGY = True
    SETPOINTS_MULTI = True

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

    def _step_line_extra(self, state, held):
        """Per-species n/n0 and n/n_eq in place of the summed relic, plus their log-line parts."""
        cons = [n / n0 for n, n0 in zip(state["n_species"], self.n_start_species, strict=True)]
        ratios = [
            n / n_eq for n, n_eq in zip(state["n_species"], state["n_eq_species"], strict=True)
        ]
        # a conservation meter for self/elastic baths only: "all" moves number between species,
        # where only the summed n/n0 is one
        self.telemetry.rec_species("n_over_n0_species", cons)
        self.telemetry.rec_species("n_over_neq_species", ratios)
        return [
            "n/n0=[" + " ".join(f"{c:.5f}" for c in cons) + "]",
            "n/n_eq=[" + " ".join(f"{r:.5f}" for r in ratios) + "]",
        ]
