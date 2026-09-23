"""phi4_n freeze-out experiment: N coupled species marched jointly."""

import random

from omegaconf import OmegaConf

from experiments.base_experiment import apply_species_spec
from experiments.logger import LOGGER
from experiments.phi4.experiment import Phi4March


class Phi4NExperiment(Phi4March):
    SETPOINTS_MULTI = True

    def init_physics_pre(self):
        m = self.cfg.model
        # labelled stream: NParticles draws its couplings from the same seed, and a shared stream
        # would make the hot species the strongly coupled ones
        rng = random.Random(f"phi4_n temperature {m.seed}")
        for ip in range(m.num_particles):
            p = OmegaConf.to_container(self.cfg.particle0, resolve=True)
            T = rng.gauss(m.temperature, m.temperature * m.temperature_std_rel)
            apply_species_spec(p, m, temperature=T)
            self.cfg.particles.modules.append(OmegaConf.create(p))
            LOGGER.info(f"Generated particle {ip}: T={T:.4e}")

    def _step_line_extra(self, state, held):
        """Per-species n/n0 and n/n_eq in place of the summed relic."""
        n = state["n_species"]
        cons = [ni / n0 for ni, n0 in zip(n, self.n_start_species, strict=True)]
        ratios = [ni / n_eq for ni, n_eq in zip(n, state["n_eq_species"], strict=True)]
        self.telemetry.rec_species("n_over_n0_species", cons)
        self.telemetry.rec_species("n_over_neq_species", ratios)
        return [
            "n/n0=[" + " ".join(f"{c:.5f}" for c in cons) + "]",
            "n/n_eq=[" + " ".join(f"{r:.5f}" for r in ratios) + "]",
        ]
