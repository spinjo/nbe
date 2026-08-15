"""phi4_n freeze-out experiment: N coupled species marched jointly (multi-particle twin of Phi4SingleExperiment)."""

import math
import random

from omegaconf import OmegaConf

from beans.logger import LOGGER
from experiments.march_experiment import MarchingExperiment
from experiments.phi4.plots import plotter
from experiments.utils import apply_species_spec


class Phi4NExperiment(MarchingExperiment):
    _plotter = staticmethod(plotter)
    PRETRAIN_SELF_ENERGY = True
    SETPOINTS_MULTI = True
    SPECIES_METERS = True

    def init_physics_pre(self):
        # clone cfg.particle0 num_particles times, each with a seeded-Gaussian temperature.
        # Own stream label: NParticles seeds its coupling draws from the same model.seed, and a bare
        # Random(seed) there would hand species i the SAME standardized deviate as coupling pair i --
        # confounding "hot species" with "strongly-coupled species", the axis phi4_n_thermalize measures.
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

    def _plot_extra(self):
        m = self.cfg.model
        return dict(
            # thermalization-rate check: per-species boundary T0, plus a conjectured decay rate
            # (overlaid against the empirical fit for comparison, not assumed correct).
            # Gamma/H at x=1: Gamma/H grows LINEARLY in x (get_hubble's mP_eff = mP*x/mass0), so
            # int (Gamma/H) dlogx = rate*(x - x0) -- the linear-in-x exponent plots.py fits.
            t0_species=[p.temperature for p in self.particles],
            thermalize_rate_theory=math.sqrt(len(self.particles))
            * m.coupling_mean**2
            * m.mP
            / (m.mass0 * m.temperature_mean),
        )
