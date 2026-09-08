import json
import os

import torch

from beans.logger import LOGGER
from beans.pretrain import equilibrium_pretrain_batches, validation_grid
from experiments.base_experiment import BaseExperiment
from experiments.detbal.bath import SingleParticleBath
from experiments.detbal.plots import train_plotter
from experiments.eval_utils import setpoint_vals


class DetailedBalanceExperiment(BaseExperiment):
    _train_plotter = staticmethod(train_plotter)
    _EXTRA_METRIC_KEYS = (
        "absdev_eta_density",
        "absdev_energy_density",
        "absdev_pressure_density",
        "absdev_number_density",
        "eta_density",
        "energy_density",
        "pressure_density",
        "number_density",
        "collision_dev",
        "collision_std",
    )

    def init_physics_post(self):
        self.particle = self.particles[0]  # the bath scatters one species off itself
        self.bath = SingleParticleBath(particle=self.particle)
        self.val_z = validation_grid().to(self.device)
        self.val_grids = [self.val_z * self.particle.temperature]
        self.setpoints = {}  # iteration -> setpoint_vals, the source of every distribution page

    def make_batch(self):
        return equilibrium_pretrain_batches(
            self.particles, self.condition0, self.cfg.training.batchsize, self.condition_prior
        )

    def _collision_residual(self, nsamples):
        """Inner-MC mean of the normalized collision operator, and its standard error."""
        integrand = self.bath.get_collision_operator(nsamples=nsamples).reshape(-1)
        stderr = (integrand.var() / integrand.numel()).sqrt()
        return integrand.mean().item(), stderr.item()

    @torch.no_grad()
    def validate(self):
        self.particles.eval()
        self.particle.prepare(self.condition0)
        y = self.val_grids[0]
        residual = self.particle.live_g(y) - self.particle.equilibrium_g(y)
        val_loss = self._record_validation(*self._residual_metrics(residual))

        for name in ["eta", "energy", "pressure", "number"]:
            learned = getattr(self.particle, f"get_{name}_density")()
            partner = getattr(self.particle.equilibrium_partner, f"get_{name}_density")()
            self.val_metrics[f"absdev_{name}_density"].append(
                ((learned - partner) / partner).abs().mean().cpu().item()
            )
            self.val_metrics[f"{name}_density"].append(learned.mean().cpu().item())

        # forked RNG so the diagnostic's sampling never perturbs the optimization trajectory
        fork_devices = [self.device] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=fork_devices):
            dev, std = self._collision_residual(self.cfg.training.nsamples)
        self.val_metrics["collision_dev"].append(dev)
        self.val_metrics["collision_std"].append(std)

        self.setpoints[len(self.train_loss)] = setpoint_vals(self.particle, self.val_z)
        return val_loss

    def train(self):
        super().train()
        if self.is_master:
            self.validate()  # a closing checkpoint on the restored best state, before plot_training

    @torch.no_grad()
    def evaluate(self):
        self.bath.prepare(self.condition0)

        dev, std = self._collision_residual(self.cfg.evaluation.nsamples)
        LOGGER.info(f"Collision integral = {dev:.2e} +/- {std:.2e}")

        if not self.particle.is_boson:
            LOGGER.info(f"Fermion acceptance rate: {self.particle.norm.mean().item():.4f}")

        if self.cfg.save and self.is_master:
            cache_path = os.path.join(self.cfg.run_dir, "states", "cache.json")
            with open(cache_path, "w") as f:
                json.dump(self.particle.export_state(), f, indent=2)

    def plot_training(self):
        # before evaluate(), whose 1e5-sample collision draw can OOM; plot() has nothing left to add
        self._render_plots(
            self._train_plotter,
            dict(
                train_loss=self.train_loss,
                val_loss=self.val_loss,
                train_lr=self.train_lr,
                grad_norm=self.grad_norm_train,  # empty for natgrad, which records no gradient norm
                setpoints=self.setpoints,
                train_metrics=self.train_metrics,
                val_metrics=self.val_metrics,
            ),
        )

    def plot(self):
        pass  # plot_training covers it
