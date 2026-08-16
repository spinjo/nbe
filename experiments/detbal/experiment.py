import json
import os

import torch

from beans.logger import LOGGER
from beans.pretrain import equilibrium_pretrain_closure, validation_grid
from experiments.base_experiment import BaseExperiment
from experiments.detbal.bath import SingleParticleBath
from experiments.detbal.plots import plotter
from experiments.eval_utils import setpoint_vals


class DetailedBalanceExperiment(BaseExperiment):
    _plotter = staticmethod(plotter)

    def init_physics_post(self):
        self.bath = SingleParticleBath(particle=self.particles[0])
        self.val_z = validation_grid().to(self.device)
        self.val_grids = [self.val_z * p.temperature for p in self.particles]
        self.setpoints = {}  # iteration -> setpoint_vals, the source of every distribution page

    def make_closure(self):
        return equilibrium_pretrain_closure(
            self.particles, self.condition0, self.cfg.training.batchsize, self.condition_prior
        )

    def _collision_residual(self, nsamples):
        """Inner-MC mean of the normalized collision operator, and its standard error."""
        integrand = self.bath.get_collision_operator(nsamples=nsamples)
        mean = integrand.mean(dim=-1)
        stderr = (integrand.var(dim=-1) / integrand.shape[-1]).sqrt()
        return mean.mean().item(), stderr.mean().item()

    @torch.no_grad()
    def validate(self):
        self.particles.eval()

        residuals = []
        for p, y in zip(self.particles, self.val_grids, strict=True):
            p.prepare(self.condition0)
            residuals.append(p.live_g(y) - p.equilibrium_g(y))

        val_loss = self._record_validation(*self._residual_metrics(*residuals))

        particle = self.particles[0]
        for name in ["eta", "energy", "pressure", "number"]:
            learned = getattr(particle, f"get_{name}_density")()
            partner = getattr(particle.equilibrium_partner, f"get_{name}_density")()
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

        self.setpoints[len(self.train_loss)] = setpoint_vals(particle, self.val_z)
        return val_loss

    def train(self):
        super().train()
        if not self.is_master:
            return
        # a closing checkpoint on the restored best state, before plot_training() renders
        self.validate()
        fit = self.setpoints[max(self.setpoints)]["phi_fit"]
        LOGGER.info(
            f"Phi fit: T={fit['temperature']:.4e}, mu={fit['chem_potential']:.4e}, "
            f"wrmse={fit['wrmse']:.4e}"
        )

    @torch.no_grad()
    def evaluate(self):
        self.bath.prepare(self.condition0)

        dev, std = self._collision_residual(self.cfg.evaluation.nsamples)
        LOGGER.info(f"Collision integral = {dev:.2e} +/- {std:.2e}")

        if not self.particles[0].is_boson:
            LOGGER.info(f"Fermion acceptance rate: {self.particles[0].norm.mean().item():.4f}")

        if self.cfg.save and self.is_master:
            cache_path = os.path.join(self.cfg.run_dir, "states", "cache.json")
            with open(cache_path, "w") as f:
                json.dump(self.particles[0].export_state(), f, indent=2)

    def plot_training(self):
        # before evaluate(), whose 1e5-sample collision draw can OOM; plot() has nothing left to add
        self._render_plots(
            dict(
                train_loss=self.train_loss,
                val_loss=self.val_loss,
                train_lr=self.train_lr,
                # grad_norm_train is empty for natgrad -> skip the plot
                grad_norm=torch.stack(self.grad_norm_train).cpu() if self.grad_norm_train else None,
                setpoints=self.setpoints,
                train_metrics=self.train_metrics,
                val_metrics=self.val_metrics,
            )
        )

    def plot(self):
        pass  # plot_training covers it

    def _extra_metric_keys(self):
        return (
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
