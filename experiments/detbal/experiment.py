"""Experiment without time evolution."""

import json
import math
import os

import torch

from beans.utils.utils import HeteroscedasticLossWithScoreFunction
from experiments.base_experiment import BaseExperiment
from experiments.detbal.collision import SingleParticleCollisionOperator
from experiments.detbal.plots import get_y_test, plotter
from experiments.logger import LOGGER


class DetailedBalanceExperiment(BaseExperiment):
    def init_physics(self):
        self.collision = SingleParticleCollisionOperator(particle=self.particles[0])

        self.loss_fn = HeteroscedasticLossWithScoreFunction(
            heteroscedastic=self.cfg.collision.heteroscedastic,
            score_baseline=self.cfg.collision.score_baseline,
        )

        self.val_tracker = {}

    def batch_loss(self):
        u = self.get_u(self.cfg.training.batchsize)
        self.collision.fill_cache(u)
        dev, std, integrand, score = self.collision.get_collision_operator(
            u, nsamples=self.cfg.training.nsamples
        )
        loss_grad, loss = self.loss_fn(dev, std, integrand=integrand, score=score)

        particle = self.particles[0]
        alpha_density = (
            particle.get_alpha_density() - particle.alpha_density_equi
        ) / particle.alpha_density_equi
        energy_density = (
            particle.get_energy_density() - particle.energy_density_equi
        ) / particle.energy_density_equi
        pressure_density = (
            particle.get_pressure_density() - particle.pressure_density_equi
        ) / particle.pressure_density_equi
        number_density = (
            particle.get_number_density() - particle.number_density_equi
        ) / particle.number_density_equi

        metrics = {
            "mse": dev.square().mean(),
            "mean": dev.mean(),
            "mean_abs": dev.mean().abs(),
            "dev_alpha_density": alpha_density.mean(),
            "dev_energy_density": energy_density.mean(),
            "dev_pressure_density": pressure_density.mean(),
            "dev_number_density": number_density.mean(),
        }
        if std is not None:
            metrics["std"] = std.mean()
        self.collision.clear_cache()
        return loss_grad, loss, metrics

    def validate(self, step):
        val_loss = super().validate(step)

        if self.cfg.evaluation.track_prob:
            u = self.get_u(1)
            self.collision.fill_cache(u)

            y = get_y_test().to(self.device).unsqueeze(0)
            prob_learned = self.particles[0].get_log_prob(y).exp()
            f_learned = self.particles[0].get_f(y).squeeze(0)
            y, prob_learned = y.squeeze(0), prob_learned.squeeze(0)

            sign = -1 if self.particles[0].is_boson else 1
            ya = y * 7.5877e-1 + 2.7063e-1
            f_true = 1 / (ya.exp() + sign * 1)
            alpha_true = self.particles[0].alpha_density_equi
            prob_true = y / (4 * math.pi**2 * alpha_true) * f_true

            y = y.detach().cpu()
            prob_learned = prob_learned.detach().cpu()
            prob_true = prob_true.detach().cpu()
            f_learned = f_learned.detach().cpu()

            self.val_tracker[step] = {
                "prob_learned": prob_learned,
                "prob_true": prob_true,
                "f_learned": f_learned,
            }
            for key in ["weights", "concentration", "rate"]:
                self.val_tracker[step][key] = (
                    self.particles[0].generator.cache[key].squeeze().detach().cpu()
                )

            self.collision.clear_cache()

        return val_loss

    @torch.no_grad()
    def evaluate(self):
        self.validate(step=self.cfg.training.iterations)

        u = self.get_u(1)
        self.collision.fill_cache(u)
        dev, std, _, _ = self.collision.get_collision_operator(
            u, nsamples=self.cfg.evaluation.nsamples
        )
        dev = dev.squeeze(0).cpu().mean().item()
        if std is not None:
            std = std.squeeze(0).cpu().mean().item()
        else:
            std = 0
        LOGGER.info(f"Collision integral = {dev:.2e} +/- {std:.2e}")

        if self.cfg.save:
            cache_path = os.path.join(self.cfg.run_dir, "states", "cache.json")
            with open(cache_path, "w") as f:
                json.dump(self.particles[0].get_cache(), f, indent=2)

    def plot(self):
        plot_path = os.path.join(self.cfg.run_dir, f"plots_{self.cfg.run_idx}")
        os.makedirs(plot_path, exist_ok=True)
        LOGGER.info(f"Creating plots in {plot_path}")

        plot_dict = dict()
        if self.cfg.train:
            plot_dict["train_loss_grad"] = self.train_loss_grad
            plot_dict["train_loss"] = self.train_loss
            plot_dict["val_loss"] = self.val_loss
            plot_dict["train_lr"] = self.train_lr
            plot_dict["grad_norm"] = torch.stack(self.grad_norm_train).cpu()
            plot_dict["val_tracker"] = self.val_tracker
            plot_dict["train_metrics"] = self.train_metrics
            plot_dict["val_metrics"] = self.val_metrics
            for key, value in self.train_metrics.items():
                plot_dict[key] = value
        plotter(self.cfg, plot_path, plot_dict)

    def _init_metrics(self):
        return {
            "mse": [],
            "mean": [],
            "mean_abs": [],
            "std": [],
            "dev_alpha_density": [],
            "dev_energy_density": [],
            "dev_pressure_density": [],
            "dev_number_density": [],
        }

    def get_u(self, N):
        # corresponds to x=-inf
        return torch.zeros(N, device=self.device)
