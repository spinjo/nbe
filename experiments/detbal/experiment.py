"""Experiment without time evolution."""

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
        x = self.get_x(self.cfg.training.batchsize)
        dev, std, integrand, score = self.collision.get_collision_operator(
            x, nsamples=self.cfg.training.nsamples
        )
        loss_grad, loss = self.loss_fn(dev, std, integrand=integrand, score=score)

        metrics = {
            "mse": dev.square().mean(),
            "mean": dev.mean(),
            "mean_abs": dev.mean().abs(),
            "std": std.mean(),
        }
        return loss_grad, loss, metrics

    def validate(self, step):
        val_loss = super().validate(step)

        if self.cfg.evaluation.track_prob:
            x = self.get_x(1)
            self.collision.fill_cache(x)

            y = get_y_test().to(self.device).unsqueeze(0)
            prob_learned = self.particles[0].get_log_prob(y).exp()
            f_learned = self.particles[0].get_f(y).squeeze(0)
            y, prob_learned = y.squeeze(0), prob_learned.squeeze(0)

            sign = -1 if self.particles[0].is_boson else 1
            f_true = 1 / (y.exp() + sign * 1)
            eta_true = 1 / 24 if self.particles[0].is_boson else 1 / 48
            prob_true = y / (2 * math.pi**2 * eta_true) * f_true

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

        x = self.get_x(1)
        self.collision.fill_cache(x)
        dev, std, _, _ = self.collision.get_collision_operator(
            x, nsamples=self.cfg.evaluation.nsamples
        )
        dev, std = dev.squeeze(0).cpu().item(), std.squeeze(0).cpu().item()
        LOGGER.info(f"Collision integral = {dev:.2e} +/- {std:.2e}")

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
        return {"mse": [], "mean": [], "mean_abs": [], "std": []}

    def get_x(self, N):
        return torch.ones(N, device=self.device)
