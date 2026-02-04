"""Experiment without time evolution."""

import math
import os

import torch
from torch import nn

from beans.utils.utils import HeteroscedasticLoss
from experiments.base_experiment import BaseExperiment
from experiments.detbal.collision import SingleParticleCollisionOperator
from experiments.detbal.plots import get_y_test, plotter
from experiments.logger import LOGGER


class DetailedBalanceExperiment(BaseExperiment):
    def init_physics(self):
        kwargs = dict(particle=self.particles[0], nsamples=self.cfg.training.nsamples)

        self.collision = SingleParticleCollisionOperator(
            momentum_importance_sampling=self.cfg.physics.momentum_importance_sampling, **kwargs
        )
        if self.cfg.physics.freeze_alpha:
            self.particles[0].net_alpha.requires_grad_(False)

        self.loss_fn = HeteroscedasticLoss() if self.cfg.training.heteroscedastic else nn.MSELoss()

        # TODO: make this nicer
        self.val_tracking = {}

    def batch_loss(self):
        # placeholder
        x = self.get_x(self.cfg.training.batchsize)
        dev, std, dev_detach, std_detach = self.collision.get_collision_operator(x)
        loss = self.loss_fn(dev, std)
        loss_detach = self.loss_fn(dev_detach, std_detach)
        mse = dev_detach.square().mean()
        std = std_detach.mean()
        mean = dev_detach.mean()

        self.collision.reset_cache()
        return loss, {
            "loss_detach": loss_detach,
            "mse": mse,
            "mean": mean,
            "mean_abs": mean.abs(),
            "std": std,
        }

    def validate(self, step):
        val_loss = super().validate(step)

        if self.cfg.evaluation.track_prob:
            x = self.get_x(1)
            y = get_y_test().unsqueeze(0)
            prob_learned = self.particles[0].get_prob(x, y)
            y, prob_learned = y.squeeze(0), prob_learned.squeeze(0)

            f_true = 1 / (y.exp() - 1)
            prob_true = 6 * y / math.pi**2 * f_true

            y = y.detach().cpu()
            prob_learned = prob_learned.detach().cpu()
            prob_true = prob_true.detach().cpu()

            self.val_tracking[step] = {"prob_learned": prob_learned, "prob_true": prob_true}
            for key in ["weights", "concentration", "rate"]:
                self.val_tracking[step][key] = self.particles[0].generator.cache[key].detach().cpu()

            self.collision.reset_cache()

        return val_loss

    def evaluate(self):
        pass

    def plot(self):
        plot_path = os.path.join(self.cfg.run_dir, f"plots_{self.cfg.run_idx}")
        os.makedirs(plot_path, exist_ok=True)
        LOGGER.info(f"Creating plots in {plot_path}")

        plot_dict = dict()
        if self.cfg.train:
            plot_dict["train_loss"] = self.train_loss
            plot_dict["val_loss"] = self.val_loss
            plot_dict["train_lr"] = self.train_lr
            plot_dict["grad_norm"] = torch.stack(self.grad_norm_train).cpu()
            plot_dict["val_tracking"] = self.val_tracking
            plot_dict["train_metrics"] = self.train_metrics
            plot_dict["val_metrics"] = self.val_metrics
            for key, value in self.train_metrics.items():
                plot_dict[key] = value
        plotter(self.cfg, plot_path, plot_dict)

    def _init_metrics(self):
        return {"loss_detach": [], "mse": [], "mean": [], "mean_abs": [], "std": []}

    def get_x(self, N):
        return torch.ones(N, device=self.device)
