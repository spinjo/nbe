"""Experiment without time evolution."""

import math
import os

import torch
from scipy.special import zeta
from torch import nn

from beans.utils.utils import HeteroscedasticLoss
from experiments.base_experiment import BaseExperiment
from experiments.detbal.collision import NaiveApproach, SingleParticleCollisionOperator
from experiments.detbal.plots import get_y_test, plotter
from experiments.logger import LOGGER


class DetailedBalanceExperiment(BaseExperiment):
    def init_physics(self):
        kwargs = dict(particle=self.particles[0], nsamples=self.cfg.training.nsamples)
        if self.cfg.physics.approach == "full":
            self.collision = SingleParticleCollisionOperator(
                momentum_importance_sampling=self.cfg.physics.momentum_importance_sampling, **kwargs
            )
        elif self.cfg.physics.approach == "naive":
            self.collision = NaiveApproach(**kwargs)
        else:
            raise ValueError(f"Unknown approach {self.cfg.approach}")

        if self.cfg.physics.freeze_alpha:
            self.particles[0].net_alpha.requires_grad_(False)

        self.loss_fn = HeteroscedasticLoss() if self.cfg.training.heteroscedastic else nn.MSELoss()

        # TODO: make this nicer
        self.val_probs = dict()

    def batch_loss(self):
        # placeholder
        x = self.get_x(self.cfg.training.batchsize)
        _, _, dev, std = self.collision.get_collision_operator(x)
        loss = self.loss_fn(dev, std)

        return loss, dict()

    def validate(self, step):
        val_loss = super().validate(step)

        if self.cfg.evaluation.track_prob:
            x = self.get_x(1)
            y = get_y_test().unsqueeze(0)
            prob_learned = self.particles[0].get_prob(x, y)
            y, prob_learned = y.squeeze(), prob_learned.squeeze()

            n = self.particles[0].get_number_density(x)
            T = (math.pi**2 / zeta(3) * n) ** (1 / 3)
            prob_true = y**2 / ((y / T).exp() - 1)
            prob_true /= torch.trapz(prob_true, y)

            y = y.detach().cpu()
            prob_learned = prob_learned.detach().cpu()
            prob_true = prob_true.detach().cpu()

            self.val_probs[step] = {"prob_learned": prob_learned, "prob_true": prob_true}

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
            plot_dict["val_probs"] = self.val_probs
            for key, value in self.train_metrics.items():
                plot_dict[key] = value
        plotter(self.cfg, plot_path, plot_dict)

    def _init_metrics(self):
        return dict()

    def get_x(self, N):
        return torch.ones(N, device=self.device)
