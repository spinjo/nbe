"""Experiment without time evolution."""

import math

import torch
from scipy.special import zeta
from torch import nn

from beans.utils.utils import HeteroscedasticLoss
from experiments.base_experiment import BaseExperiment
from experiments.detbal.collision import NaiveApproach, SingleParticleCollisionOperator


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

    def batch_loss(self):
        # placeholder
        x = self.get_x(self.cfg.training.batchsize)
        _, _, dev, std = self.collision.get_collision_operator(x)
        loss = self.loss_fn(dev, std)

        return loss, {}

    def evaluate(self):
        pass

    def validate(self, step):
        val_loss = super().validate(step)

        if True:
            x = self.get_x(1)
            y = 10 ** torch.linspace(-2, 2, 100000).unsqueeze(0)
            prob = self.particles[0].get_prob(x, y)
            y, prob = y.squeeze(), prob.squeeze()

            n = self.particles[0].get_number_density(x)
            T = (math.pi**2 / zeta(3) * n) ** (1 / 3)
            prob_true = y**2 / ((y / T).exp() - 1)
            prob_true /= torch.trapz(prob_true, y)

            u = torch.linspace(1e-5, 1 - 1e-5, 100000).unsqueeze(0)
            y0 = self.particles[0].param.u_to_y(u)
            prob_y = self.particles[0].get_prob(x, y0)
            prob_u = prob_y * self.particles[0].param.dy_du(y=y0)
            u1 = self.particles[0].param.y_to_u(y)
            prob_u_true = prob_true * self.particles[0].param.dy_du(y=y)

            import matplotlib.pyplot as plt

            y = y.detach().cpu()
            prob = prob.detach().cpu()
            prob_true = prob_true.detach().cpu()

            plt.plot(y, prob, label="learned")
            plt.plot(y, prob_true, label="true")
            plt.xscale("log")
            plt.legend(frameon=False)
            plt.show()

            u = u.detach().cpu()
            u1 = u1.detach().cpu()
            prob_u = prob_u.detach().cpu()
            prob_u_true = prob_u_true.detach().cpu()

            plt.plot(u.squeeze(), prob_u.squeeze(), label="learned")
            plt.plot(u1.squeeze(), prob_u_true.squeeze(), label="true")
            plt.legend(frameon=False)
            plt.ylim(0, 5)
            plt.show()

        return val_loss

    def plot(self):
        pass

    def _init_metrics(self):
        return {}

    def get_x(self, N):
        return torch.ones(N, device=self.device)
