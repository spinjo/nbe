"""Experiment without time evolution."""

import json
import math
import os

import torch

from beans.utils.loss import HeteroscedasticLossWithScoreFunction, MDMMMSELoss
from beans.utils.xsampler import Deterministic
from experiments.base_experiment import BaseExperiment
from experiments.detbal.bath import SingleParticleBath
from experiments.detbal.plots import get_z_test, plotter
from experiments.logger import LOGGER


class DetailedBalanceExperiment(BaseExperiment):
    def init_physics_pre(self):
        pass

    def init_physics_post(self):
        self.bath = SingleParticleBath(particle=self.particles[0])
        self.xsampler = Deterministic(x0=0.0, device=self.device)

        self.loss_fn = HeteroscedasticLossWithScoreFunction(
            dtype=self.dtype,
            heteroscedastic=self.cfg.bath.heteroscedastic,
        )
        if self.cfg.bath.boundary == "minimal":
            num_lambdas = 2
        elif self.cfg.bath.boundary == "naive":
            num_lambdas = 1
        else:
            num_lambdas = 0
        self.boundary_fn = MDMMMSELoss(
            mdmm=self.cfg.bath.boundary_mdmm,
            damping=self.cfg.bath.boundary_mdmm_damping,
            scale=1 / (2 * self.cfg.bath.boundary_std**2),
            num_lambdas=num_lambdas,
        )

        self.val_tracker = {}

    def _init_optimizer(self, param_groups=None):
        param_groups = [{"params": self.particles.parameters(), "lr": self.cfg.training.lr}]

        if self.cfg.bath.boundary_mdmm:
            param_groups.append(
                {
                    "params": [self.boundary_fn.lambdas],
                    "lr": -self.cfg.training.lr * self.cfg.training.mdmm_lr_multiplier,
                }
            )

        super()._init_optimizer(param_groups)

    def batch_loss(self):
        x = self.xsampler.sample((self.cfg.training.batchsize,))
        self.bath.fill_cache(x)

        if not self.cfg.bath.boundary_only:
            integrand, score = self.bath.get_collision_operator(nsamples=self.cfg.training.nsamples)
            loss_main, diagnostics = self.loss_fn(integrand, score_inner=score)
            loss_main_simple = diagnostics["loss_simple"]
            dev, std = diagnostics["Delta"], diagnostics["std"]
        else:
            loss_main = torch.tensor(0.0, device=self.device, dtype=self.dtype)
            loss_main_simple, dev, std = loss_main.clone(), loss_main.clone(), loss_main.clone()

        if self.cfg.bath.boundary == "minimal":
            penalties = self.bath.get_boundary_condition_minimal()
            loss_boundary, loss_boundary_simple = self.boundary_fn(penalties)
        elif self.cfg.bath.boundary == "naive":
            penalties = self.bath.get_boundary_condition_naive(nsamples=self.cfg.training.nsamples)
            loss_boundary, loss_boundary_simple = self.boundary_fn(penalties)
        else:
            loss_boundary = torch.tensor(0.0, device=self.device, dtype=self.dtype)
            loss_boundary_simple = loss_boundary

        # loss (good gradients, to be used in backprop) vs loss_simple (interpretable, nicely goes down)
        loss = loss_main + loss_boundary
        loss_simple = loss_main_simple + loss_boundary_simple

        particle = self.particles[0]
        eta_density = (
            particle.get_eta_density() - particle.eta_density_equi()
        ) / particle.eta_density_equi()
        energy_density = (
            particle.get_energy_density() - particle.energy_density_equi()
        ) / particle.energy_density_equi()
        pressure_density = (
            particle.get_pressure_density() - particle.pressure_density_equi()
        ) / particle.pressure_density_equi()
        number_density = (
            particle.get_number_density() - particle.number_density_equi()
        ) / particle.number_density_equi()

        metrics = {
            "absdev_eta_density": eta_density.abs().mean(),
            "absdev_energy_density": energy_density.abs().mean(),
            "absdev_pressure_density": pressure_density.abs().mean(),
            "absdev_number_density": number_density.abs().mean(),
            "eta_density": particle.get_eta_density().mean(),
            "energy_density": particle.get_energy_density().mean(),
            "pressure_density": particle.get_pressure_density().mean(),
            "number_density": particle.get_number_density().mean(),
            "loss_main": loss_main,
            "loss_main_simple": loss_main_simple,
            "loss_boundary": loss_boundary,
            "loss_boundary_simple": loss_boundary_simple,
            "mse": dev.square().mean(),
            "mean": dev.mean(),
            "mean_abs": dev.mean().abs(),
        }
        if not self.particles[0].is_boson:
            metrics["efficiency"] = particle.cache["default"]["norm"].mean()
        for i in range(len(self.boundary_fn.lambdas)):
            metrics[f"lambda_{i}"] = self.boundary_fn.lambdas[i]
        if std is not None:
            metrics["std"] = std.mean()
        self.bath.clear_cache()
        return loss, loss_simple, metrics

    @torch.no_grad()
    def validate(self, step):
        val_loss = super().validate(step)

        if self.cfg.evaluation.track_prob:
            x = self.xsampler.sample((1,))
            self.bath.fill_cache(x)

            y = get_z_test().to(self.device).unsqueeze(0) * self.particles[0].temperature
            prob_learned = self.particles[0].get_log_prob(y).exp()
            f_learned = self.particles[0].get_f(y).squeeze(0)
            y, prob_learned = y.squeeze(0), prob_learned.squeeze(0)

            z = y / self.particles[0].temperature
            f_true = 1 / (z.exp() - self.particles[0].sign * 1)
            eta_true = self.particles[0].eta_density_equi()
            prob_true = (
                self.particles[0].dofs
                * y**2
                / (4 * math.pi**2 * self.particles[0].get_energy(y).squeeze(0) * eta_true)
                * f_true
            )

            y = y.detach().cpu()
            prob_learned = prob_learned.detach().cpu()
            prob_true = prob_true.detach().cpu()
            f_learned = f_learned.detach().cpu()
            f_true = f_true.detach().cpu()

            self.val_tracker[step] = {
                "prob_learned": prob_learned,
                "prob_true": prob_true,
                "f_learned": f_learned,
                "f_true": f_true,
            }
            for key in ["weights_lin", "conc_lin", "rate_lin", "weights_sq", "conc_sq", "rate_sq"]:
                self.val_tracker[step][key] = (
                    self.particles[0].generator.cache["default"][key].squeeze().detach().cpu()
                )

            self.bath.clear_cache()

        return val_loss

    @torch.no_grad()
    def evaluate(self):
        self.validate(step="final")

        x = self.xsampler.sample((1,))
        self.bath.fill_cache(x)

        integrand, score = self.bath.get_collision_operator(nsamples=self.cfg.evaluation.nsamples)
        _, diagnostics = self.loss_fn(integrand, score_inner=score)
        dev = diagnostics["Delta"].squeeze(0).cpu().mean().item()
        if diagnostics["std"] is not None:
            std = diagnostics["std"].squeeze(0).cpu().mean().item()
        else:
            std = 0
        LOGGER.info(f"Collision integral = {dev:.2e} +/- {std:.2e}")

        if not self.particles[0].is_boson:
            LOGGER.info(
                f"Fermion acceptance rate: {self.particles[0].cache['default']['norm'].mean().item():.4f}"
            )

        if self.cfg.bath.boundary == "minimal":
            penalties = self.bath.get_boundary_condition_minimal()
            loss_boundary, loss_boundary_simple = self.boundary_fn(penalties)
        elif self.cfg.bath.boundary == "naive":
            penalties = self.bath.get_boundary_condition_naive(nsamples=self.cfg.training.nsamples)
            loss_boundary, loss_boundary_simple = self.boundary_fn(penalties)
        else:
            loss_boundary = torch.tensor(0.0, device=self.device, dtype=self.dtype)
            loss_boundary_simple = loss_boundary
        boundary_absdev = (loss_boundary_simple * 2 * self.cfg.bath.boundary_std**2) ** 0.5
        LOGGER.info(f"Boundary absdev = {boundary_absdev:.2e}")

        if self.cfg.save:
            cache_path = os.path.join(self.cfg.run_dir, "states", "cache.json")
            with open(cache_path, "w") as f:
                json.dump(self.particles[0].export_cache("default"), f, indent=2)

        self.bath.clear_cache()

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
        plotter(self.cfg, plot_path, plot_dict)

    def _init_metrics(self):
        metrics = {
            "loss_main": [],
            "loss_main_simple": [],
            "loss_boundary": [],
            "loss_boundary_simple": [],
            "absdev_eta_density": [],
            "absdev_energy_density": [],
            "absdev_pressure_density": [],
            "absdev_number_density": [],
            "eta_density": [],
            "energy_density": [],
            "pressure_density": [],
            "number_density": [],
            "mse": [],
            "mean": [],
            "mean_abs": [],
            "std": [],
        }
        if not self.particles[0].is_boson:
            metrics["efficiency"] = []
        for i in range(len(self.boundary_fn.lambdas)):
            metrics[f"lambda_{i}"] = []
        return metrics
