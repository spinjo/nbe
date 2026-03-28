"""Experiment without time evolution."""

import json
import math
import os
import random

import torch
from omegaconf import OmegaConf

from beans.utils.loss import HeteroscedasticLossWithScoreFunction, MDMMMSELoss
from beans.utils.xsampler import Deterministic, LogNormal
from experiments.base_experiment import BaseExperiment
from experiments.logger import LOGGER
from experiments.phi4.bath_n import NParticles
from experiments.phi4.plots import get_z_test, plotter
from experiments.utils import least_squares_linear_fit


class Phi4NExeriment(BaseExperiment):
    def init_physics_pre(self):
        rng = random.Random(self.cfg.model.seed)
        for _ in range(self.cfg.model.num_particles):
            p = OmegaConf.to_container(self.cfg.particle0, resolve=True)
            p["mass"] = self.cfg.model.mass
            p["dofs"] = self.cfg.model.dofs
            p["mass0"] = self.cfg.model.mass0
            T = self.cfg.model.temperature_mean
            p["temperature"] = max(0, rng.gauss(T, T * self.cfg.model.temperature_std_rel))
            self.cfg.particles.modules.append(OmegaConf.create(p))

    def init_physics_post(self):
        print(self.particles)
        self.xsampler = LogNormal(
            x0=self.cfg.model.mass0, s=self.cfg.bath.xsampler_s, device=self.device
        )
        self.xsampler_boundary = Deterministic(x0=0.0, device=self.device)

        self.bath = NParticles(
            particles=self.particles,
            coupling_mean=self.cfg.model.coupling_mean,
            coupling_std=self.cfg.model.coupling_mean * self.cfg.model.coupling_std_rel,
            coupling_seed=self.cfg.model.seed,
            mass0=self.cfg.model.mass0,
            mP=self.cfg.model.mP,
            include_NLO=self.cfg.model.include_NLO,
            gamma_scale=self.cfg.bath.gamma_scale,
        )

        self.loss_fn = HeteroscedasticLossWithScoreFunction(dtype=self.dtype)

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

    def batch_loss(self):  # TODO
        x = self.xsampler.sample((self.cfg.training.batchsize,))
        self.bath.fill_cache(x)

        x_boundary = self.xsampler_boundary.sample((1,))
        self.bath.fill_cache(x_boundary, cache="boundary")

        integrand, score_inner, score_outer, _ = self.bath.get_boltzmann_violation(
            nsamples=self.cfg.training.nsamples
        )
        loss_main, diagnostics = self.loss_fn(
            integrand, score_inner=score_inner, score_outer=score_outer
        )

        if self.cfg.bath.boundary == "minimal":
            penalties = self.bath.get_boundary_condition_minimal(cache="boundary")
            loss_boundary, loss_boundary_simple = self.boundary_fn(penalties)
        elif self.cfg.bath.boundary == "naive":
            penalties = self.bath.get_boundary_condition_naive(
                nsamples=self.cfg.training.nsamples, cache="boundary"
            )
            loss_boundary, loss_boundary_simple = self.boundary_fn(penalties)
        else:
            loss_boundary = torch.tensor(0.0, device=self.device, dtype=self.dtype)
            loss_boundary_simple = loss_boundary

        # loss (good gradients, to be used in backprop) vs loss_simple (interpretable, nicely goes down)
        loss = loss_main + loss_boundary
        loss_simple = diagnostics["loss_simple"] + loss_boundary_simple

        particle = self.particles[0]
        eta_density = (
            particle.get_eta_density(cache="boundary") - particle.eta_density_equi(cache="boundary")
        ) / particle.eta_density_equi(cache="boundary")
        energy_density = (
            particle.get_energy_density(cache="boundary")
            - particle.energy_density_equi(cache="boundary")
        ) / particle.energy_density_equi(cache="boundary")
        pressure_density = (
            particle.get_pressure_density(cache="boundary")
            - particle.pressure_density_equi(cache="boundary")
        ) / particle.pressure_density_equi(cache="boundary")
        number_density = (
            particle.get_number_density(cache="boundary")
            - particle.number_density_equi(cache="boundary")
        ) / particle.number_density_equi(cache="boundary")

        metrics = {
            "absdev_eta_density": eta_density.abs().mean(),
            "absdev_energy_density": energy_density.abs().mean(),
            "absdev_pressure_density": pressure_density.abs().mean(),
            "absdev_number_density": number_density.abs().mean(),
            "eta_density": particle.get_eta_density(cache="boundary").mean(),
            "energy_density": particle.get_energy_density(cache="boundary").mean(),
            "pressure_density": particle.get_pressure_density(cache="boundary").mean(),
            "number_density": particle.get_number_density(cache="boundary").mean(),
            "loss_main": loss_main,
            "loss_main_simple": diagnostics["loss_simple"],
            "loss_score_outer": diagnostics["loss_score_outer"],
            "loss_score_inner": diagnostics["loss_score_inner"],
            "loss_boundary": loss_boundary,
            "loss_boundary_simple": loss_boundary_simple,
            "mse": diagnostics["Delta"].square().mean(),
            "mean": diagnostics["Delta"].mean(),
            "mean_abs": diagnostics["Delta"].mean().abs(),
            "scale": particle.log_scale.exp()
            if hasattr(particle, "log_scale")
            else torch.tensor(1.0, device=self.device),
        }
        if not self.particles[0].is_boson:
            metrics["efficiency"] = particle.cache["default"]["norm"].mean()
        for i in range(len(self.boundary_fn.lambdas)):
            metrics[f"lambda_{i}"] = self.boundary_fn.lambdas[i]
        std = diagnostics["std"]
        if std is not None:
            metrics["std"] = std.mean()
        self.bath.clear_cache()
        return loss, loss_simple, metrics

    def validate(self, step):
        val_loss = super().validate(step)
        return val_loss

    @torch.no_grad()
    def evaluate(self):  # TODO
        self._eval_print()
        if self.cfg.evaluation.xdependence:
            self._eval_xdependence()

        if self.cfg.evaluation.fixed_x:
            self.results_fixed_x = {}
            x_boundary = self.xsampler_boundary.sample((1,))
            self._eval_fixed_x("boundary", x_boundary)

            x_shape = self.xsampler_boundary.sample((1,))
            for x in self.cfg.evaluation.x_points:
                x_tensor = x * torch.ones_like(x_shape)
                self._eval_fixed_x(f"x={x}", x_tensor)

    def _eval_print(self):
        LOGGER.info("Evaluating printable quantities...")
        x = self.xsampler_boundary.sample((1,))
        self.bath.fill_cache(x)

        integrand, score_inner, score_outer, _ = self.bath.get_boltzmann_violation(
            nsamples=self.cfg.evaluation.nsamples
        )
        _, diagnostics = self.loss_fn(integrand, score_inner=score_inner, score_outer=score_outer)
        dev, std = diagnostics["Delta"], diagnostics["std"]
        dev = dev.squeeze(0).cpu().mean().item()
        if std is not None:
            std = std.squeeze(0).cpu().mean().item()
        else:
            std = 0
        LOGGER.info(f"Collision integral = {dev:.2e} +/- {std:.2e}")

        if not self.particles[0].is_boson:
            LOGGER.info(
                f"Fermion acceptance rate: {self.particles[0].cache['default']['norm'].mean().item():.4f}"
            )

        x_boundary = self.xsampler_boundary.sample((1,))
        self.bath.fill_cache(x_boundary, cache="boundary")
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

    def _eval_xdependence(self):
        LOGGER.info("Evaluating x-dependence...")
        x = torch.linspace(
            math.log(self.cfg.evaluation.xrange[0]),
            math.log(self.cfg.evaluation.xrange[1]),
            self.cfg.evaluation.xrange[2],
        ).exp()

        xs = x.split(self.cfg.training.batchsize)
        self.results_xdependence = None
        for x in xs:
            self.bath.fill_cache(x)

            # evaluate moments
            particle = self.particles[0]
            eta_density = particle.get_eta_density()
            energy_density = particle.get_energy_density()
            pressure_density = particle.get_pressure_density()
            number_density = particle.get_number_density()
            entropy_density = particle.get_entropy_density()
            eta_density_rel = (
                eta_density - particle.eta_density_equi()
            ) / particle.eta_density_equi()
            energy_density_rel = (
                energy_density - particle.energy_density_equi()
            ) / particle.energy_density_equi()
            pressure_density_rel = (
                pressure_density - particle.pressure_density_equi()
            ) / particle.pressure_density_equi()
            number_density_rel = (
                number_density - particle.number_density_equi()
            ) / particle.number_density_equi()

            # loss evaluation
            losses_main_simple, dev, std, fluid_LHS, fluid_RHS = [], [], [], [], []
            diagnostics = {
                "df_dx": [],
                "1/H_x": [],
                "C": [],
                "Gamma_pls": [],
                "Gamma_mns": [],
                "Gamma_scale": [],
                "Delta": [],
            }
            for _ in range(self.cfg.evaluation.nbatches):
                integrand, _, _, diagnostic = self.bath.get_boltzmann_violation(
                    nsamples=self.cfg.training.nsamples, diagnostics=True
                )
                _, diagnostics2 = self.loss_fn(integrand, no_reduce=True)
                fluid_LHS0, fluid_RHS0 = self.bath.get_fluid_violation(
                    nsamples=self.cfg.training.nsamples
                )
                losses_main_simple.append(diagnostics2["loss_simple"])
                dev.append(diagnostics2["Delta"])
                std.append(diagnostics2["std"])
                fluid_LHS.append(fluid_LHS0)
                fluid_RHS.append(fluid_RHS0)
                for key, val in diagnostic.items():
                    diagnostics[key].append(val)
            losses_main_simple = torch.stack(losses_main_simple, dim=0).squeeze(dim=-1)
            dev = torch.stack(dev, dim=0).squeeze(dim=-1)
            std = torch.stack(std, dim=0).squeeze(dim=-1)
            fluid_LHS = torch.stack(fluid_LHS, dim=0).squeeze(dim=-1)
            fluid_RHS = torch.stack(fluid_RHS, dim=0).squeeze(dim=-1)
            diagnostics = {
                key: torch.stack(val, dim=0).squeeze(dim=-1) for key, val in diagnostics.items()
            }

            results_xdependence = {
                "x": x,
                "eta_density": eta_density,
                "energy_density": energy_density,
                "pressure_density": pressure_density,
                "number_density": number_density,
                "entropy_density": entropy_density,
                "eta_density_rel": eta_density_rel.abs(),
                "energy_density_rel": energy_density_rel.abs(),
                "pressure_density_rel": pressure_density_rel.abs(),
                "number_density_rel": number_density_rel.abs(),
                "Delta": diagnostics["Delta"],
                "Delta_abs": diagnostics["Delta"].abs(),
                "df_dx": diagnostics["df_dx"],
                "df_dx_abs": diagnostics["df_dx"].abs(),
                "1/H_x": diagnostics["1/H_x"],
                "C_abs": diagnostics["C"].abs(),
                "C/H_x abs": (diagnostics["C"] * diagnostics["1/H_x"]).abs(),
                "C/Gamma_pls abs": (diagnostics["C"] / diagnostics["Gamma_pls"]).abs(),
                "C/Gamma_mns abs": (diagnostics["C"] / diagnostics["Gamma_mns"]).abs(),
                "Gamma_scale": diagnostics["Gamma_scale"],
                "C": diagnostics["C"],
                "Gamma_pls": diagnostics["Gamma_pls"],
                "Gamma_mns": diagnostics["Gamma_mns"],
                "C/H_x": diagnostics["C"] * diagnostics["1/H_x"],
                "Gamma_pls/H_x": diagnostics["Gamma_pls"] * diagnostics["1/H_x"],
                "Gamma_mns/H_x": diagnostics["Gamma_mns"] * diagnostics["1/H_x"],
                "C/Gamma_pls": diagnostics["C"] / diagnostics["Gamma_pls"],
                "C/Gamma_mns": diagnostics["C"] / diagnostics["Gamma_mns"],
                "fluid_LHS": fluid_LHS,
                "fluid_RHS": fluid_RHS,
                "fluid_LHS abs": fluid_LHS.abs(),
                "fluid_RHS abs": fluid_RHS.abs(),
                "loss_main_simple": losses_main_simple,
                "dev": dev,
                "absdev": dev.abs(),
                "std": std,
            }
            for key, val in results_xdependence.items():
                results_xdependence[key] = val.detach().cpu()
            if self.results_xdependence is None:
                self.results_xdependence = results_xdependence
            else:
                for key in self.results_xdependence.keys():
                    self.results_xdependence[key] = torch.cat(
                        [self.results_xdependence[key], results_xdependence[key]], dim=-1
                    )

            self.bath.clear_cache()

    def _eval_fixed_x(self, label, x):
        LOGGER.info("Evaluating at fixed x...")
        self.bath.fill_cache(x)
        particle = self.particles[0]

        z = get_z_test().to(self.device)
        y = z.unsqueeze(0) * particle.temperature
        prob_learned = particle.get_log_prob(y).exp()
        f_learned = particle.get_f(y).squeeze(0)
        y, prob_learned = y.squeeze(0), prob_learned.squeeze(0)

        E_over_T = particle.get_energy(y).squeeze(0) / particle.temperature
        f_true = 1 / (E_over_T.exp() - particle.sign * 1)
        eta_true = particle.eta_density_equi()
        C_eta = particle.get_C_eta(y.unsqueeze(0)).squeeze(0)
        prob_true = f_true / (C_eta * eta_true)

        z = z.cpu()
        y = y.cpu()
        prob_learned = prob_learned.cpu()
        prob_true = prob_true.cpu()
        f_learned = f_learned.cpu()
        f_true = f_true.cpu()

        self.results_fixed_x[label] = {
            "z": z,
            "prob_learned": prob_learned,
            "prob_true": prob_true,
            "f_learned": f_learned,
            "f_true": f_true,
        }
        for key in ["weights_lin", "conc_lin", "rate_lin", "weights_sq", "conc_sq", "rate_sq"]:
            self.results_fixed_x[label][key] = (
                particle.generator.cache["default"][key].squeeze().detach().cpu()
            )

        # fit preparations
        temperature = particle.temperature
        z = get_z_test()
        y = z * temperature
        energy = particle.get_energy(y).squeeze()
        energy_rel = energy / temperature
        Phi_learned = torch.log((1 + particle.sign * f_learned) / f_learned)
        z = z.cpu()
        energy = energy.cpu()
        energy_rel = energy_rel.cpu()

        # fit
        slope, intercept, wrmse = least_squares_linear_fit(energy, Phi_learned)
        Phi_fit = slope * energy + intercept
        temperature_fit = 1 / slope
        chem_potential_fit = intercept * temperature
        LOGGER.info(
            f"Fit ({label}): T={temperature_fit:.4e}, mu={chem_potential_fit:.4e}, wrmse={wrmse:.4e}"
        )
        self.results_fixed_x[label]["fit"] = {
            "energy_rel": energy_rel,
            "Phi_fit": Phi_fit,
            "Phi_learned": Phi_learned,
            "temperature": temperature_fit,
            "chem_potential": chem_potential_fit,
            "wrmse": wrmse,
        }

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
            plot_dict["train_metrics"] = self.train_metrics
            plot_dict["val_metrics"] = self.val_metrics
        if self.cfg.evaluate:
            if self.cfg.evaluation.fixed_x:
                plot_dict["fixed_x"] = self.results_fixed_x
            if self.cfg.evaluation.xdependence:
                plot_dict["xdependence"] = self.results_xdependence
                plot_dict["x_many"] = self.xsampler.sample((1000000,)).detach().cpu()
        plotter(self.cfg, plot_path, plot_dict)

    def _init_metrics(self):
        metrics = {
            "loss_main": [],
            "loss_main_simple": [],
            "loss_score_outer": [],
            "loss_score_inner": [],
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
            "scale": [],
        }
        if not self.particles[0].is_boson:
            metrics["efficiency"] = []
        for i in range(len(self.boundary_fn.lambdas)):
            metrics[f"lambda_{i}"] = []
        return metrics
