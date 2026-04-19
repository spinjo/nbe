"""Experiment without time evolution."""

import json
import math
import os

import torch
from hydra.utils import instantiate

from beans.loss import REINFORCEStudentTLoss
from beans.xsampler import Deterministic, LogNormal
from experiments.base_experiment import BaseExperiment
from experiments.logger import LOGGER
from experiments.phi4.plots import get_z_test, plotter
from experiments.utils import (
    fit_temperature_chem_potential,
    least_squares_linear_fit,
    trapezoidal_weights,
)


class Phi4SingleExperiment(BaseExperiment):
    def init_physics_pre(self):
        assert self.cfg.approach.mode in ["boltzmann", "detbal", "detbal2"], (
            f"Unknown mode: {self.cfg.approach.mode}"
        )

        if self.cfg.model.equilibrium:
            self.cfg.particle1.learn_temperature = True
            self.cfg.particles.modules[0] = self.cfg.particle1

        self.cfg.particles.modules[0].scale = self.cfg.approach.scale
        self.cfg.particles.modules[0].mass = self.cfg.model.mass
        self.cfg.particles.modules[0].mass0 = self.cfg.model.mass0
        self.cfg.particles.modules[0].dofs = self.cfg.model.dofs
        self.cfg.particles.modules[0].temperature = self.cfg.model.temperature
        self.cfg.particles.modules[0].is_boson = self.cfg.model.is_boson

    def init_physics_post(self):
        self.xsampler = LogNormal(
            x0=self.cfg.model.mass0, s=self.cfg.approach.scale, device=self.device
        )
        self.xsampler_boundary = Deterministic(x0=0.0, device=self.device)

        self.bath = instantiate(self.cfg.bath, particles=self.particles, use_gpu=self.cfg.gpus != 0)

        self.loss_fn = REINFORCEStudentTLoss(nu=self.cfg.approach.nu)

        if self.cfg.approach.boundary == "minimal":
            num_lambdas = 3
        elif self.cfg.approach.boundary == "naive":
            num_lambdas = 1
        else:
            num_lambdas = 0
        self.boundary_fn = instantiate(self.cfg.boundary, num_lambdas=num_lambdas)

    def _init_optimizer(self, param_groups=None):
        param_groups = [{"params": self.particles.parameters(), "lr": self.cfg.training.lr}]

        if self.cfg.boundary.mdmm:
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

        x_boundary = (
            self.xsampler_boundary.sample((1,)) if self.cfg.approach.mode == "boltzmann" else x
        )
        self.bath.fill_cache(x_boundary, cache="boundary")

        integrand, logprob_inner, logprob_outer, _, _ = self.bath.get_violation(
            mode=self.cfg.approach.mode,
            nsamples=self.cfg.training.nsamples,
            nsamples_y1=self.cfg.training.nsamples_y1,
        )
        loss_main, diagnostics = self.loss_fn(
            integrand, logprob_inner=logprob_inner, logprob_outer=logprob_outer
        )

        if self.cfg.approach.boundary == "minimal":
            penalties = self.bath.get_boundary_condition_minimal(cache="boundary")
            loss_boundary, loss_boundary_mse = self.boundary_fn(penalties)
        elif self.cfg.approach.boundary == "naive":
            penalties = self.bath.get_boundary_condition_naive(
                nsamples=self.cfg.training.nsamples, cache="boundary"
            )
            loss_boundary, loss_boundary_mse = self.boundary_fn(penalties)
        else:
            loss_boundary = torch.tensor(0.0, device=self.device, dtype=self.dtype)
            loss_boundary_mse = loss_boundary

        # loss (good gradients, to be used in backprop) vs loss_nll (interpretable, nicely goes down)
        loss = loss_main + loss_boundary
        loss_simple = diagnostics["loss_nll"] + loss_boundary_mse

        particle = self.particles[0]
        eta_density = (
            particle.get_eta_density(cache="boundary")
            - particle.eta_density_boundary(cache="boundary")
        ) / particle.eta_density_boundary(cache="boundary")
        energy_density = (
            particle.get_energy_density(cache="boundary")
            - particle.energy_density_boundary(cache="boundary")
        ) / particle.energy_density_boundary(cache="boundary")
        pressure_density = (
            particle.get_pressure_density(cache="boundary")
            - particle.pressure_density_boundary(cache="boundary")
        ) / particle.pressure_density_boundary(cache="boundary")
        number_density = (
            particle.get_number_density(cache="boundary")
            - particle.number_density_boundary(cache="boundary")
        ) / particle.number_density_boundary(cache="boundary")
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
            "loss_simple": loss_simple,
            "loss_nll": diagnostics["loss_nll"],
            "loss_reinforce_outer": diagnostics["loss_reinforce_outer"],
            "loss_reinforce_inner": diagnostics["loss_reinforce_inner"],
            "loss_boundary": loss_boundary,
            "loss_boundary_mse": loss_boundary_mse,
            "Delta": diagnostics["Delta"].mean(),
            "Delta_abs": diagnostics["Delta"].mean().abs(),
            "t_sq": diagnostics["t_sq"].mean(),
        }
        if self.cfg.training.nsamples_y1 > 1:
            metrics["n_y1sampling-wins_min"] = diagnostics["ncrit"].min()
            metrics["n_y1sampling-wins_max"] = diagnostics["ncrit"].max()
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
    def evaluate(self):
        self._eval_print()
        if self.cfg.evaluation.xdependence:
            self._eval_xdependence()

        if self.cfg.evaluation.fixed_x:
            self.results_fixed_x = {}

            if self.cfg.approach.mode == "boltzmann":
                x_boundary = self.xsampler_boundary.sample((1,))
                self._eval_fixed_x("boundary", x_boundary)

            for x in self.cfg.evaluation.x_points:
                x_tensor = torch.full((1,), x)
                self._eval_fixed_x(f"x={x}", x_tensor)

    def _eval_print(self):
        LOGGER.info("Evaluating printable quantities...")
        x = self.xsampler_boundary.sample((1,))
        self.bath.fill_cache(x)

        integrand, logprob_inner, logprob_outer, _, _ = self.bath.get_violation(
            mode=self.cfg.approach.mode,
            nsamples=self.cfg.evaluation.nsamples,
            nsamples_y1=self.cfg.training.nsamples_y1,
        )
        _, diagnostics = self.loss_fn(
            integrand, logprob_inner=logprob_inner, logprob_outer=logprob_outer
        )
        Delta, std = diagnostics["Delta"], diagnostics["std"]
        Delta = Delta.squeeze(0).cpu().mean().item()
        if std is not None:
            std = std.squeeze(0).cpu().mean().item()
        else:
            std = 0
        LOGGER.info(f"Collision integral = {Delta:.2e} +/- {std:.2e}")

        x_boundary = (
            self.xsampler_boundary.sample((1,)) if self.cfg.approach.mode == "boltzmann" else x
        )
        self.bath.fill_cache(x_boundary, cache="boundary")
        if self.cfg.approach.boundary == "minimal":
            penalties = self.bath.get_boundary_condition_minimal()
            loss_boundary, loss_boundary_mse = self.boundary_fn(penalties)
        elif self.cfg.approach.boundary == "naive":
            penalties = self.bath.get_boundary_condition_naive(nsamples=self.cfg.training.nsamples)
            loss_boundary, loss_boundary_mse = self.boundary_fn(penalties)
        else:
            loss_boundary = torch.tensor(0.0, device=self.device, dtype=self.dtype)
            loss_boundary_mse = loss_boundary
        boundary_absdev = (loss_boundary_mse * 2 * self.cfg.boundary.std**2) ** 0.5
        LOGGER.info(f"Boundary absdev = {boundary_absdev:.2e}")

        if self.cfg.save and not self.cfg.model.equilibrium:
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
                eta_density - particle.eta_density_boundary()
            ) / particle.eta_density_boundary()
            energy_density_rel = (
                energy_density - particle.energy_density_boundary()
            ) / particle.energy_density_boundary()
            pressure_density_rel = (
                pressure_density - particle.pressure_density_boundary()
            ) / particle.pressure_density_boundary()
            number_density_rel = (
                number_density - particle.number_density_boundary()
            ) / particle.number_density_boundary()

            temperature_fit, chem_potential_fit, _ = fit_temperature_chem_potential(
                particle, steps=self.cfg.training.nsamples
            )

            # loss evaluation
            loss_nll, Delta, std, t_sq, fluid_LHS, fluid_RHS = [], [], [], [], [], []
            diagnostics = {
                "df_dlogx": [],
                "H": [],
                "C": [],
                "Gamma_pls": [],
                "Gamma_mns": [],
                "normalization": [],
                "Delta": [],
            }
            for _ in range(self.cfg.evaluation.nbatches):
                integrand, _, _, diagnostic, _ = self.bath.get_violation(
                    mode=self.cfg.approach.mode,
                    nsamples=self.cfg.training.nsamples,
                    nsamples_y1=self.cfg.training.nsamples_y1,
                )
                _, diagnostics2 = self.loss_fn(integrand, no_reduce=True)
                fluid_LHS0, fluid_RHS0 = self.bath.get_fluid_violation(
                    mode=self.cfg.approach.mode, nsamples=self.cfg.training.nsamples
                )
                loss_nll.append(diagnostics2["loss_nll"])
                Delta.append(diagnostics2["Delta"])
                std.append(diagnostics2["std"])
                t_sq.append(diagnostics2["t_sq"])
                fluid_LHS.append(fluid_LHS0)
                fluid_RHS.append(fluid_RHS0)
                for key, val in diagnostic.items():
                    diagnostics[key].append(val)
                self.bath.clear_results()
            loss_nll = torch.stack(loss_nll, dim=0).mean(dim=-2).squeeze(dim=-1)[..., 0]
            Delta = torch.stack(Delta, dim=0).mean(dim=-2).squeeze(dim=-1)[..., 0]
            std = torch.stack(std, dim=0).mean(dim=-2).squeeze(dim=-1)[..., 0]
            t_sq = torch.stack(t_sq, dim=0).mean(dim=-2).squeeze(dim=-1)[..., 0]
            fluid_LHS = torch.stack(fluid_LHS, dim=0).squeeze(dim=-1)
            fluid_RHS = torch.stack(fluid_RHS, dim=0).squeeze(dim=-1)
            diagnostics = {
                key: torch.stack(val, dim=0).squeeze(dim=-1)[..., 0]
                for key, val in diagnostics.items()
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
                "temperature": temperature_fit,
                "chem_potential": chem_potential_fit,
                "df_dlogx": diagnostics["df_dlogx"],
                "df_dlogx abs": diagnostics["df_dlogx"].abs(),
                "H": diagnostics["H"],
                "C_abs": diagnostics["C"].abs(),
                "C/H abs": (diagnostics["C"] / diagnostics["H"]).abs(),
                "C/Gamma_pls abs": (diagnostics["C"] / diagnostics["Gamma_pls"]).abs(),
                "C/Gamma_mns abs": (diagnostics["C"] / diagnostics["Gamma_mns"]).abs(),
                "normalization": diagnostics["normalization"],
                "C": diagnostics["C"],
                "Gamma_pls": diagnostics["Gamma_pls"],
                "Gamma_mns": diagnostics["Gamma_mns"],
                "C/H": diagnostics["C"] / diagnostics["H"],
                "Gamma_pls/H": diagnostics["Gamma_pls"] / diagnostics["H"],
                "Gamma_mns/H": diagnostics["Gamma_mns"] / diagnostics["H"],
                "C/Gamma_pls": diagnostics["C"] / diagnostics["Gamma_pls"],
                "C/Gamma_mns": diagnostics["C"] / diagnostics["Gamma_mns"],
                "fluid_LHS": fluid_LHS,
                "fluid_RHS": fluid_RHS,
                "fluid_LHS abs": fluid_LHS.abs(),
                "fluid_RHS abs": fluid_RHS.abs(),
                "loss_nll": loss_nll,
                "Delta": Delta,
                "Delta_abs": Delta.abs(),
                "std": std,
                "t_sq": t_sq.abs(),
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

        m_over_T = particle.get_mass().item() / particle.temperature
        z = get_z_test(m_over_T).to(self.device)
        y = z.unsqueeze(0) * particle.temperature
        prob_learned = particle.get_log_prob(y).exp()
        f_learned = particle.get_f(y).squeeze(0)
        y, prob_learned = y.squeeze(0), prob_learned.squeeze(0)

        E_over_T = particle.get_energy(y).squeeze(0) / particle.temperature
        f_true = 1 / (E_over_T.exp() - particle.sign * 1)
        eta_true = particle.eta_density_boundary()
        C_eta = particle.get_log_C_eta(y.unsqueeze(0)).squeeze(0).exp()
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
            "m_over_T": m_over_T,
        }
        if not self.cfg.model.equilibrium:
            for key in ["weights", "conc", "rate"]:
                self.results_fixed_x[label][key] = (
                    particle.generator.cache["default"][key].squeeze().detach().cpu()
                )

        # fit preparations
        temperature = particle.temperature
        y = z * temperature
        energy = particle.get_energy(y.to(self.device)).squeeze().cpu()
        energy_rel = energy / temperature
        Phi_learned = torch.log((1 + particle.sign * f_learned) / f_learned)

        # fit
        w = f_learned * trapezoidal_weights(energy)
        slope, intercept, wrmse = least_squares_linear_fit(energy, Phi_learned, w)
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
            "loss_simple": [],
            "loss_nll": [],
            "loss_reinforce_outer": [],
            "loss_reinforce_inner": [],
            "loss_boundary": [],
            "loss_boundary_mse": [],
            "absdev_eta_density": [],
            "absdev_energy_density": [],
            "absdev_pressure_density": [],
            "absdev_number_density": [],
            "eta_density": [],
            "energy_density": [],
            "pressure_density": [],
            "number_density": [],
            "Delta": [],
            "Delta_abs": [],
            "std": [],
            "t_sq": [],
        }
        if not self.particles[0].is_boson:
            metrics["efficiency"] = []
        for i in range(len(self.boundary_fn.lambdas)):
            metrics[f"lambda_{i}"] = []
        if self.cfg.training.nsamples_y1 > 1:
            metrics["n_y1sampling-wins_min"] = []
            metrics["n_y1sampling-wins_max"] = []
        return metrics
