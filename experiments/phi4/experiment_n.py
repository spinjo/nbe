"""Experiment without time evolution."""

import math
import os
import random

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from beans.loss import REINFORCEStudentTLoss
from beans.xsampler import Deterministic, LogNormal
from experiments.base_experiment import BaseExperiment
from experiments.logger import LOGGER
from experiments.phi4.plots_n import get_z_test, plotter
from experiments.utils import (
    fit_temperature_chem_potential,
    least_squares_linear_fit,
    trapezoidal_weights,
)


class Phi4NExperiment(BaseExperiment):
    def init_physics_pre(self):
        rng = random.Random(self.cfg.model.seed)
        if self.cfg.model.equilibrium:
            self.cfg.particle1.learn_temperature = True
        cfg_particle = self.cfg.particle1 if self.cfg.model.equilibrium else self.cfg.particle0

        for ip in range(self.cfg.model.num_particles):
            p = OmegaConf.to_container(cfg_particle, resolve=True)
            p["mass"] = self.cfg.model.mass
            p["dofs"] = self.cfg.model.dofs
            p["mass0"] = self.cfg.model.mass0
            T = self.cfg.model.temperature_mean
            p["temperature"] = max(0, rng.gauss(T, T * self.cfg.model.temperature_std_rel))
            p["scale"] = self.cfg.approach.scale
            self.cfg.particles.modules.append(OmegaConf.create(p))
            LOGGER.info(f"Generated particle {ip} with temperature={p['temperature']:.4e}")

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
        num_lambdas *= len(self.particles)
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

        x_boundary = self.xsampler_boundary.sample((1,))
        self.bath.fill_cache(x_boundary, cache="boundary")

        integrand, logprob_inner, logprob_outer, _, _ = self.bath.get_violation(
            mode="boltzmann",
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

        metrics = {
            "loss_main": loss_main,
            "loss_simple": loss_simple,
            "loss_nll": diagnostics["loss_nll"],
            "loss_reinforce_outer": diagnostics["loss_reinforce_outer"],
            "loss_reinforce_inner": diagnostics["loss_reinforce_inner"],
            "loss_boundary": loss_boundary,
            "loss_boundary_mse": loss_boundary_mse,
            "Delta": diagnostics["Delta"].mean(),
            "Delta_abs": diagnostics["Delta"].mean().abs(),
            "std": diagnostics["std"].mean(),
            "t_sq": diagnostics["t_sq"].mean(),
        }
        if self.cfg.training.nsamples_y1 > 1:
            metrics["n_y1sampling-wins_min"] = diagnostics["ncrit"].min()
            metrics["n_y1sampling-wins_max"] = diagnostics["ncrit"].max()
        self.bath.clear_cache()
        return loss, loss_simple, metrics

    def validate(self, step):
        val_loss = super().validate(step)
        return val_loss

    @torch.no_grad()
    def evaluate(self):
        if self.cfg.evaluation.xdependence:
            self._eval_xdependence()

        if self.cfg.evaluation.fixed_x:
            self.results_fixed_x = {}
            x_boundary = self.xsampler_boundary.sample((1,))
            self._eval_fixed_x("boundary", x_boundary)

            for x in self.cfg.evaluation.x_points:
                x_tensor = torch.full((1,), x)
                self._eval_fixed_x(f"x={x}", x_tensor)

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
            contributions_batches = {}
            contributions_diff_batches = {}
            for ip in range(len(self.particles)):
                contributions_batches[ip] = {}
                contributions_diff_batches[ip] = {}
                for proc in self.bath.process_list_by_particle[ip]:
                    for symbol in ["+", "-"]:
                        contributions_batches[ip][f"{proc} ({symbol})"] = []
                    contributions_diff_batches[ip][f"{proc}"] = []
            for _ in range(self.cfg.evaluation.nbatches):
                integrand, _, _, diagnostic, _ = self.bath.get_violation(
                    mode="boltzmann",
                    nsamples=self.cfg.training.nsamples,
                    nsamples_y1=self.cfg.training.nsamples_y1,
                )
                fluid_LHS_batch, fluid_RHS_batch = self.bath.get_fluid_violation(
                    mode="boltzmann", nsamples=self.cfg.training.nsamples
                )
                fluid_LHS.append(fluid_LHS_batch)
                fluid_RHS.append(fluid_RHS_batch)
                _, diagnostics2 = self.loss_fn(integrand, no_reduce=True)
                loss_nll.append(diagnostics2["loss_nll"])
                Delta.append(diagnostics2["Delta"])
                std.append(diagnostics2["std"])
                t_sq.append(diagnostics2["t_sq"])
                for key, val in diagnostic.items():
                    diagnostics[key].append(val)
                for ip in range(len(self.particles)):
                    for proc in self.bath.process_list_by_particle[ip]:
                        vals_by_sign = {}
                        for sign, symbol in [("pls", "+"), ("mns", "-")]:
                            val = proc.results["default"][f"integrand_{sign}"]
                            val = val.mean(dim=-1).mean(dim=-1)
                            contributions_batches[ip][f"{proc} ({symbol})"].append(val)
                            vals_by_sign[sign] = val
                        contributions_diff_batches[ip][f"{proc}"].append(
                            (vals_by_sign["pls"] - vals_by_sign["mns"]).abs()
                        )
                self.bath.clear_results()
            loss_nll = torch.stack(loss_nll, dim=0).mean(dim=-2).squeeze(dim=-1)
            Delta = torch.stack(Delta, dim=0).mean(dim=-2).squeeze(dim=-1)
            std = torch.stack(std, dim=0).mean(dim=-2).squeeze(dim=-1)
            t_sq = torch.stack(t_sq, dim=0).mean(dim=-2).squeeze(dim=-1)
            fluid_LHS = torch.stack(fluid_LHS, dim=0).squeeze(dim=-1)
            fluid_RHS = torch.stack(fluid_RHS, dim=0).squeeze(dim=-1)
            diagnostics = {
                key: torch.stack(val, dim=0).squeeze(dim=-1) for key, val in diagnostics.items()
            }
            contributions_stacked = {}
            contributions_diff_stacked = {}
            for ip in range(len(self.particles)):
                contributions_stacked[ip] = {}
                contributions_diff_stacked[ip] = {}
                for label, vals in contributions_batches[ip].items():
                    contributions_stacked[ip][label] = torch.stack(vals, dim=0)
                for label, vals in contributions_diff_batches[ip].items():
                    contributions_diff_stacked[ip][label] = torch.stack(vals, dim=0)
            results_xdependence_all = None

            for ip, particle in enumerate(self.particles):
                # evaluate moments
                particle = self.particles[ip]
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
                    "df_dlogx": diagnostics["df_dlogx"][..., ip],
                    "df_dlogx abs": diagnostics["df_dlogx"][..., ip].abs(),
                    "C_abs": diagnostics["C"][..., ip].abs(),
                    "C/H abs": (diagnostics["C"][..., ip] / diagnostics["H"][..., 0]).abs(),
                    "C/Gamma_pls abs": (
                        diagnostics["C"][..., ip] / diagnostics["Gamma_pls"][..., ip]
                    ).abs(),
                    "C/Gamma_mns abs": (
                        diagnostics["C"][..., ip] / diagnostics["Gamma_mns"][..., ip]
                    ).abs(),
                    "normalization": diagnostics["normalization"][..., ip],
                    "C": diagnostics["C"][..., ip],
                    "Gamma_pls": diagnostics["Gamma_pls"][..., ip],
                    "Gamma_mns": diagnostics["Gamma_mns"][..., ip],
                    "C/H": diagnostics["C"][..., ip] / diagnostics["H"][..., 0],
                    "Gamma_pls/H": diagnostics["Gamma_pls"][..., ip] / diagnostics["H"][..., 0],
                    "Gamma_mns/H": diagnostics["Gamma_mns"][..., ip] / diagnostics["H"][..., 0],
                    "C/Gamma_pls": diagnostics["C"][..., ip] / diagnostics["Gamma_pls"][..., ip],
                    "C/Gamma_mns": diagnostics["C"][..., ip] / diagnostics["Gamma_mns"][..., ip],
                    "loss_nll": loss_nll[..., ip],
                    "Delta": Delta[..., ip],
                    "Delta_abs": Delta[..., ip].abs(),
                    "std": std[..., ip],
                    "t_sq": t_sq[..., ip],
                }
                initiate = results_xdependence_all is None
                for key, val in results_xdependence.items():
                    results_xdependence[key] = val.detach().cpu()
                    if initiate:
                        if results_xdependence_all is None:
                            results_xdependence_all = {key: {ip: results_xdependence[key]}}
                        else:
                            results_xdependence_all[key] = {ip: results_xdependence[key]}
                    else:
                        results_xdependence_all[key][ip] = results_xdependence[key]

            results_xdependence_all["H"] = diagnostics["H"][..., 0].detach().cpu()
            results_xdependence_all["fluid_LHS"] = fluid_LHS.detach().cpu()
            results_xdependence_all["fluid_RHS"] = fluid_RHS.detach().cpu()

            results_xdependence_all["contributions"] = {}
            results_xdependence_all["contributions_diff"] = {}
            for ip in range(len(self.particles)):
                results_xdependence_all["contributions"][ip] = {}
                results_xdependence_all["contributions_diff"][ip] = {}
                for label, v in contributions_stacked[ip].items():
                    results_xdependence_all["contributions"][ip][label] = v.detach().cpu()
                for label, v in contributions_diff_stacked[ip].items():
                    results_xdependence_all["contributions_diff"][ip][label] = v.detach().cpu()

            results_xdependence_all["eta_density_total"] = torch.stack(
                [results_xdependence_all["eta_density"][ip] for ip in range(len(self.particles))]
            ).sum(dim=0)
            results_xdependence_all["number_density_total"] = torch.stack(
                [results_xdependence_all["number_density"][ip] for ip in range(len(self.particles))]
            ).sum(dim=0)
            results_xdependence_all["energy_density_total"] = torch.stack(
                [results_xdependence_all["energy_density"][ip] for ip in range(len(self.particles))]
            ).sum(dim=0)
            results_xdependence_all["pressure_density_total"] = torch.stack(
                [
                    results_xdependence_all["pressure_density"][ip]
                    for ip in range(len(self.particles))
                ]
            ).sum(dim=0)
            results_xdependence_all["entropy_density_total"] = torch.stack(
                [
                    results_xdependence_all["entropy_density"][ip]
                    for ip in range(len(self.particles))
                ]
            ).sum(dim=0)
            results_xdependence_all["loss_nll_total"] = torch.stack(
                [results_xdependence_all["loss_nll"][ip] for ip in range(len(self.particles))]
            ).sum(dim=0)

            if self.results_xdependence is None:
                self.results_xdependence = results_xdependence_all
            else:
                for key in self.results_xdependence.keys():
                    if key in ("contributions", "contributions_diff"):
                        for ip in range(len(self.particles)):
                            for label in self.results_xdependence[key][ip]:
                                self.results_xdependence[key][ip][label] = torch.cat(
                                    [
                                        self.results_xdependence[key][ip][label],
                                        results_xdependence_all[key][ip][label],
                                    ],
                                    dim=-1,
                                )
                    elif isinstance(self.results_xdependence[key], dict):
                        for ip in range(len(self.particles)):
                            self.results_xdependence[key][ip] = torch.cat(
                                [
                                    self.results_xdependence[key][ip],
                                    results_xdependence_all[key][ip],
                                ],
                                dim=-1,
                            )
                    else:
                        self.results_xdependence[key] = torch.cat(
                            [self.results_xdependence[key], results_xdependence_all[key]], dim=-1
                        )

            self.bath.clear_cache()

    def _eval_fixed_x(self, label, x):
        LOGGER.info("Evaluating at fixed x...")
        self.bath.fill_cache(x)

        self.results_fixed_x[label] = {}
        for ip, particle in enumerate(self.particles):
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

            self.results_fixed_x[label][ip] = {
                "z": z,
                "prob_learned": prob_learned,
                "prob_true": prob_true,
                "f_learned": f_learned,
                "f_true": f_true,
                "m_over_T": m_over_T,
            }
            for key in ["weights", "conc", "rate"]:
                self.results_fixed_x[label][ip][key] = (
                    particle.generator.cache["default"][key].squeeze().detach().cpu()
                )

            # fit preparations
            temperature = particle.temperature
            y = z.to(self.device) * temperature
            energy = particle.get_energy(y).squeeze()
            energy_rel = energy / temperature
            Phi_learned = torch.log((1 + particle.sign * f_learned) / f_learned)
            z = z.cpu()
            energy = energy.cpu()
            energy_rel = energy_rel.cpu()

            # fit
            w = f_learned * trapezoidal_weights(energy)
            slope, intercept, wrmse = least_squares_linear_fit(energy, Phi_learned, w)
            Phi_fit = slope * energy + intercept
            temperature_fit = 1 / slope
            chem_potential_fit = intercept * temperature
            LOGGER.info(
                f"Fit ({label}, particle {ip}): T={temperature_fit:.4e}, mu={chem_potential_fit:.4e}, wrmse={wrmse:.4e} (T0={temperature:.4e})"
            )
            self.results_fixed_x[label][ip]["fit"] = {
                "energy_rel": energy_rel,
                "Phi_fit": Phi_fit,
                "Phi_learned": Phi_learned,
                "temperature": temperature_fit,
                "chem_potential": chem_potential_fit,
                "wrmse": wrmse,
                "temperature0": temperature,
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
            "Delta": [],
            "Delta_abs": [],
            "std": [],
            "t_sq": [],
        }
        if self.cfg.training.nsamples_y1 > 1:
            metrics["n_y1sampling-wins_min"] = []
            metrics["n_y1sampling-wins_max"] = []
        return metrics
