import json
import os

import torch
from hydra.utils import instantiate

from experiments.base_experiment import BaseExperiment
from experiments.detbal.bath import SingleParticleBath
from experiments.detbal.plots import get_z_test, plotter
from experiments.logger import LOGGER


class DetailedBalanceExperiment(BaseExperiment):
    def init_physics_pre(self):
        pass

    def init_physics_post(self):
        self.bath = SingleParticleBath(particle=self.particles[0])
        # fake fixed rho0: one control point, same network input each iteration
        self.rho0 = torch.zeros(1, self.particles[0].num_rho, device=self.device)
        self.models = [p.net for p in self.particles]
        self.heads = [p.head for p in self.particles]

        # collision-residual diagnostic used only in evaluate()/validate()
        self.loss_fn = instantiate(self.cfg.loss)

        self.val_tracker = {}

    def refresh_cache(self):
        rho = self.rho0
        for p in self.particles:
            p.prepare(rho)
        return rho

    def make_closure(self):
        def closure():
            self.refresh_cache()
            batch = []
            for p in self.particles:
                y, _ = p.sample(self.cfg.training.batchsize)  # (1, Ns); drop log_probs
                y = y.squeeze(0).detach()  # flat (Ns,)
                rho = self.rho0.expand(y.shape[0], -1)
                batch.append((rho, y, p.equilibrium_density(y), None))
            return batch

        return closure

    def _collision_residual(self, nsamples):
        integrand, logprob = self.bath.get_collision_operator(nsamples=nsamples)
        _, diagnostics = self.loss_fn(integrand, logprob_inner=logprob)
        dev = diagnostics["Delta"].squeeze(0).cpu().mean().item()
        std = (
            diagnostics["std"].squeeze(0).cpu().mean().item()
            if diagnostics["std"] is not None
            else 0.0
        )
        return dev, std

    @torch.no_grad()
    def validate(self, step):
        self.particles.eval()
        rho_cp = self.rho0

        val_loss = 0.0
        for p, model, head in zip(self.particles, self.models, self.heads, strict=True):
            p.prepare(rho_cp)
            y = get_z_test().to(self.device) * p.temperature  # (G,)
            rho = self.rho0.expand(y.shape[0], -1)
            p_hat = head.prob(model(rho), y)
            val_loss += 0.5 * ((p_hat - p.equilibrium_density(y)) ** 2).sum().item()

        self.val_loss.append(val_loss)
        self.val_metrics["step"].append(step)

        particle = self.particles[0]
        particle.prepare(rho_cp)

        for name in ["eta", "energy", "pressure", "number"]:
            learned = getattr(particle, f"get_{name}_density")()
            # for fixed T/mu the partner's live density equals the old eta_density_boundary etc.
            partner = getattr(particle.equilibrium_partner, f"get_{name}_density")()
            self.val_metrics[f"absdev_{name}_density"].append(
                ((learned - partner) / partner).abs().mean().cpu().item()
            )
            self.val_metrics[f"{name}_density"].append(learned.mean().cpu().item())

        # physics residual tracked over training (evaluate() does the precise final). Forked RNG so the
        # diagnostic's sampling never perturbs the optimization trajectory.
        fork_devices = [self.device] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=fork_devices):
            dev, std = self._collision_residual(self.cfg.training.nsamples)
        self.val_metrics["collision_dev"].append(dev)
        self.val_metrics["collision_std"].append(std)

        if self.cfg.evaluation.track_prob:
            z = get_z_test()
            y = z.to(self.device) * particle.temperature  # flat (G,)
            prob_learned = particle.get_log_prob(y.unsqueeze(0)).exp().squeeze(0)
            f_learned = particle.get_f(y.unsqueeze(0)).squeeze(0)
            prob_true = particle.equilibrium_density(y)
            f_true = 1 / ((y / particle.temperature).exp() - particle.sign)

            self.val_tracker[step] = {
                "z": z.detach().cpu(),
                "prob_learned": prob_learned.detach().cpu(),
                "prob_true": prob_true.detach().cpu(),
                "f_learned": f_learned.detach().cpu(),
                "f_true": f_true.detach().cpu(),
            }
            gen = particle.generator.generator
            log_weights, conc, rate = gen._unpack_params(gen.params)
            self.val_tracker[step]["weights"] = log_weights.exp().squeeze().detach().cpu()
            self.val_tracker[step]["conc"] = conc.squeeze().detach().cpu()
            self.val_tracker[step]["rate"] = rate.squeeze().detach().cpu()

        return val_loss

    @torch.no_grad()
    def evaluate(self):
        self.validate(step="final")

        rho = self.rho0
        self.bath.prepare(rho)

        dev, std = self._collision_residual(self.cfg.evaluation.nsamples)
        LOGGER.info(f"Collision integral = {dev:.2e} +/- {std:.2e}")

        if not self.particles[0].is_boson:
            LOGGER.info(f"Fermion acceptance rate: {self.particles[0].norm.mean().item():.4f}")

        if self.cfg.save:
            cache_path = os.path.join(self.cfg.run_dir, "states", "cache.json")
            with open(cache_path, "w") as f:
                json.dump(self.particles[0].export_state(), f, indent=2)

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
            # grad_norm_train is empty for natgrad (no gradient clip step) -> skip the plot
            plot_dict["grad_norm"] = (
                torch.stack(self.grad_norm_train).cpu() if self.grad_norm_train else None
            )
            plot_dict["val_tracker"] = self.val_tracker
            plot_dict["train_metrics"] = self.train_metrics
            plot_dict["val_metrics"] = self.val_metrics
        plotter(self.cfg, plot_path, plot_dict)

    def _init_metrics(self):
        if self.cfg.training.mode == "natgrad":
            train_keys = [
                "step_scale",
                "sigma_min",
                "sigma_alpha_min",
                "rank",
                "n_truncated",
                "sigma_max",
                # step-control / momentum diagnostics; empty unless the feature is on
                "metric_norm_sq",
                "scale",
                "cap_active",
                "mu",
                "prime_alpha",
                "prime_rank",
                "prime_beta",
            ]
        else:
            train_keys = []
        val_keys = [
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
        ]
        return {k: [] for k in train_keys + val_keys}
