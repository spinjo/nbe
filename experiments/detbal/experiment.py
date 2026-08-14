import json
import os

import torch

from beans.logger import LOGGER
from beans.pretrain import equilibrium_pretrain_closure, validation_grid
from experiments.base_experiment import BaseExperiment
from experiments.detbal.bath import SingleParticleBath
from experiments.detbal.plots import plotter


class DetailedBalanceExperiment(BaseExperiment):
    _plotter = staticmethod(plotter)

    def init_physics_post(self):
        self.bath = SingleParticleBath(particle=self.particles[0])
        # fixed one-point control rho0 (same network input each iteration)
        self.rho0 = torch.zeros(1, self.particles[0].num_rho, device=self.device)

        self.val_tracker = {}

    def make_closure(self):
        return equilibrium_pretrain_closure(self.particles, self.rho0, self.cfg.training.batchsize)

    def _collision_residual(self, nsamples):
        integrand = self.bath.get_collision_operator(nsamples=nsamples)
        # inner-MC mean Delta and its standard error
        N = integrand.shape[-1]
        Delta = integrand.mean(dim=-1, keepdim=True)
        var = integrand.var(dim=-1, keepdim=True, correction=1)
        tiny = torch.finfo(integrand.dtype).tiny ** 0.2
        eps = torch.finfo(integrand.dtype).eps
        std = (var.clamp(min=tiny) / N).sqrt().clamp(min=eps)
        return Delta.squeeze(0).cpu().mean().item(), std.squeeze(0).cpu().mean().item()

    @torch.no_grad()
    def validate(self, step):
        self.particles.eval()
        rho_cp = self.rho0

        residuals = []
        for p in self.particles:
            p.prepare(rho_cp)
            y = validation_grid().to(self.device) * p.temperature  # (G,)
            # g_measure units (g_weight == y^2 at p=1) to match p.equilibrium_g under eta/energy.
            pred = p.g_weight(y) * p.get_f(y.unsqueeze(0)).squeeze(0)
            residuals.append(pred - p.equilibrium_g(y))

        val_loss = self._record_validation(step, *self._residual_metrics(*residuals))

        particle = self.particles[0]
        particle.prepare(rho_cp)

        for name in ["eta", "energy", "pressure", "number"]:
            learned = getattr(particle, f"get_{name}_density")()
            partner = getattr(particle.equilibrium_partner, f"get_{name}_density")()
            self.val_metrics[f"absdev_{name}_density"].append(
                ((learned - partner) / partner).abs().mean().cpu().item()
            )
            self.val_metrics[f"{name}_density"].append(learned.mean().cpu().item())

        # forked RNG so the diagnostic's sampling never perturbs the optimization trajectory
        fork_devices = [self.device] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=fork_devices):
            dev, std = self._collision_residual(self.cfg.training.nsamples)
        self.val_metrics["collision_dev"].append(dev)
        self.val_metrics["collision_std"].append(std)

        if self.cfg.evaluation.track_prob:
            z = validation_grid()
            y = z.to(self.device) * particle.temperature  # flat (G,)
            prob_learned = particle.get_log_prob(y.unsqueeze(0)).exp().squeeze(0)
            f_learned = particle.get_f(y.unsqueeze(0)).squeeze(0)
            prob_true = particle.equilibrium_density(y, exact_eta=True)
            f_true = particle._equilibrium_f(y)

            self.val_tracker[step] = {
                "z": z.detach().cpu(),
                "prob_learned": prob_learned.detach().cpu(),
                "prob_true": prob_true.detach().cpu(),
                "f_learned": f_learned.detach().cpu(),
                "f_true": f_true.detach().cpu(),
                "y2f_learned": (y**2 * f_learned).detach().cpu(),  # the fitted quantity
                "y2f_true": (y**2 * f_true).detach().cpu(),
            }
            gen = particle.generator.generator
            log_weights, conc, rate = gen._unpack_params(particle._state.gen_params)
            self.val_tracker[step]["weights"] = log_weights.exp().squeeze().detach().cpu()
            self.val_tracker[step]["conc"] = conc.squeeze().detach().cpu()
            self.val_tracker[step]["rate"] = rate.squeeze().detach().cpu()

        return val_loss

    def train(self):
        super().train()
        # the closing checkpoint belongs to training (it records the restored best state), and taking
        # it here rather than in evaluate() puts it in the tracker before plot_training() renders
        if self.is_master:
            self.validate(step="final")

    @torch.no_grad()
    def evaluate(self):
        rho = self.rho0
        self.bath.prepare(rho)

        dev, std = self._collision_residual(self.cfg.evaluation.nsamples)
        LOGGER.info(f"Collision integral = {dev:.2e} +/- {std:.2e}")

        if not self.particles[0].is_boson:
            LOGGER.info(f"Fermion acceptance rate: {self.particles[0].norm.mean().item():.4f}")

        if self.cfg.save and self.is_master:
            cache_path = os.path.join(self.cfg.run_dir, "states", "cache.json")
            with open(cache_path, "w") as f:
                json.dump(self.particles[0].export_state(), f, indent=2)

    def _plot_dict(self):
        plot_dict = dict()
        if self.cfg.train:
            plot_dict["train_loss"] = self.train_loss
            plot_dict["val_loss"] = self.val_loss
            plot_dict["train_lr"] = self.train_lr
            # grad_norm_train is empty for natgrad -> skip the plot
            plot_dict["grad_norm"] = (
                torch.stack(self.grad_norm_train).cpu() if self.grad_norm_train else None
            )
            plot_dict["val_tracker"] = self.val_tracker
            plot_dict["train_metrics"] = self.train_metrics
            plot_dict["val_metrics"] = self.val_metrics
        return plot_dict

    def plot_training(self):
        # everything detbal draws comes from the validation tracker, so this one render covers the
        # whole run; it happens BEFORE evaluate(), whose 1e5-sample collision draw can OOM. plot()
        # would then only redo every PDF and every MP4 encode for one extra ("final") tracker entry.
        self._render_plots(self._plot_dict())

    def plot(self):
        pass  # plot_training covers it; every page detbal draws is gated on cfg.train anyway

    def _extra_metric_keys(self):
        return (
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
        )
