"""Fit one species to its equilibrium, then check detailed balance: its 2<->2 collision integral
over both incoming momenta vanishes."""

import math

import torch

from beans.bath import CollisionTerm, Reaction
from beans.kinematics import UNIFORM_ANGLE_DENSITY
from experiments.base_experiment import BaseExperiment
from experiments.eval_utils import setpoint_vals, validation_grid
from experiments.logger import LOGGER
from experiments.plots import F_LABELS, P_LABELS, plot_setpoints, plot_training_metric

# int_0^inf y f dy / T^2 of a massless species at mu = 0
LEG_WEIGHT = {"bose": math.pi**2 / 6, "fermi": math.pi**2 / 12, "boltzmann": 1.0}


class FlatSelfScattering(Reaction):
    """One species scattering off itself with a constant |M|^2."""

    def __init__(self, particle):
        super().__init__((0, 0), (0, 0), [particle])

    def get_amplitude(self, p):
        # normalised by the massless unblocked loss rate, so the integral reads as a relative rate:
        # (int d^3p f / ((2 pi)^3 2E))^2 / (8 pi) per unit |M|^2 of the view (count 2 x 1/(2! 2!))
        particle = self.particles[0]
        leg = LEG_WEIGHT[particle.statistics] * particle.temperature**2 / (4 * math.pi**2)
        return 4 * math.pi / leg**2


class DetailedBalanceExperiment(BaseExperiment):
    def init_physics_post(self):
        self.particle = self.particles[0]
        self.bath = CollisionTerm(FlatSelfScattering(self.particle), [self.particle])
        self.val_z = validation_grid().to(self.device)

    @torch.no_grad()
    def validate(self):
        self.particle.prepare(self.condition0)
        y = self.val_z * self.particle.temperature
        residual = self.particle.live_g(y) - self.particle.equilibrium_g(y)
        return self._record_validation(*self._residual_metrics(residual))

    @torch.no_grad()
    def evaluate(self):
        particle = self.particle
        particle.prepare(self.condition0)
        for name in ("number", "energy", "pressure"):
            learned = getattr(particle, f"get_{name}_density")()
            exact = getattr(particle.equilibrium_partner, f"get_{name}_density")()
            LOGGER.info(
                f"{name} density: learned/equilibrium - 1 = {(learned / exact - 1).item():.2e}"
            )

        # the bath integrates the second incoming leg; the first is sampled here
        nsamples = self.cfg.evaluation.nsamples
        y1, log_prob_y1 = particle.sample(nsamples)
        prob_y1 = log_prob_y1.exp() * UNIFORM_ANGLE_DENSITY
        y1_measure = y1**2 / ((2 * math.pi) ** 3 * 2 * particle.get_energy(y1)) / prob_y1
        net = self.bath.collision_contribution(nsamples, y1)["net"]
        integrand = (net * y1_measure).reshape(-1)
        stderr = (integrand.var() / integrand.numel()).sqrt()
        LOGGER.info(f"Collision integral = {integrand.mean().item():.2e} +/- {stderr.item():.2e}")

    def plot_training(self):
        self._render_plots(
            _plot_loss,
            {
                "train": self.train_loss,
                "val": self.val_loss,
                "val_step": self.val_metrics["step"],
                "lr": self.train_lr,
            },
        )

    @torch.no_grad()
    def plot(self):
        self.particle.prepare(self.condition0)
        final_fit = {len(self.train_loss): setpoint_vals(self.particle, self.val_z)}
        self._render_plots(_plot_fit, final_fit)


def _plot_loss(cfg, plot_path, curves):
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(f"{plot_path}/training.pdf") as file:
        plot_training_metric(
            file=file,
            metrics=[curves["train"], curves["val"]],
            metric_label="Loss",
            labels=["train", "val"],
            xs=[None, curves["val_step"]],
            lr=curves["lr"],
            logy=True,
        )


def _plot_fit(cfg, plot_path, setpoints):
    y2f_labels = (
        r"$y^2 f(y)$",
        r"$|(y^2 f)_\mathrm{NN} - (y^2 f)_\mathrm{equi}|$",
        r"$|(y^2 f)_\mathrm{NN}/(y^2 f)_\mathrm{equi}-1|$",
    )
    pages = [
        ("distribution", "f", F_LABELS, False),
        ("density", "prob", P_LABELS, True),
        ("y2f", "y2f", y2f_labels, True),
    ]
    plot_setpoints(plot_path, setpoints, pages, clock_name="iteration", phi_fit=True, mixture=True)
