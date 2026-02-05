"""Parametrization of particle properties."""

import math

import torch
from torch import nn

from beans.momentum import EquilibriumGammaMixture, GammaMixture, Integrator


class Particle(nn.Module):
    def __init__(
        self,
        net,
        data,
        *args,
        alpha="phasespace",
        generator="gamma",
        integrator_kwargs={},
        generator_kwargs={},
        **kwargs,
    ):
        super().__init__()
        self.data = data

        assert alpha == "phasespace", f"alpha={alpha} not implemented yet"
        self.alpha = alpha
        self.integrator = Integrator(**integrator_kwargs)

        generator_kwargs["data"] = data
        if generator == "gamma":
            self.generator = GammaMixture(**generator_kwargs)
        elif generator == "gamma_equilibrium":
            self.generator = EquilibriumGammaMixture(**generator_kwargs)
        else:
            raise ValueError(f"Unknown generator type {generator}")

        out_channels = 1 + self.generator.num_params
        self.net = net(out_channels=out_channels)

        self.cache = None

    def clear_cache(self):
        self.cache = None
        self.generator.clear_cache()

    def fill_cache(self, x, *args, **kwargs):
        if self.cache is not None:
            return

        logx = x.log()
        mass = self.get_mass(x)
        inputs = torch.stack([logx, mass], dim=-1)
        params = self.net(inputs).squeeze(-1)

        alpha = params[..., 0].exp()
        generator_params = params[..., 1:]

        self.cache = {"x": x, "alpha": alpha}
        self.generator.fill_cache(generator_params)

    def get_mass(self, x):
        return x * self.data.mass

    def get_energy(self, x, y):
        mass = self.get_mass(x).unsqueeze(-1)
        energy = (y**2 + mass**2).sqrt()
        return energy

    def get_C_alpha(self, quantity, x, y, *args, **kwargs):
        prefactor = 2 * math.pi**2 / self.data.dofs

        if quantity == "number_density":
            factor = 1 / y**2
        elif quantity == "energy_density":
            energy = self.get_energy(x, y)
            factor = 1 / y**2 / energy
        elif quantity == "phasespace":
            energy = self.get_energy(x, y)
            factor = 2 * energy / y**2

        return prefactor * factor

    def get_alpha(self, x, *args, **kwargs):
        if self.cache is None:
            self.fill_cache(x)
        alpha = self.cache["alpha"]

        return 1 / 24 * torch.ones_like(alpha)  # equilibrium solution (for now)
        return alpha

    def sample_y(self, x, nsamples, *args, **kwargs):
        return self.generator.sample(x, *args, nsamples=nsamples, **kwargs)

    def get_log_prob(self, x, y, *args, **kwargs):
        return self.generator.log_prob(x, y, *args, **kwargs)

    def get_f(self, x, y, *args, **kwargs):
        alpha = self.get_alpha(x, *args, **kwargs).unsqueeze(-1)
        prob = self.get_log_prob(x, y, *args, **kwargs).exp()
        C_alpha = self.get_C_alpha(self.alpha, x, y, *args, **kwargs)
        f = alpha * prob * C_alpha
        return f


class ParticleData:
    def __init__(self, is_boson, mass=0.0, dofs=1):
        self.is_boson = is_boson
        self.mass = mass
        self.dofs = dofs
