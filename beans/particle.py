""""""

import math

import torch
from torch import nn

from beans.momentum import (
    BetaMixture,
    EquilibriumRejectionSampler,
    GammaMixture,
    MomentumIntegrator,
    MomentumParametrization,
    RejectionSampler,
)


class Particle(nn.Module):
    def __init__(
        self,
        net_alpha,
        net_momentum,
        data,
        *args,
        alpha_type="phasespace_factor",
        generator_type="gamma",
        integrator_kwargs={},
        parametrization_kwargs={},
        generator_kwargs={},
        **kwargs,
    ):
        super().__init__()
        self.data = data
        self.net_alpha = net_alpha

        self.alpha_type = alpha_type
        self.param = MomentumParametrization(**parametrization_kwargs)
        self.momentum_integrator = MomentumIntegrator(**integrator_kwargs)

        general_kwargs = dict(net=net_momentum, data=data)
        function_kwargs = dict(
            get_alpha=self.get_alpha,
            get_number_density=self.get_number_density,
            get_alpha_coefficient=self._get_alpha_coefficient,
            alpha_type=self.alpha_type,
        )
        if generator_type == "beta":
            self.momentum_generator = BetaMixture(
                **general_kwargs,
                **function_kwargs,
                **generator_kwargs,
                parametrization_kwargs=parametrization_kwargs,
            )
        elif generator_type == "gamma":
            self.momentum_generator = GammaMixture(
                **general_kwargs,
                **function_kwargs,
                **generator_kwargs,
            )
        elif generator_type == "rejection":
            self.momentum_generator = RejectionSampler(
                **general_kwargs,
                **function_kwargs,
                **generator_kwargs,
            )
        elif generator_type == "equilibrium_rejection":
            self.momentum_generator = EquilibriumRejectionSampler(
                **general_kwargs,
                **function_kwargs,
                **generator_kwargs,
            )
        else:
            raise ValueError(f"Unknown generator type {generator_type}")

    def reset_cache(self):
        self.momentum_generator.reset_cache()

    def get_mass(self, x):
        return x * self.data.mass

    def get_energy(self, x, y):
        mass = self.get_mass(x).unsqueeze(-1)
        energy = (y**2 + mass**2).sqrt()
        return energy

    def _get_alpha_coefficient(self, quantity, x, y, *args, **kwargs):
        prefactor = 2 * math.pi**2 / self.data.dofs

        if quantity == "number_density":
            factor = 1 / y**2
        elif quantity == "energy_density":
            energy = self.get_energy(x, y)
            factor = 1 / y**2 / energy
        elif quantity == "phasespace_factor":
            energy = self.get_energy(x, y)
            factor = energy / y**2

        return prefactor * factor

    def get_alpha(self, x, *args, **kwargs):
        inputs = x.log().unsqueeze(-1)
        logalpha = self.net_alpha(inputs).squeeze(-1)
        alpha = logalpha.exp()
        return alpha

    def _get_global_quantity(self, quantity, x, *args, **kwargs):
        alpha = self.get_alpha(x, *args, **kwargs)

        if quantity == self.alpha_type:
            # integrand is trivial because its just int dy p(x,y) = 1
            effective_coefficient = 1

        else:

            def func(u_local):
                y_local = self.param.u_to_y(u=u_local)
                jacobian = self.param.du_dy(y=y_local)

                y_local = y_local.repeat(x.shape[0], 1)
                alpha_coefficient = self._get_alpha_coefficient(
                    self.alpha_type, x, y_local, *args, **kwargs
                )
                quantity_coefficient = self._get_alpha_coefficient(
                    quantity, x, y_local, *args, **kwargs
                )
                coefficient = alpha_coefficient / quantity_coefficient
                prob = self.get_probability_density(x, y_local, *args, **kwargs)
                return jacobian * prob * coefficient

            effective_coefficient = self.momentum_integrator.integrate(func)

        return alpha * effective_coefficient

    def get_number_density(self, *args, **kwargs):
        return self._get_global_quantity("number_density", *args, **kwargs)

    def get_energy_density(self, *args, **kwargs):
        return self._get_global_quantity("energy_density", *args, **kwargs)

    def get_phasespace_factor(self, x, y, *args, **kwargs):
        if self.alpha_type == "phasespace_factor":
            return torch.ones_like(y)
        else:
            coefficient = self._get_alpha_coefficient(self.alpha_type, x, y, *args, **kwargs)
            energy = self.get_energy(x, y)
            return coefficient * y**2 / energy

    def sample_momentum(self, x, *args, nsamples=1, **kwargs):
        return self.momentum_generator.sample(x, *args, nsamples=nsamples, **kwargs)

    def get_log_prob(self, x, y, *args, **kwargs):
        return self.momentum_generator.log_prob(x, y, *args, **kwargs)

    def get_probability_density(self, x, y, *args, **kwargs):
        return self.get_log_prob(x, y, *args, **kwargs).exp()

    def get_distribution_function(self, x, y, *args, **kwargs):
        alpha = self.get_alpha(x, *args, **kwargs).unsqueeze(-1)
        prob = self.get_probability_density(x, y, *args, **kwargs)
        alpha_coefficient = self._get_alpha_coefficient(self.alpha_type, x, y, *args, **kwargs)
        f = alpha * prob * alpha_coefficient
        return f


class ParticleData:
    def __init__(self, is_boson, mass=0.0, dofs=1):
        self.is_boson = is_boson
        self.mass = mass
        self.dofs = dofs
