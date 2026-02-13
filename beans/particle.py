"""Parametrization of particle properties."""

import math

import torch
from torch import nn

from beans.generator import EquilibriumGammaMixture, GammaMixture


class Particle(nn.Module):
    def __init__(
        self,
        net,
        mass,
        is_boson,
        dofs=1,
        alpha_density_0=None,
        learn_alpha=True,
        alpha="phasespace",
        generator="gamma",
        fermion_factor=2,
        logx_transition=1,
        logx_scale=1,
        generator_kwargs={},
        **kwargs,
    ):
        super().__init__()
        self.mass = mass
        self.is_boson = is_boson
        self.dofs = dofs

        assert alpha == "phasespace", f"alpha={alpha} not implemented yet"
        self.learn_alpha = learn_alpha
        if alpha_density_0 is None:
            # use equilibrium solution
            assert alpha == "phasespace"
            self.alpha_density_0 = 1 / 24 if self.is_boson else 1 / 48
        else:
            self.alpha_density_0 = alpha_density_0
        self.alpha = alpha
        self.logx_transition = logx_transition
        self.logx_scale = logx_scale
        self.fermion_factor = fermion_factor

        generator_kwargs["is_boson"] = self.is_boson
        if generator == "gamma":
            self.generator = GammaMixture(**generator_kwargs)
        elif generator == "gamma_equilibrium":
            self.generator = EquilibriumGammaMixture(**generator_kwargs)
        else:
            raise ValueError(f"Unknown generator type {generator}")

        out_channels = 1 + self.generator.num_params
        self.net = net(out_channels=out_channels)

        self.cache = None

    def __repr__(self):
        stat = "Boson" if self.is_boson else "Fermion"
        return f"{stat}(m={self.mass},dofs={self.dofs})"

    def clear_cache(self):
        self.cache = None
        self.generator.clear_cache()

    def fill_cache(self, x, **kwargs):
        if self.cache is not None:
            return

        logx = x.log()
        mass = self.get_mass(x)
        inputs = torch.stack([logx, mass], dim=-1)
        params = self.net(inputs).squeeze(-1)

        alpha_correction = params[..., 0]
        generator_params = params[..., 1:]

        if self.learn_alpha:
            impact = (x.log() - self.logx_transition) / self.logx_scale
            correction = torch.nn.functional.softplus(impact) * alpha_correction
        else:
            correction = torch.zeros_like(alpha_correction)
        alpha_density = self.dofs * self.alpha_density_0 * (1 + correction).clamp(min=0)

        self.cache = {"x": x, "alpha_density": alpha_density}
        self.generator.fill_cache(generator_params)

        if not self.is_boson:

            def g_func(y):
                f = self._get_f_naive(y)
                return 1 / (1 + f)

            self.cache["norm"] = self.generator.general_moment(g_func)

    def get_mass(self, x):
        return x * self.mass

    def get_energy(self, x, y):
        mass = self.get_mass(x).unsqueeze(-1)
        energy = (y**2 + mass**2).sqrt()
        return energy

    def get_C_alpha(self, x, y):
        prefactor = 2 * math.pi**2 / self.dofs

        if self.alpha == "number_density":
            factor = 1 / y**2
        elif self.alpha == "energy_density":
            energy = self.get_energy(x, y)
            factor = 1 / y**2 / energy
        elif self.alpha == "phasespace":
            energy = self.get_energy(x, y)
            factor = 2 * energy / y**2

        return prefactor * factor

    def get_alpha_density(self, **kwargs):
        assert self.cache is not None
        return self.cache["alpha_density"]

    def get_energy_density(self, **kwargs):
        assert self.cache is not None
        if "energy_density" in self.cache:
            return self.cache["energy_density"]

        alpha_density = self.get_alpha_density(**kwargs)
        y2_moment = self.generator.power_moment(2)
        energy_density = 2 * alpha_density * (self.get_mass(self.cache["x"]) ** 2 + y2_moment)
        self.cache["energy_density"] = energy_density
        return energy_density

    def get_pressure_density(self, **kwargs):
        assert self.cache is not None
        if "pressure_density" in self.cache:
            return self.cache["pressure_density"]

        alpha_density = self.get_alpha_density(**kwargs)
        y2_moment = self.generator.power_moment(2)
        pressure_density = 2 / 3 * alpha_density * y2_moment
        self.cache["pressure_density"] = pressure_density
        return pressure_density

    def get_number_density(self, **kwargs):
        assert self.cache is not None
        if "number_density" in self.cache:
            return self.cache["number_density"]

        def g_func(y):
            return self.get_energy(self.cache["x"], y)

        alpha_density = self.get_alpha_density(**kwargs)
        energy_moment = self.generator.general_moment(g_func, **kwargs)
        number_density = 2 * alpha_density * energy_moment
        self.cache["number_density"] = number_density
        return number_density

    def sample_y(self, nsamples, **kwargs):
        assert self.cache is not None

        if self.is_boson:
            return self.generator.sample(nsamples=nsamples, **kwargs)
        else:
            batchsize = self.cache["x"].shape[0]
            buffer_samples = [[] for _ in range(batchsize)]
            while min([sum([x.shape[0] for x in xs]) for xs in buffer_samples]) < nsamples:
                samples_naive, _ = self.generator.sample(
                    nsamples=self.fermion_factor * nsamples, **kwargs
                )

                unweighting_factor = 1 / (1 + self._get_f_naive(samples_naive, **kwargs))
                assert torch.all(unweighting_factor <= 1)
                accept = unweighting_factor > torch.rand_like(unweighting_factor)

                for i in range(batchsize):
                    buffer_samples[i].append(samples_naive[i][accept[i]])

            samples = torch.stack([torch.cat(xs, dim=0)[:nsamples] for xs in buffer_samples], dim=0)
            log_probs = self.get_log_prob(samples)
            return samples, log_probs

    def get_log_prob(self, y, **kwargs):
        assert self.cache is not None
        log_prob = self.generator.log_prob(y, **kwargs)

        if self.is_boson:
            return log_prob
        else:
            f_naive = self._get_f_naive(y, **kwargs)
            log_prob_full = (
                log_prob - torch.log(1 + f_naive) - self.cache["norm"].log().unsqueeze(-1)
            )
            return log_prob_full

    def _get_f_naive(self, y, **kwargs):
        # use self.generator.log_prob for f
        # this only agrees with get_f for is_boson=True
        alpha_density = self.get_alpha_density(**kwargs).unsqueeze(-1)
        prob = self.generator.log_prob(y, **kwargs).exp()
        C_alpha = self.get_C_alpha(self.cache["x"], y)
        f_naive = alpha_density * prob * C_alpha
        return f_naive

    def get_f(self, y, **kwargs):
        alpha_density = self.get_alpha_density(**kwargs).unsqueeze(-1)
        prob = self.get_log_prob(y, **kwargs).exp()
        C_alpha = self.get_C_alpha(self.cache["x"], y)
        f = alpha_density * prob * C_alpha
        if not self.is_boson:
            f *= self.cache["norm"].unsqueeze(-1)
        return f
