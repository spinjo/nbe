"""Parametrization of particle properties."""

import math

import torch
from scipy.special import zeta
from torch import nn

from beans.generator import EquilibriumGammaMixture, GammaMixture


class Particle(nn.Module):
    def __init__(
        self,
        net,
        mass,
        is_boson,
        dofs=1,
        temperature=1,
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

        # equilibrium values for moments (use mass_comoving=0)
        self.alpha_helper = 1 / 24 if self.is_boson else 1 / (4 * math.pi**2)
        self.number_helper = zeta(3) / (2 * math.pi**2) if self.is_boson else 1 / math.pi**2
        self.alpha_density_equi = 1 / 24 if self.is_boson else 1 / 48
        self.alpha_density_equi *= self.dofs * temperature**2
        self.energy_density_equi = (
            math.pi**2 / 60 if self.is_boson else 7 * math.pi**2 / 480
        )  # assume mass=0
        self.energy_density_equi *= self.dofs * temperature**4
        self.pressure_density_equi = self.energy_density_equi / 3
        self.number_density_equi = (
            zeta(3) / (2 * math.pi**2) if self.is_boson else 3 * zeta(3) / (8 * math.pi**2)
        )
        self.number_density_equi *= self.dofs * temperature**3

        # enforce fixed pressure density
        self.equi_weight = 2 * self.alpha_helper / self.number_helper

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

    def fill_cache(self, u, **kwargs):
        if self.cache is not None:
            return

        mass = self.get_mass(u)
        inputs = torch.stack([u, mass], dim=-1)
        params = self.net(inputs).squeeze(-1)

        alpha_correction = params[..., 0]
        generator_params = params[..., 1:]

        if self.learn_alpha:
            impact = (get_x(u).log() - self.logx_transition) / self.logx_scale
            correction = torch.nn.functional.softplus(impact) * alpha_correction
        else:
            correction = torch.zeros_like(alpha_correction)
        alpha_density = self.alpha_density_equi * (1 + correction).clamp(min=0)

        self.cache = {"u": u, "alpha_density": alpha_density}
        self.generator.fill_cache(generator_params, equi_weight=self.equi_weight)

        if not self.is_boson:

            def g_func(y):
                f = self._get_f_naive(y)
                return 1 / (1 + f)

            self.cache["norm"] = self.generator.general_moment(g_func)

    def get_cache(self):
        cache = {}

        for i_u, u in enumerate(self.cache["u"].tolist()):
            cache_u = {}
            cache_u["alpha_density"] = self.cache["alpha_density"][i_u].cpu().item()

            mixture_list = []
            _, idx = torch.sort(-self.generator.cache["weights"][i_u])
            for i_ev in range(len(self.generator.cache["weights"][i_u])):
                mixture_list.append(
                    {
                        k: self.generator.cache[k][i_u][idx][i_ev].cpu().item()
                        for k in ["weights", "rate", "concentration"]
                    }
                )
            cache_u["mixture"] = mixture_list
            cache[f"u={u}"] = cache_u

        return cache

    def get_mass(self, u):
        x = get_x(u)
        return x * self.mass

    def get_energy(self, u, y):
        mass = self.get_mass(u).unsqueeze(-1)
        energy = (y**2 + mass**2).sqrt()
        return energy

    def get_C_alpha(self, u, y):
        prefactor = 2 * math.pi**2 / self.dofs

        if self.alpha == "number_density":
            factor = 1 / y**2
        elif self.alpha == "energy_density":
            energy = self.get_energy(u, y)
            factor = 1 / y**2 / energy
        elif self.alpha == "phasespace":
            energy = self.get_energy(u, y)
            factor = 2 * energy / y**2

        return prefactor * factor

    def get_alpha_density(self, **kwargs):
        assert self.cache is not None
        if self.is_boson:
            return self.cache["alpha_density"]
        else:
            return self.cache["alpha_density"] * self.cache["norm"]

    def get_energy_density(self, **kwargs):
        assert self.cache is not None
        if "energy_density" in self.cache:
            return self.cache["energy_density"]

        alpha_density = self.get_alpha_density(**kwargs)
        if self.is_boson:
            y2_moment = self.generator.power_moment(2)
        else:

            def g_func(y):
                f_naive = self._get_f_naive(y, **kwargs)
                moment = y**2 / (1 + f_naive)
                return moment

            y2_moment = self.generator.general_moment(g_func)
        energy_density = 2 * alpha_density * (self.get_mass(self.cache["u"]) ** 2 + y2_moment)
        self.cache["energy_density"] = energy_density
        return energy_density

    def get_pressure_density(self, **kwargs):
        assert self.cache is not None
        if "pressure_density" in self.cache:
            return self.cache["pressure_density"]

        alpha_density = self.get_alpha_density(**kwargs)
        if self.is_boson:
            y2_moment = self.generator.power_moment(2)
        else:

            def g_func(y):
                f_naive = self._get_f_naive(y, **kwargs)
                moment = y**2 / (1 + f_naive)
                return moment

            y2_moment = self.generator.general_moment(g_func)
        pressure_density = 2 / 3 * alpha_density * y2_moment
        self.cache["pressure_density"] = pressure_density
        return pressure_density

    def get_number_density(self, **kwargs):
        assert self.cache is not None
        if "number_density" in self.cache:
            return self.cache["number_density"]

        def g_func(y):
            moment = 2 * self.get_energy(self.cache["u"], y)
            if not self.is_boson:
                f_naive = self._get_f_naive(y, **kwargs)
                moment *= 1 / (1 + f_naive)
            return moment

        energy_moment = self.generator.general_moment(g_func, **kwargs)
        alpha_density = self.get_alpha_density(**kwargs)
        number_density = alpha_density * energy_moment
        self.cache["number_density"] = number_density
        return number_density

    def sample_y(self, nsamples, **kwargs):
        assert self.cache is not None

        if self.is_boson:
            return self.generator.sample(nsamples=nsamples, **kwargs)
        else:
            batchsize = self.cache["u"].shape[0]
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

    def _get_alpha_density_naive(self, **kwargs):
        assert self.cache is not None
        return self.cache["alpha_density"]

    def _get_f_naive(self, y, **kwargs):
        # use self.generator.log_prob for f
        # this only agrees with get_f for is_boson=True
        alpha_density = self._get_alpha_density_naive(**kwargs).unsqueeze(-1)
        prob = self.generator.log_prob(y, **kwargs).exp()
        C_alpha = self.get_C_alpha(self.cache["u"], y)
        f_naive = alpha_density * prob * C_alpha
        return f_naive

    def get_f(self, y, **kwargs):
        alpha_density = self.get_alpha_density(**kwargs).unsqueeze(-1)
        prob = self.get_log_prob(y, **kwargs).exp()
        C_alpha = self.get_C_alpha(self.cache["u"], y)
        f = alpha_density * prob * C_alpha
        if not self.is_boson:
            f *= self.cache["norm"].unsqueeze(-1)
        return f


def get_x(u):
    logx = torch.logit(u)
    return logx.exp()
