"""Parametrization of particle properties."""

import math

import mpmath as mp
import torch
from torch.nn import Module

from beans.generator import EquilibriumGammaMixture, GammaMixture, GeneratorTemperatureScaled

mp.mp.dps = 40


class Particle(Module):
    def __init__(
        self,
        net: Module,
        mass: float,
        is_boson: bool,
        temperature: float,
        dofs: int = 1,
        mass0: float = 1,
        chem_pot: float = 0,
        learn_eta: bool = True,
        generator: str = "gamma",
        fermion_sampling_factor: float = 2,
        scale_embed: float = 1,
        conc_offset: bool = False,
        two_networks: bool = False,
        generator_kwargs={},
    ):
        super().__init__()
        self.eps = torch.finfo(torch.get_default_dtype()).eps
        self.tiny = torch.finfo(torch.get_default_dtype()).tiny
        self.y_min = self.eps

        self._mass = mass
        self.mass0 = mass0
        self._temperature = temperature
        self.chem_pot = chem_pot
        self._is_boson = is_boson
        self.sign = 1 if is_boson else -1
        self._dofs = dofs
        self.learn_eta = learn_eta
        self.fermion_sampling_factor = fermion_sampling_factor
        self.conc_offset = conc_offset
        self.two_networks = two_networks

        def no_thermal_mass(cache):
            return 0.0

        self._thermal_mass_func = no_thermal_mass

        self.use_scale_embed = scale_embed is not None
        if scale_embed is not None:
            self.register_parameter(
                "log_scale", torch.nn.Parameter(torch.tensor(math.log(scale_embed)))
            )

        def _polylog(order):
            arg = math.exp(chem_pot / temperature)
            return polylog(order, arg) if is_boson else -polylog(order, -arg)

        # equilibrium moments at x=0, using mass=0
        self._number_density_equi = 1 / math.pi**2 * dofs * temperature**3 * _polylog(3)
        self._eta_density_equi = 1 / (4 * math.pi**2) * dofs * temperature**2 * _polylog(2)
        self._energy_density_equi = 3 / math.pi**2 * dofs * temperature**4 * _polylog(4)
        self._pressure_density_equi = self._energy_density_equi / 3

        if generator == "gamma":
            generator = GammaMixture(**generator_kwargs)
        elif generator == "gamma_equilibrium":
            assert is_boson, "Gamma mixture series representation only exists for bosons"
            generator = EquilibriumGammaMixture(**generator_kwargs)
        else:
            raise ValueError(f"Unknown generator type {generator}")
        self.generator = GeneratorTemperatureScaled(generator, temperature)

        num_params = 1 + generator.num_params
        out_channels = (2 if two_networks else 1) * num_params
        self.net = net(out_channels=out_channels)
        self.cache = {}

    @property
    def is_boson(self):
        return self._is_boson

    @property
    def dofs(self):
        return self._dofs

    @property
    def temperature(self):
        return self._temperature

    def set_thermal_mass_func(self, func):
        self._thermal_mass_func = func

    def number_density_equi(self, cache: str = "default"):
        return self._number_density_equi

    def eta_density_equi(self, cache: str = "default"):
        y_over_E = self.cache[cache]["y_over_E"]
        return self._eta_density_equi * y_over_E

    def energy_density_equi(self, cache: str = "default"):
        y_over_E = self.cache[cache]["y_over_E"]
        return self._energy_density_equi / y_over_E

    def pressure_density_equi(self, cache: str = "default"):
        y_over_E = self.cache[cache]["y_over_E"]
        return self._pressure_density_equi * y_over_E

    def __repr__(self):
        stat = "Boson" if self.is_boson else "Fermion"
        return f"{stat}(mphys={self._mass},dofs={self.dofs},T0={self.temperature:.2e})"

    def embed_x(self, x, max=20):
        logx = x.clamp(min=math.exp(-max), max=math.exp(max)).log()
        if not self.use_scale_embed:
            u = logx
        else:
            # log-tanh compactification h(x) with dh(x)=0 at x=0/x=infty
            scale = self.log_scale.clamp(min=-max, max=max).exp()
            u = torch.tanh(logx / scale)
        return u.unsqueeze(-1)

    def get_params(self, inputs, cache: str = "default"):
        all_params = self.net(inputs).squeeze(-1)
        assert torch.isfinite(all_params).all()

        if self.two_networks:
            params_rel = all_params[..., : all_params.shape[-1] // 2]
            params_NR = all_params[..., all_params.shape[-1] // 2 :]
            mass = self.get_mass(cache=cache, neglect_thermal=True).unsqueeze(-1)
            w = mass / (mass + self.temperature)
            params = (1 - w) * params_rel + w * params_NR
        else:
            params = all_params
        return params

    def clear_cache(self, cache=None):
        if cache is None:
            self.cache = {}
        else:
            del self.cache[cache]

        self.generator.clear_cache(cache=cache)

    def fill_cache(self, x: torch.Tensor, cache: str = "default", max=10):
        self.cache[cache] = {"x": x}

        inputs = self.embed_x(x)
        params = self.get_params(inputs, cache=cache)
        eta_params = params[..., :1]
        generator_params = params[..., 1:]

        if self.conc_offset:
            mass = self.get_mass(cache=cache, neglect_thermal=True).unsqueeze(-1)
            conc_lin_offset = 2 * mass / (mass + self.temperature)
        else:
            conc_lin_offset = None
        self.generator.fill_cache(generator_params, conc_lin_offset=conc_lin_offset, cache=cache)

        def g_func(y):
            energy = self.get_energy(y, cache=cache, neglect_thermal=True)
            return energy

        # for fermions, y_over_E is determined based on the bare probability density
        y_over_E_moment = self.generator.power_moment(1, cache=cache)
        f_moment = self.generator.general_moment(g_func, cache=cache)
        y_over_E = y_over_E_moment / f_moment
        self.cache[cache]["y_over_E"] = y_over_E

        if self.learn_eta:
            alpha = eta_params[..., 0].clamp(min=-max, max=max)
            eta_correction = torch.exp(alpha)
        else:
            eta_correction = torch.ones_like(eta_params[..., 0])
        eta_density = self.eta_density_equi(cache) * eta_correction

        self.cache[cache]["eta_density"] = eta_density

        if not self.is_boson:

            def g_func(y):
                f = self._get_f_bare(y, cache=cache)
                return 1 / (1 + f)

            self.cache[cache]["norm"] = self.generator.general_moment(g_func, cache=cache)

    def export_cache(self, cache: str = "default"):
        cache_export = {}

        for i_x, x in enumerate(self.cache[cache]["x"].tolist()):
            cache_export_x = {}
            cache_export_x["eta_density"] = self.cache[cache]["eta_density"][i_x].cpu().item()

            mixture_list = []
            _, idx_lin = torch.sort(-self.generator.cache[cache]["weights_lin"][i_x])
            for i_ev in range(len(self.generator.cache[cache]["weights_lin"][i_x])):
                mixture_list.append(
                    {
                        k: self.generator.cache[cache][k][i_x][idx_lin[i_ev]].cpu().item()
                        for k in ["weights_lin", "rate_lin", "conc_lin"]
                    }
                )
            _, idx_sq = torch.sort(-self.generator.cache[cache]["weights_sq"][i_x])
            for i_ev in range(len(self.generator.cache[cache]["weights_sq"][i_x])):
                mixture_list.append(
                    {
                        k: self.generator.cache[cache][k][i_x][idx_sq[i_ev]].cpu().item()
                        for k in ["weights_sq", "rate_sq", "conc_sq"]
                    }
                )
            cache_export_x["mixture"] = mixture_list
            cache_export[f"x={x}"] = cache_export_x

        return cache_export

    def get_mass(self, cache: str = "default", neglect_thermal=False):
        assert self._thermal_mass_func is not None, "Thermal mass function not set"
        x = self.cache[cache]["x"]
        vacuum_mass = x * self._mass / self.mass0
        thermal_mass = 0.0 if neglect_thermal else self._thermal_mass_func(cache=cache)
        effective_mass = (vacuum_mass**2 + thermal_mass**2).clamp(min=self.tiny).sqrt()
        return effective_mass

    def get_energy(self, y: torch.Tensor, cache: str = "default", neglect_thermal=False):
        mass = self.get_mass(cache=cache, neglect_thermal=neglect_thermal).unsqueeze(-1)
        energy = (y**2 + mass**2).clamp(min=self.tiny).sqrt()
        return energy

    def get_log_C_eta(self, y: torch.Tensor, cache: str = "default"):
        y = y.clamp(min=self.y_min)
        energy = self.get_energy(y, cache=cache)
        prefactor = math.log(4 * math.pi**2 / self.dofs)
        log_C_eta = prefactor + energy.log() - 2 * y.log()
        return log_C_eta

    def get_eta_density(self, cache: str = "default"):
        eta_density_bare = self._get_eta_density_bare(cache=cache)
        if self.is_boson:
            return eta_density_bare
        else:
            return eta_density_bare * self.cache[cache]["norm"]

    def get_energy_density(self, cache: str = "default"):
        if "energy_density" in self.cache[cache]:
            return self.cache[cache]["energy_density"]

        eta_density_bare = self._get_eta_density_bare(cache=cache)
        if self.is_boson:
            y2_moment = self.generator.power_moment(2, cache=cache)
            energy_moment = self.get_mass(cache=cache) ** 2 + y2_moment
        else:

            def g_func(y):
                f_bare = self._get_f_bare(y, cache=cache)
                moment = y**2 / (1 + f_bare)
                return moment

            y2_moment = self.generator.general_moment(g_func, cache=cache)
            energy_moment = self.cache[cache]["norm"] * self.get_mass(cache) ** 2 + y2_moment
        energy_density = 2 * eta_density_bare * energy_moment
        self.cache[cache]["energy_density"] = energy_density
        return energy_density

    def get_pressure_density(self, cache: str = "default"):
        if "pressure_density" in self.cache[cache]:
            return self.cache[cache]["pressure_density"]

        eta_density_bare = self._get_eta_density_bare(cache=cache)
        if self.is_boson:
            y2_moment = self.generator.power_moment(2, cache=cache)
        else:

            def g_func(y):
                f_bare = self._get_f_bare(y, cache=cache)
                moment = y**2 / (1 + f_bare)
                return moment

            y2_moment = self.generator.general_moment(g_func, cache=cache)
        pressure_density = 2 / 3 * eta_density_bare * y2_moment
        self.cache[cache]["pressure_density"] = pressure_density
        return pressure_density

    def get_number_density(self, cache: str = "default"):
        if "number_density" in self.cache[cache]:
            return self.cache[cache]["number_density"]

        def g_func(y):
            moment = 2 * self.get_energy(y, cache=cache)
            if not self.is_boson:
                f_bare = self._get_f_bare(y, cache=cache)
                moment *= 1 / (1 + f_bare)
            return moment

        energy_moment = self.generator.general_moment(g_func, cache=cache)
        eta_density_bare = self._get_eta_density_bare(cache=cache)
        number_density = eta_density_bare * energy_moment
        self.cache[cache]["number_density"] = number_density
        return number_density

    def get_entropy_density(self, cache: str = "default"):
        if "entropy_density" in self.cache[cache]:
            return self.cache[cache]["entropy_density"]

        def g_func(y):
            double_energy = 2 * self.get_energy(y, cache=cache)
            f = self.get_f(y, cache=cache).clamp(min=self.tiny)
            moment = -f.log() + self.sign * (1 + self.sign * f) / f * torch.log1p(self.sign * f)
            return moment * double_energy

        entropy_moment = self.generator.general_moment(g_func, cache=cache)
        eta_density = self.get_eta_density(cache=cache)
        entropy_density = eta_density * entropy_moment
        self.cache[cache]["entropy_density"] = entropy_density
        return entropy_density

    def sample(self, nsamples: int, cache: str = "default"):
        if self.is_boson:
            samples = self.generator.sample(nsamples=nsamples, cache=cache)
        else:
            batchsize = self.cache[cache]["x"].shape[0]
            buffer_samples = [[] for _ in range(batchsize)]
            while min([sum([x.shape[0] for x in xs]) for xs in buffer_samples]) < nsamples:
                samples_bare = self.generator.sample(
                    nsamples=self.fermion_sampling_factor * nsamples, cache=cache
                )

                unweighting_factor = 1 / (1 + self._get_f_bare(samples_bare, cache=cache))
                accept = unweighting_factor > torch.rand_like(unweighting_factor)

                for i in range(batchsize):
                    buffer_samples[i].append(samples_bare[i][accept[i]])

            samples = torch.stack([torch.cat(xs, dim=0)[:nsamples] for xs in buffer_samples], dim=0)

        log_probs = self.get_log_prob(samples, cache=cache)
        return samples, log_probs

    def get_log_prob(self, y: torch.Tensor, cache: str = "default"):
        y = y.clamp(min=self.y_min)
        log_prob = self._get_log_prob_bare(y, cache=cache)

        if self.is_boson:
            return log_prob
        else:
            f_bare = self._get_f_bare(y, cache=cache)
            norm = self.cache[cache]["norm"].clamp(min=self.tiny)
            log_prob_full = log_prob - torch.log(1 + f_bare) - norm.log().unsqueeze(-1)
            return log_prob_full

    def get_f(self, y: torch.Tensor, cache: str = "default", max=100):
        y = y.clamp(min=self.y_min)
        eta_density = self.get_eta_density(cache=cache).unsqueeze(-1)
        log_prob = self.get_log_prob(y, cache=cache)
        log_C_eta = self.get_log_C_eta(y, cache=cache)
        f = eta_density * (log_prob + log_C_eta).clamp(max=max).exp()
        return f

    def get_Phi(self, y: torch.Tensor, cache: str = "default"):
        f = self.get_f(y, cache=cache)
        return torch.log1p(self.sign * f) - torch.log(f)

    def _get_eta_density_bare(self, cache: str = "default"):
        # bare quantities directly correspond to mixture model properties
        # bare and 'full' quantities are equal for bosons, but not for fermions
        return self.cache[cache]["eta_density"]

    def _get_log_prob_bare(self, y: torch.Tensor, cache: str = "default"):
        y = y.clamp(min=self.y_min)
        return self.generator.log_prob(y, cache=cache)

    def _get_f_bare(self, y: torch.Tensor, cache: str = "default", max=100):
        # bare quantities directly correspond to mixture model properties
        # bare and 'full' quantities are equal for bosons, but not for fermions
        y = y.clamp(min=self.y_min)
        eta_density = self._get_eta_density_bare(cache=cache).unsqueeze(-1)
        log_prob = self._get_log_prob_bare(y, cache=cache)
        log_C_eta = self.get_log_C_eta(y, cache=cache)
        f_bare = eta_density * (log_prob + log_C_eta).clamp(max=max).exp()
        return f_bare


def polylog(order, z):
    z = mp.mpf(z)
    res = mp.polylog(order, z)
    return float(res)
