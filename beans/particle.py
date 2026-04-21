"""Parametrization of particle properties."""

import math

import torch
import torch.distributions as D
import torch.nn.functional as F
from torch.nn import Module

from beans.bessel import bessel_z2k2, bessel_zk1
from beans.generator import GammaMixture, RelativeKineticEnergyGenerator
from beans.laggauss import get_nodes_weights


def _rejection_sample(nsamples, propose):
    """Collect `nsamples` accepts per row from repeated `propose() -> (samples, accept)` calls."""
    samples, accept = propose()
    batchsize = samples.shape[0]
    device, dtype = samples.device, samples.dtype
    result = torch.empty(batchsize, nsamples + 1, device=device, dtype=dtype)
    counts = torch.zeros(batchsize, dtype=torch.long, device=device)

    while True:
        cumcount = accept.long().cumsum(dim=-1) - 1
        abs_pos = counts.unsqueeze(-1) + cumcount
        valid = accept & (abs_pos < nsamples)
        idx = torch.where(valid, abs_pos, torch.full_like(abs_pos, nsamples))
        result.scatter_(-1, idx, samples)
        counts = counts + valid.sum(dim=-1)
        if counts.min().item() >= nsamples:
            break
        samples, accept = propose()

    return result[:, :nsamples]


class AbstractParticle(Module):
    def __init__(
        self,
        mass: float,
        is_boson: bool,
        temperature: float,
        dofs: int = 1,
        mass0: float = 1.0,
        chem_pot: float = 0.0,
        scale: float = 1,
    ):
        super().__init__()
        self._mass = mass
        self.mass0 = mass0
        self._temperature = temperature
        self.chem_pot = chem_pot
        self._is_boson = is_boson
        self.sign = 1 if is_boson else -1
        self._dofs = dofs

        assert scale >= 0
        self.scale = scale

        self.eps = torch.finfo(torch.get_default_dtype()).eps
        self.tiny = torch.finfo(torch.get_default_dtype()).tiny ** 0.2  # stay away from overflow
        self.y_min = self.eps

        def no_thermal_mass(cache: str = "default"):
            return 0.0

        self._thermal_mass_func = no_thermal_mass

    def __repr__(self):
        stat = "Boson" if self.is_boson else "Fermion"
        return f"{stat}(mphys={self._mass},dofs={self.dofs},T0={self.temperature:.2e})"

    @property
    def is_boson(self):
        return self._is_boson

    @property
    def dofs(self):
        return self._dofs

    @property
    def temperature(self):
        return self._temperature

    def get_temperature(self, cache: str = "default"):
        return self.temperature * torch.ones_like(self.cache[cache]["x"])

    def get_chemical_potential(self, cache: str = "default"):
        return self.chem_pot * torch.ones_like(self.cache[cache]["x"])

    def clear_cache(self, cache=None):
        if cache is None:
            self.cache = {}
        else:
            self.cache.pop(cache, None)

    def set_thermal_mass_func(self, func):
        self._thermal_mass_func = func

    def embed_x(self, x, max=20):
        log10x = x.clamp(min=math.exp(-max), max=math.exp(max)).log10()
        u = torch.erf(log10x / (2**0.5 * self.scale))
        return u.unsqueeze(-1)

    def get_mass(self, cache: str = "default", neglect_thermal=False):
        assert self._thermal_mass_func is not None, "Thermal mass function not set"
        x = self.cache[cache]["x"]
        vacuum_mass = x * self._mass / self.mass0
        thermal_mass = 0.0 if neglect_thermal else self._thermal_mass_func(cache=cache)
        effective_mass = (vacuum_mass**2 + thermal_mass**2).clamp(min=self.tiny).sqrt()
        return effective_mass

    def get_energy(self, y: torch.Tensor, cache: str = "default"):
        mass = self.get_mass(cache=cache)
        mass = mass.reshape(mass.shape[0], *([1] * (y.ndim - 1)))
        energy = (y**2 + mass**2).clamp(min=self.tiny).sqrt()
        return energy

    def get_log_C_eta(self, y: torch.Tensor, cache: str = "default"):
        y = y.clamp(min=self.y_min)
        energy = self.get_energy(y, cache=cache)
        prefactor = math.log(4 * math.pi**2 / self.dofs)
        log_C_eta = prefactor + energy.log() - 2 * y.log()
        return log_C_eta

    def get_Phi(self, y: torch.Tensor, cache: str = "default"):
        f = self.get_f(y, cache=cache)
        return torch.log1p(self.sign * f) - torch.log(f)


class LearnedParticle(AbstractParticle):
    def __init__(
        self,
        net: Module,
        *args,
        fermion_sampling_factor: float = 2,
        generator_kwargs={},
        const_shape: bool = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.equilibrium_partner = EquilibriumParticle(
            mass=self._mass,
            is_boson=self.is_boson,
            temperature=self.temperature,
            dofs=self.dofs,
            mass0=self.mass0,
            chem_pot=self.chem_pot,
            scale=self.scale,
        )
        if not self.is_boson:
            self.fermion_sampling_factor = fermion_sampling_factor

        inner_generator = GammaMixture(**generator_kwargs)
        self.generator = RelativeKineticEnergyGenerator(
            inner_generator, self.temperature, get_mass=self.get_mass
        )

        self.n_dist = inner_generator.n_dist
        self.const_shape = const_shape
        if const_shape:
            self.net = net(in_channels=1, out_channels=1 + self.n_dist)
            self.shape_net = net(in_channels=1, out_channels=2 * self.n_dist)
            self.register_buffer("_shape_dummy_input", torch.zeros(1, 1))
        else:
            self.net = net(in_channels=1, out_channels=1 + inner_generator.num_params)
            self.shape_net = None
        self.cache = {}

    def number_density_boundary(self, cache: str = "default"):
        return self.equilibrium_partner.number_density_boundary(cache=cache)

    def eta_density_boundary(self, cache: str = "default"):
        return self.equilibrium_partner.eta_density_boundary(cache=cache)

    def energy_density_boundary(self, cache: str = "default"):
        return self.equilibrium_partner.energy_density_boundary(cache=cache)

    def pressure_density_boundary(self, cache: str = "default"):
        return self.equilibrium_partner.pressure_density_boundary(cache=cache)

    def clear_cache(self, cache=None):
        super().clear_cache(cache=cache)
        self.equilibrium_partner.clear_cache(cache=cache)
        self.generator.clear_cache(cache=cache)

    def fill_cache(self, x: torch.Tensor, cache: str = "default", max=20):
        self.equilibrium_partner.fill_cache(x, cache=cache)
        self.cache[cache] = {"x": x}

        inputs = self.embed_x(x)
        params = self.net(inputs)
        # assert torch.isfinite(params).all()
        eta_params = params[..., :1]

        if self.shape_net is not None:
            weight_params = params[..., 1:]
            shape_params = self.shape_net(self._shape_dummy_input.to(inputs.dtype))
            shape_params = shape_params.view(1, self.n_dist, 2)
            rate_params = shape_params[..., 0].expand_as(weight_params)
            conc_params = shape_params[..., 1].expand_as(weight_params)
            generator_params = torch.stack(
                [weight_params, rate_params, conc_params], dim=-1
            ).flatten(start_dim=-2)
        else:
            generator_params = params[..., 1:]

        self.generator.fill_cache(generator_params, cache=cache)

        eta_correction = eta_params[..., 0].clamp(min=-max, max=max).exp()
        eta_equi = self.eta_density_boundary(cache=cache)
        eta_density = eta_equi * eta_correction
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
            _, idx = torch.sort(-self.generator.cache[cache]["weights"][i_x])
            for i_ev in range(len(self.generator.cache[cache]["weights"][i_x])):
                mixture_list.append(
                    {
                        k: self.generator.cache[cache][k][i_x][idx[i_ev]].cpu().item()
                        for k in ["weights", "rate", "conc"]
                    }
                )
            cache_export_x["mixture"] = mixture_list
            cache_export[f"x={x}"] = cache_export_x

        return cache_export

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
            y2_moment = self.generator.square_moment(cache=cache)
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
            y2_moment = self.generator.square_moment(cache=cache)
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

    def get_Fdeg(self, cache: str = "default"):
        if "Fdeg" in self.cache[cache]:
            return self.cache[cache]["Fdeg"]

        def g_func(y):
            moment = 2 * self.get_energy(y, cache=cache)
            stat_factor = 1 + self.sign * self.get_f(y, cache=cache)
            moment *= stat_factor
            if not self.is_boson:
                f_bare = self._get_f_bare(y, cache=cache)
                moment *= 1 / (1 + f_bare)
            return moment

        eta_density_bare = self._get_eta_density_bare(cache=cache)
        number_density = self.get_number_density(cache=cache)
        Fdeg_moment = self.generator.general_moment(g_func, cache=cache)
        Fdeg = Fdeg_moment * eta_density_bare / number_density.clamp(min=self.tiny)
        self.cache[cache]["Fdeg"] = Fdeg
        return Fdeg

    def get_entropy_density(self, cache: str = "default"):
        if "entropy_density" in self.cache[cache]:
            return self.cache[cache]["entropy_density"]

        eta_density_bare = self._get_eta_density_bare(cache=cache)

        def g_func(y):
            double_energy = 2 * self.get_energy(y, cache=cache)
            f = self.get_f(y, cache=cache).clamp(min=self.tiny)
            moment = -f.log() + self.sign * (1 + self.sign * f) / f * torch.log1p(self.sign * f)
            if not self.is_boson:
                f_bare = self._get_f_bare(y, cache=cache)
                moment *= 1 / (1 + f_bare)
            return moment * double_energy

        entropy_moment = self.generator.general_moment(g_func, cache=cache)
        entropy_density = eta_density_bare * entropy_moment
        self.cache[cache]["entropy_density"] = entropy_density
        return entropy_density

    def sample(self, nsamples: int, cache: str = "default"):
        if self.is_boson:
            samples = self.generator.sample(nsamples=nsamples, cache=cache)
        else:

            def propose():
                samples_bare = self.generator.sample(
                    nsamples=self.fermion_sampling_factor * nsamples, cache=cache
                )
                unweighting_factor = 1 / (1 + self._get_f_bare(samples_bare, cache=cache))
                accept = unweighting_factor > torch.rand_like(unweighting_factor)
                return samples_bare, accept

            samples = _rejection_sample(nsamples, propose)

        samples = samples.detach()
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
            norm = norm.reshape(norm.shape[0], *([1] * (y.ndim - 1)))
            log_prob_full = log_prob - torch.log(1 + f_bare) - norm.log()
            return log_prob_full

    def get_f(self, y: torch.Tensor, cache: str = "default", max=100):
        y = y.clamp(min=self.y_min)
        eta_density = self.get_eta_density(cache=cache)
        eta_density = eta_density.reshape(eta_density.shape[0], *([1] * (y.ndim - 1)))
        log_prob = self.get_log_prob(y, cache=cache)
        log_C_eta = self.get_log_C_eta(y, cache=cache)
        f = eta_density * (log_prob + log_C_eta).clamp(max=max).exp()
        return f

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
        eta_density = self._get_eta_density_bare(cache=cache)
        eta_density = eta_density.reshape(eta_density.shape[0], *([1] * (y.ndim - 1)))
        log_prob = self._get_log_prob_bare(y, cache=cache)
        log_C_eta = self.get_log_C_eta(y, cache=cache)
        f_bare = eta_density * (log_prob + log_C_eta).clamp(max=max).exp()
        return f_bare


class EquilibriumParticle(AbstractParticle):
    def __init__(
        self,
        *args,
        net: Module | None = None,
        learn_temperature: bool = False,
        learn_chemical_potential: bool = False,
        n_dist: int = 100,
        num_laggauss: int = 64,
        fermion_sampling_factor: float = 2,
        rejection_sampling_factor: float = 2,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if self.is_boson:
            assert self.chem_pot <= 0.0, "For chem_pot>=0 the moment series diverges"

        self.num_laggauss = num_laggauss
        self.rejection_sampling_factor = rejection_sampling_factor
        self.learn_temperature = True if learn_chemical_potential else learn_temperature
        self.learn_chemical_potential = learn_chemical_potential

        self.register_buffer("_gamma_2_conc", torch.tensor(2.0))
        self.register_buffer("_gamma_2_rate", torch.tensor(1.0))
        self.register_buffer("_gamma_32_conc", torch.tensor(1.5))
        self.register_buffer("_gamma_32_rate", torch.tensor(1.0))

        if self.is_boson:
            k = torch.arange(1, n_dist + 1).double().unsqueeze(0)
            self.register_buffer("k", k)
        else:
            self.fermion_sampling_factor = fermion_sampling_factor

        if learn_temperature or learn_chemical_potential:
            assert net is not None
            out_channels = 2 if learn_chemical_potential else 1
            self.net = net(in_channels=1, out_channels=out_channels)

        self.cache = {}

    def fill_cache(self, x: torch.Tensor, cache: str = "default", max=50):
        self.cache[cache] = {"x": x}
        mass = self.get_mass(cache=cache, neglect_thermal=True)

        if self.learn_temperature or self.learn_chemical_potential:
            inputs = self.embed_x(x)
            params = self.net(inputs)
            # assert torch.isfinite(params).all()
            temperature = self.temperature * params[..., 0].clamp(min=-max, max=max).exp()
            self.cache[cache]["temperature"] = temperature
            if self.learn_chemical_potential:
                chem_pot = self.temperature * params[..., 1]
                if self.is_boson:
                    # require mu<mass for bosons to avoid Bose-Einstein condensate
                    chem_pot = mass - F.softplus(mass - chem_pot)
                self.cache[cache]["chem_pot"] = chem_pot

        mass = mass.unsqueeze(-1)
        temperature = self.get_temperature(cache=cache).unsqueeze(-1)
        chem_pot = self.get_chemical_potential(cache=cache).unsqueeze(-1)

        eta_density, number_density, energy_density, pressure_density, f2_moment = (
            self._get_equi_moments(temperature=temperature, chemical_potential=chem_pot, mass=mass)
        )
        self.cache[cache]["eta_density"] = eta_density
        self.cache[cache]["number_density"] = number_density
        self.cache[cache]["energy_density"] = energy_density
        self.cache[cache]["pressure_density"] = pressure_density
        self.cache[cache]["Fdeg"] = 1 + self.sign * f2_moment / number_density.clamp(min=self.tiny)

        if self.is_boson:
            mass = self.get_mass(cache=cache).unsqueeze(-1)
            mu_T = chem_pot / temperature
            zk1 = bessel_zk1(self.k * mass / temperature)
            log_weights = self.k * mu_T + zk1.clamp(min=self.tiny).log() - 2 * self.k.log()
            mix = D.Categorical(logits=log_weights, validate_args=False)
            self.cache[cache]["mix"] = mix

        # quantities for boundary conditions
        temperature = self.temperature * torch.ones_like(self.cache[cache]["x"]).unsqueeze(-1)
        chem_pot = self.chem_pot * torch.ones_like(self.cache[cache]["x"]).unsqueeze(-1)
        mass = self.get_mass(cache=cache, neglect_thermal=True).unsqueeze(-1)

        eta_density, number_density, energy_density, pressure_density, _ = self._get_equi_moments(
            temperature=temperature, chemical_potential=chem_pot, mass=mass
        )
        self.cache[cache]["eta_density_boundary"] = eta_density
        self.cache[cache]["number_density_boundary"] = number_density
        self.cache[cache]["energy_density_boundary"] = energy_density
        self.cache[cache]["pressure_density_boundary"] = pressure_density

    def _get_equi_moments(self, temperature, chemical_potential, mass):
        mass_T = mass / temperature
        mu_T = chemical_potential / temperature

        if self.is_boson:
            arg = self.k * mass_T
            common = self.dofs * torch.exp(self.k * mu_T) / (2 * math.pi**2)

            zk1 = bessel_zk1(arg)
            z2k2 = bessel_z2k2(arg)

            eta_density = temperature**2 * common / (2 * self.k**2) * zk1
            number_density = temperature**3 * common / self.k**3 * z2k2
            pressure_density = temperature**4 * common / self.k**4 * z2k2
            eta_density = eta_density.sum(dim=-1, keepdim=True)
            f2_moment = (number_density * (self.k - 1)).sum(dim=-1, keepdim=True)
            number_density = number_density.sum(dim=-1, keepdim=True)
            pressure_density = pressure_density.sum(dim=-1, keepdim=True)
        else:
            lg_nodes, lg_weights = get_nodes_weights(
                self.num_laggauss, dtype=mass_T.dtype, device=mass_T.device
            )
            zeta = lg_nodes.unsqueeze(0)
            lg_weights = lg_weights.unsqueeze(0)

            sqrt = (zeta * (zeta + 2 * mass_T)).sqrt()
            pauli = torch.sigmoid(zeta + mass_T - mu_T)
            common = self.dofs / (2 * math.pi**2) * torch.exp(mu_T - mass_T)

            eta_density = (lg_weights * sqrt * pauli).sum(dim=-1, keepdim=True)
            eta_density *= common * temperature**2 / 2
            number_density = (lg_weights * (zeta + mass_T) * sqrt * pauli).sum(dim=-1, keepdim=True)
            number_density *= common * temperature**3
            pressure_density = (lg_weights * sqrt * zeta * (zeta + 2 * mass_T) * pauli).sum(
                dim=-1, keepdim=True
            )
            pressure_density *= common * temperature**4 / 3
            f2_moment = (lg_weights * (zeta + mass_T) * sqrt * pauli**2 * torch.exp(-zeta)).sum(
                dim=-1, keepdim=True
            )
            f2_moment *= common * torch.exp(mu_T - mass_T) * temperature**3
        energy_density = 3 * pressure_density + 2 * mass**2 * eta_density

        eta_density = eta_density.squeeze(-1)
        number_density = number_density.squeeze(-1)
        energy_density = energy_density.squeeze(-1)
        pressure_density = pressure_density.squeeze(-1)
        f2_moment = f2_moment.squeeze(-1)
        return eta_density, number_density, energy_density, pressure_density, f2_moment

    def get_temperature(self, cache: str = "default"):
        if self.learn_temperature:
            return self.cache[cache]["temperature"]
        else:
            return self.temperature * torch.ones_like(self.cache[cache]["x"])

    def get_chemical_potential(self, cache: str = "default"):
        if self.learn_chemical_potential:
            return self.cache[cache]["chem_pot"]
        else:
            return self.chem_pot * torch.ones_like(self.cache[cache]["x"])

    def get_eta_density(self, cache: str = "default"):
        return self.cache[cache]["eta_density"]

    def get_number_density(self, cache: str = "default"):
        return self.cache[cache]["number_density"]

    def get_energy_density(self, cache: str = "default"):
        return self.cache[cache]["energy_density"]

    def get_pressure_density(self, cache: str = "default"):
        return self.cache[cache]["pressure_density"]

    def get_Fdeg(self, cache: str = "default"):
        return self.cache[cache]["Fdeg"]

    def number_density_boundary(self, cache: str = "default"):
        return self.cache[cache]["number_density_boundary"]

    def eta_density_boundary(self, cache: str = "default"):
        return self.cache[cache]["eta_density_boundary"]

    def energy_density_boundary(self, cache: str = "default"):
        return self.cache[cache]["energy_density_boundary"]

    def pressure_density_boundary(self, cache: str = "default"):
        return self.cache[cache]["pressure_density_boundary"]

    def get_entropy_density(self, cache: str = "default"):
        rho = self.get_energy_density(cache=cache)
        P = self.get_pressure_density(cache=cache)
        mu = self.get_chemical_potential(cache=cache)
        n = self.get_number_density(cache=cache)
        T = self.get_temperature(cache=cache)

        # Euler relation s = (rho + P - mu*n) / T is exact in equilibrium
        entropy_density = (rho + P - mu * n) / T
        return entropy_density

    def sample(self, nsamples: int, cache: str = "default"):
        mass = self.get_mass(cache=cache).unsqueeze(-1)
        temperature = self.get_temperature(cache=cache).unsqueeze(-1)
        mass_T = mass / temperature
        mu_T = self.get_chemical_potential(cache=cache).unsqueeze(-1) / temperature

        batchsize = self.cache[cache]["x"].shape[0]
        device = self.cache[cache]["x"].device
        dtype = self.cache[cache]["x"].dtype

        gamma_2 = D.Gamma(self._gamma_2_conc, self._gamma_2_rate, validate_args=False)
        gamma_32 = D.Gamma(self._gamma_32_conc, self._gamma_32_rate, validate_args=False)

        def propose():
            n_try = self.rejection_sampling_factor * nsamples
            n_try = n_try * self.fermion_sampling_factor if not self.is_boson else n_try

            # choose series index k
            if self.is_boson:
                mix = self.cache[cache]["mix"]
                k_idx = mix.sample((n_try,)).transpose(0, 1)
                k_val = (k_idx + 1).to(dtype=dtype)
            else:
                k_val = torch.ones(batchsize, n_try, device=device, dtype=dtype)
            arg = k_val * mass_T

            # sample zeta from envelope
            sqrt_piarg2 = (math.pi * arg / 2).clamp(min=0).sqrt()
            sigma = sqrt_piarg2 / (1 + sqrt_piarg2)
            use_32 = torch.rand(batchsize, n_try, device=device) < sigma
            zeta = torch.where(
                use_32,
                gamma_32.sample((batchsize, n_try)),
                gamma_2.sample((batchsize, n_try)),
            )

            # rejection steps: envelope for both; extra pauli step for fermions
            zeta, arg = zeta.clamp(min=self.eps), arg.clamp(min=self.eps)
            A = (zeta + 2 * arg).sqrt() / (zeta.sqrt() + (2 * arg).sqrt())
            accept = torch.rand_like(A) < A
            if not self.is_boson:
                pauli = torch.sigmoid(zeta + mass_T - mu_T)
                accept = accept & (torch.rand_like(pauli) < pauli)

            # convert zeta to y
            kin_T = zeta / k_val
            y = temperature * (kin_T * (kin_T + 2 * mass_T)).sqrt()
            return y, accept

        samples = _rejection_sample(nsamples, propose)
        samples = samples.detach()
        log_probs = self.get_log_prob(samples, cache=cache)
        return samples, log_probs

    def get_log_prob(self, y: torch.Tensor, cache: str = "default"):
        y = y.clamp(min=self.y_min)
        f = self.get_f(y, cache=cache)
        eta_density = self.get_eta_density(cache=cache)
        eta_density = eta_density.reshape(eta_density.shape[0], *([1] * (y.ndim - 1)))
        log_C_eta = self.get_log_C_eta(y, cache=cache)
        log_prob = f.clamp(min=self.tiny).log() - log_C_eta - eta_density.clamp(min=self.tiny).log()
        return log_prob

    def get_f(self, y: torch.Tensor, cache: str = "default"):
        energy = self.get_energy(y, cache=cache)
        temperature = self.get_temperature(cache=cache)
        chem_pot = self.get_chemical_potential(cache=cache)
        temperature = temperature.reshape(temperature.shape[0], *([1] * (y.ndim - 1)))
        chem_pot = chem_pot.reshape(chem_pot.shape[0], *([1] * (y.ndim - 1)))
        arg = (energy - chem_pot) / temperature
        if self.is_boson:
            k = self.k.reshape(1, self.k.shape[-1], *([1] * (arg.ndim - 1)))
            terms = torch.exp(-k * arg.unsqueeze(1))
            f = terms.sum(dim=1)
        else:
            # use f_bare=exp(-arg) for fermions
            f = torch.sigmoid(-arg)
        return f
