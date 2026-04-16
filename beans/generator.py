"""Tools for the momentum distribution."""

import math

import torch
import torch.distributions as D
import torch.nn.functional as F
from torch.nn import Module

from .laggauss import get_nodes_weights


class GammaMixture(Module):
    """Momentum generation with a mixture of Gamma distributions."""

    def __init__(
        self,
        n_dist: int = 50,
        conc_mean: float = 2,
        conc_std: float = 5,
        rate_mean: float = 1,
        rate_std: float = 1,
        num_laggauss: int = 64,
    ):
        super().__init__()
        self.eps = torch.finfo(torch.get_default_dtype()).eps
        self.tiny = torch.finfo(torch.get_default_dtype()).tiny ** 0.2  # stay away from overflow
        self.y_min = self.eps

        self.num_params = 3 * n_dist
        self.n_dist = n_dist

        assert conc_mean >= 1
        assert conc_std > 0
        assert rate_mean > 0
        assert rate_std > 0
        self.conc_mean = conc_mean
        self.conc_std = conc_std
        self.rate_mean = rate_mean
        self.rate_std = rate_std

        self.num_laggauss = num_laggauss

        self.cache = {}

    def clear_cache(self, cache: str | None = None):
        if cache is None:
            self.cache = {}
        else:
            self.cache.pop(cache, None)

    def fill_cache(
        self,
        params: torch.Tensor,
        cache: str = "default",
        max: float = 20,
    ):
        params = params.view(*params.shape[:-1], self.n_dist, 3)

        # initialize to Gamma(conc_mean+/-conc_std, rate_mean+/-rate_std)
        weights = F.softmax(params[..., 0].clamp(max=max), dim=-1)
        arg = F.softplus(self.conc_std * params[..., 2].clamp(max=max))
        concentration = 1 + arg * (self.conc_mean - 1) / math.log(2)
        rate = params[..., 1].mul(self.rate_std).clamp(max=max).exp() * self.rate_mean
        rate = rate.clamp(min=self.tiny)

        gamma = D.Gamma(concentration, rate, validate_args=False)
        mix = D.Categorical(probs=weights, validate_args=False)
        distribution = D.MixtureSameFamily(mix, gamma, validate_args=False)

        self.cache[cache] = {
            "device": params.device,
            "dtype": params.dtype,
            "weights": weights,
            "conc": concentration,
            "rate": rate,
            "distribution": distribution,
        }

    def log_prob(self, y: torch.Tensor, cache: str = "default"):
        distribution = self.cache[cache]["distribution"]

        y = y.movedim(0, -1).clamp(min=self.y_min)
        logprob = distribution.log_prob(y)
        logprob = logprob.to(dtype=y.dtype, device=y.device)
        logprob = logprob.movedim(-1, 0).clamp(min=math.log(self.tiny))
        return logprob

    def sample(self, nsamples: int, cache: str = "default"):
        distribution = self.cache[cache]["distribution"]
        device, dtype = self.cache[cache]["device"], self.cache[cache]["dtype"]

        y = distribution.sample((nsamples,)).clamp(min=self.y_min)
        y = y.movedim(-1, 0).to(dtype=dtype, device=device)
        return y

    def power_moment(self, power: float, cache: str = "default"):
        kwargs = [self.cache[cache][k] for k in ["weights", "conc", "rate"]]
        return self._power_moment(power, *kwargs)

    def _power_moment(
        self,
        power: float,
        weights: torch.Tensor,
        conc: torch.Tensor,
        rate: torch.Tensor,
    ):
        # Evaluate <y^r> with a positive real number r
        # See https://en.wikipedia.org/wiki/Gamma_distribution#Properties
        moment = weights * rate**-power * (torch.lgamma(conc + power) - torch.lgamma(conc)).exp()
        moment = moment.sum(dim=-1)
        return moment

    def general_moment(self, g_func: callable, cache="default", **kwargs):
        args = [self.cache[cache][k] for k in ["weights", "conc", "rate"]]
        return self._general_moment(g_func, *args, **kwargs)

    def _general_moment(
        self,
        g_func: callable,
        weights: torch.Tensor,
        conc: torch.Tensor,
        rate: torch.Tensor,
        arg_shape: torch.Size | None = None,
        num_laggauss: int | None = None,
    ):
        # Evaluate <g(y)> using Gauss-Laguerre quadrature
        num_laggauss = self.num_laggauss if num_laggauss is None else num_laggauss
        lg_nodes, lg_weights = get_nodes_weights(num_laggauss, dtype=rate.dtype, device=rate.device)

        arg_shape = () if arg_shape is None else arg_shape
        weights = weights.reshape(weights.shape[0], *[1] * len(arg_shape), weights.shape[-1], 1)
        conc = conc.reshape(conc.shape[0], *[1] * len(arg_shape), conc.shape[-1], 1)
        rate = rate.reshape(rate.shape[0], *[1] * len(arg_shape), rate.shape[-1], 1)
        lg_nodes = lg_nodes.reshape(1, *[1] * len(arg_shape), 1, lg_nodes.shape[-1])
        lg_weights = lg_weights.reshape(1, *[1] * len(arg_shape), 1, lg_weights.shape[-1])
        arg = lg_nodes / rate

        g_val = g_func(arg.flatten(start_dim=-2))
        g_val = g_val.reshape(*g_val.shape[:-1], *arg.shape[-2:])

        log_kernel = (conc - 1) * lg_nodes.clamp(min=self.tiny).log() - torch.lgamma(
            conc.clamp(min=self.tiny)
        )
        term = weights * log_kernel.clamp(max=-math.log(self.tiny)).exp() * g_val
        moment = (lg_weights * term).sum([-1, -2])
        return moment


class RelativeKineticEnergyGenerator(Module):
    """Wrapper around any generator class that transforms comoving momentum to relative kinetic energy.
    Concretely, perform variable transformation from y to kin_T = (y_T**2 + mass_T**2)**0.5 - mass_T, mass_T=m/T, y_T=y/T.
    Note: Could handle this with D.TransformedDistribution, but then the moments would not work."""

    def __init__(self, generator, temperature, get_mass):
        super().__init__()
        self.generator = generator
        self.temperature = temperature
        self.get_mass = get_mass

        self.local_cache = {}

    @property
    def cache(self):
        return self.generator.cache

    def fill_cache(self, *args, cache: str = "default", **kwargs):
        self.generator.fill_cache(*args, cache=cache, **kwargs)

    def get_mass_T(self, cache: str = "default", neglect_thermal: bool = False):
        if not self.local_cache.get(cache):
            mass = self.get_mass(cache=cache, neglect_thermal=neglect_thermal)
            mass_T = mass.unsqueeze(-1) / self.temperature
            if not neglect_thermal:
                self.local_cache[cache] = {"mass_T": mass_T}
        else:
            mass_T = self.local_cache[cache]["mass_T"]
        return mass_T

    def clear_cache(self, cache: str | None = None):
        if cache is None:
            self.local_cache = {}
        else:
            self.local_cache.pop(cache, None)

        self.generator.clear_cache(cache=cache)

    def log_prob(
        self, y: torch.Tensor, cache: str = "default", neglect_thermal: bool = False, **kwargs
    ):
        mass_T = self.get_mass_T(cache=cache, neglect_thermal=neglect_thermal)
        mass_T = mass_T.reshape(mass_T.shape[0], *([1] * (y.ndim - 1)))

        y = y.clamp(min=self.generator.y_min)
        y_T = y / self.temperature
        energy_T = (y_T**2 + mass_T**2).sqrt()
        kin_T = y_T**2 / (energy_T + mass_T)
        log_prob_kin_T = self.generator.log_prob(kin_T, cache=cache, **kwargs)
        log_prob_y_T = log_prob_kin_T + y_T.log() - energy_T.log()
        log_prob_y = log_prob_y_T - math.log(self.temperature)
        return log_prob_y

    def sample(
        self, nsamples: int, cache: str = "default", neglect_thermal: bool = False, **kwargs
    ):
        mass_T = self.get_mass_T(cache=cache, neglect_thermal=neglect_thermal)

        kin_T = self.generator.sample(nsamples, cache=cache, **kwargs)
        y_T = (kin_T * (kin_T + 2 * mass_T)).sqrt()
        y = y_T * self.temperature
        return y

    def square_moment(self, cache: str = "default", neglect_thermal: bool = False, **kwargs):
        mass_T = self.get_mass_T(cache=cache, neglect_thermal=neglect_thermal)

        term1 = self.generator.power_moment(2, cache=cache, **kwargs)
        term2 = 2 * mass_T.squeeze(dim=-1) * self.generator.power_moment(1, cache=cache, **kwargs)
        moment = self.temperature**2 * (term1 + term2)
        return moment

    def general_moment(
        self, g_func_y: callable, cache: str = "default", neglect_thermal: bool = False, **kwargs
    ):
        mass_T = self.get_mass_T(cache=cache, neglect_thermal=neglect_thermal)

        def g_func_kin_T(kin_T):
            m = mass_T.reshape(mass_T.shape[0], *([1] * (kin_T.ndim - 1)))
            y = (kin_T * (kin_T + 2 * m)).sqrt() * self.temperature
            return g_func_y(y)

        return self.generator.general_moment(g_func_kin_T, cache=cache, **kwargs)
