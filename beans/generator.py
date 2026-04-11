"""Tools for the momentum distribution."""

import math

import torch
import torch.distributions as D
import torch.nn.functional as F
from numpy.polynomial.laguerre import laggauss
from torch.nn import Module


class GammaNakagamiMixture(Module):
    """Momentum generation with a mixture of Gamma and Nakagami distributions."""

    def __init__(
        self,
        n_dist: int = 50,
        square_fraction: float = 0.5,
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
        square_mask = torch.ones(n_dist, dtype=torch.bool)
        square_mask[int(square_fraction * n_dist) :] = False
        self.register_buffer("square_mask", square_mask)

        assert conc_mean >= 1
        assert conc_std > 0
        assert rate_mean > 0
        assert rate_std > 0
        self.conc_mean = conc_mean
        self.conc_std = conc_std
        self.rate_mean = rate_mean
        self.rate_std = rate_std

        self.laggauss_cache = {}
        self.num_laggauss = num_laggauss
        self.load_laggauss(num_laggauss)

        self.cache = {}

    def load_laggauss(self, num_laggauss: int):
        assert num_laggauss <= 186, f"num_laggauss={num_laggauss}>186 not supported"
        laggauss_nodes, laggauss_weights = laggauss(num_laggauss)
        laggauss_nodes = torch.tensor(laggauss_nodes)[None, None, :]
        laggauss_weights = torch.tensor(laggauss_weights)[None, None, :]
        assert torch.isfinite(laggauss_nodes).all() and torch.isfinite(laggauss_weights).all(), (
            f"Gauss-Laguerre nodes+weights are non-finite for num_laggauss={num_laggauss}"
        )
        self.laggauss_cache[num_laggauss] = [laggauss_nodes, laggauss_weights]

    def clear_cache(self, cache: str | None = None):
        if cache is None:
            self.cache = {}
        else:
            del self.cache[cache]

    def fill_cache(
        self,
        params: torch.Tensor,
        conc_lin_offset: torch.Tensor | None = None,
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

        conc_lin = concentration[..., ~self.square_mask]
        if conc_lin_offset is not None:
            # treshold to avoid 1/y poles in f
            conc_lin = conc_lin + conc_lin_offset
        rate_lin = rate[..., ~self.square_mask]
        conc_sq = concentration[..., self.square_mask]
        rate_sq = rate[..., self.square_mask]
        gamma = D.Gamma(conc_lin, rate_lin, validate_args=False)
        nakagami = Nakagami(conc_sq, rate_sq, validate_args=False)
        mix = D.Categorical(probs=weights)
        distribution = MixtureDifferentFamily(
            mix, components=[nakagami, gamma], validate_args=False
        )

        self.cache[cache] = {
            "device": params.device,
            "dtype": params.dtype,
            "weights_lin": weights[..., ~self.square_mask],
            "weights_sq": weights[..., self.square_mask],
            "conc_lin": conc_lin,
            "rate_lin": rate_lin,
            "conc_sq": conc_sq,
            "rate_sq": rate_sq,
            "distribution": distribution,
        }

    def log_prob(self, y: torch.Tensor, cache: str = "default"):
        distribution = self.cache[cache]["distribution"]

        y = y.transpose(0, 1).clamp(min=self.y_min)
        logprob = distribution.log_prob(y)
        logprob = logprob.to(dtype=y.dtype, device=y.device)
        logprob = logprob.transpose(0, 1)
        return logprob

    def sample(self, nsamples: int, cache: str = "default"):
        distribution = self.cache[cache]["distribution"]
        device, dtype = self.cache[cache]["device"], self.cache[cache]["dtype"]

        y = distribution.sample((nsamples,)).clamp(min=self.y_min)
        y = y.transpose(0, 1).to(dtype=dtype, device=device)
        return y

    def power_moment(self, power: float, cache: str = "default"):
        kwargs_lin = [self.cache[cache][k] for k in ["weights_lin", "conc_lin", "rate_lin"]]
        contribution_lin = self._power_moment(power, *kwargs_lin)

        kwargs_sq = [self.cache[cache][k] for k in ["weights_sq", "conc_sq", "rate_sq"]]
        contribution_sq = self._power_moment(power / 2, *kwargs_sq)
        return contribution_lin + contribution_sq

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
        kwargs_lin = [self.cache[cache][k] for k in ["weights_lin", "conc_lin", "rate_lin"]]
        contribution_lin = self._general_moment(g_func, *kwargs_lin, **kwargs)

        def g_func_sq(u):
            return g_func(u.sqrt())

        kwargs_sq = [self.cache[cache][k] for k in ["weights_sq", "conc_sq", "rate_sq"]]
        contribution_sq = self._general_moment(g_func_sq, *kwargs_sq, **kwargs)
        return contribution_lin + contribution_sq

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
        if num_laggauss not in self.laggauss_cache.keys():
            self.load_laggauss(num_laggauss)
        lg_nodes, lg_weights = self.laggauss_cache[num_laggauss]
        lg_nodes, lg_weights = lg_nodes.to(rate.dtype), lg_weights.to(rate.dtype)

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


class EquilibriumGammaMixture(GammaNakagamiMixture):
    """Hard-coded gamma mixture series representation.
    Include tiny learnable correction to avoid complaints from boilerplate code.
    NOTE: This was added for testing purposes, not actually used.
    """

    def __init__(self, *args, n_dist: int = 100, **kwargs):
        super().__init__(*args, n_dist=n_dist, **kwargs)
        self.num_params = self.n_dist
        assert self.square_mask.sum() == 0, (
            "square_fraction must be 0 for equilibrium gamma mixture"
        )

    def fill_cache(self, params: torch.Tensor, cache: str = "default"):
        # gamma mixture representation of Bose-Einstein distribution
        k = torch.arange(1, self.n_dist + 1, device=params.device, dtype=params.dtype).unsqueeze(0)
        weights = 6 / (math.pi**2 * k**2)
        concentration = 2 * torch.ones_like(weights)
        rate = k

        # learnable correction to have gradients
        learnable_pseudo_correction = 1 + self.eps * params
        log_weights = weights.log() * learnable_pseudo_correction

        weights = F.softmax(log_weights, dim=-1)
        mix = D.Categorical(probs=weights)
        gamma = D.Gamma(concentration, rate)
        distribution = D.MixtureSameFamily(mix, gamma)

        self.cache[cache] = {
            "device": params.device,
            "dtype": params.dtype,
            "weights": weights,
            "concentration": concentration,
            "rate": rate,
            "distribution": distribution,
        }


class GeneratorTemperatureScaled(Module):
    """Wrapper around any generator class that rescales momentum by temperature"""

    def __init__(self, generator, temperature):
        super().__init__()
        self.generator = generator
        self.temperature = temperature

    @property
    def cache(self):
        return self.generator.cache

    def fill_cache(self, *args, **kwargs):
        self.generator.fill_cache(*args, **kwargs)

    def clear_cache(self, cache: str | None = None):
        self.generator.clear_cache(cache=cache)

    def log_prob(self, y: torch.Tensor, **kwargs):
        z = y / self.temperature
        log_prob_z = self.generator.log_prob(z, **kwargs)
        log_prob_y = log_prob_z - math.log(self.temperature)
        return log_prob_y

    def sample(self, nsamples: int, **kwargs):
        z = self.generator.sample(nsamples, **kwargs)
        y = z * self.temperature
        return y

    def power_moment(self, power: float, **kwargs):
        moment_z = self.generator.power_moment(power, **kwargs)
        moment_y = self.temperature**power * moment_z
        return moment_y

    def general_moment(self, g_func_y: callable, **kwargs):
        def g_func_z(z):
            y = z * self.temperature
            return g_func_y(y)

        return self.generator.general_moment(g_func_z, **kwargs)


class Nakagami(D.TransformedDistribution):
    def __init__(self, concentration, rate, validate_args=None):
        gamma = D.Gamma(concentration, rate, validate_args=validate_args)
        super().__init__(
            gamma, D.transforms.PowerTransform(exponent=0.5), validate_args=validate_args
        )


class MixtureDifferentFamily(D.Distribution):
    def __init__(self, mix, components, validate_args=None):
        self.mix = mix
        self.components = components
        self.num_per_family = [d.batch_shape[-1] for d in components]
        self.K = sum(self.num_per_family)
        event_shapes = {d.event_shape for d in components}
        event_shape = event_shapes.pop()
        batch_shape = self.mix.batch_shape
        super().__init__(batch_shape, event_shape, validate_args=validate_args)

        self.log_mix_weights = torch.log_softmax(mix.logits, dim=-1)

    @torch.no_grad()
    def sample(self, sample_shape):
        return self._sample(sample_shape)

    def rsample(self, sample_shape):
        return self._sample(sample_shape)

    def _sample(self, sample_shape):
        indices = self.mix.sample(sample_shape)
        all_samples = torch.cat([c.rsample(sample_shape) for c in self.components], dim=-1)
        idx = indices.unsqueeze(-1)
        for _ in self.event_shape:
            idx = idx.unsqueeze(-1)
        idx = idx.expand_as(all_samples.select(-1, 0).unsqueeze(-1))
        return all_samples.gather(-1, idx).squeeze(-1)

    def log_prob(self, value):
        value_expanded = value.unsqueeze(-1)
        family_log_probs = []
        for comp in self.components:
            n = comp.batch_shape[-1]
            expand_shape = list(value_expanded.shape)
            expand_shape[-1] = n
            lp = comp.log_prob(value_expanded.expand(*expand_shape))
            family_log_probs.append(lp)
        all_log_probs = torch.cat(family_log_probs, dim=-1)
        return torch.logsumexp(all_log_probs + self.log_mix_weights, dim=-1)
