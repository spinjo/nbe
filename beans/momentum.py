"""Tools for the momentum distribution."""

import math

import torch
import torch.distributions as D
import torch.nn.functional as F
from torchquad import Boole, GaussLegendre, Simpson, Trapezoid


class Generator(torch.nn.Module):
    """Abstract base class for momentum generative models."""

    def __init__(self, data, *args, **kwargs):
        super().__init__()
        self.data = data

    def sample(self, x, nsamples, *args, **kwargs):
        raise NotImplementedError

    def log_prob(self, x, y, *args, **kwargs):
        raise NotImplementedError

    def clear_cache(self):
        pass


class GammaMixture(Generator):
    """Momentum generation with a mixture of Gamma distributions."""

    def __init__(
        self, *args, n_dist=50, conc_mean=2, conc_std=1, rate_mean=1, rate_std=1, **kwargs
    ):
        super().__init__(*args, **kwargs)

        assert self.data.is_boson, "GammaMixture only supports bosons."
        self.eps = torch.finfo(torch.get_default_dtype()).eps

        self.num_params = 3 * n_dist
        self.n_dist = n_dist
        self.conc_mean = conc_mean
        self.conc_std = conc_std
        self.rate_mean = rate_mean
        self.rate_std = rate_std

        self.cache = None

    def clear_cache(self):
        self.cache = None

    def fill_cache(self, params):
        params = params.view(*params.shape[:-1], self.n_dist, 3)

        # initialize close to Gamma(conc_mean, rate_mean)
        weights = F.softmax(params[..., 0], dim=-1)
        concentration = 1 + F.softplus(self.conc_std * params[..., 2]) * (
            self.conc_mean - 1
        ) / math.log(2)
        rate = params[..., 1].mul(self.rate_std).exp() * self.rate_mean

        # initialization that enforces correct p(0) behaviour
        # TODO: make this more systematic (currently very empirical, can find wrong solution)
        concentration, weights = concentration.clone(), weights.clone()
        concentration[:, 0] = 1
        weight0 = 6 / math.pi**2 / rate[:, 0] * torch.exp(params[:, 0, 0])
        weight0 = weight0.clamp(min=0, max=1)
        weights[:, 0] = weight0
        weights[:, 1:] = F.softmax(weights[..., 1:], dim=-1) * (1 - weight0)

        mix = D.Categorical(probs=weights)
        gamma = D.Gamma(concentration, rate)
        distribution = D.MixtureSameFamily(mix, gamma)

        self.cache = {
            "weights": weights,
            "concentration": concentration,
            "rate": rate,
            "distribution": distribution,
        }

    def log_prob(self, x, y, *args, **kwargs):
        assert self.cache is not None
        distribution = self.cache["distribution"]

        y = y.clamp(min=self.eps).transpose(0, 1)
        logprob = distribution.log_prob(y)
        logprob = logprob.to(dtype=x.dtype, device=x.device)
        logprob = logprob.transpose(0, 1)
        return logprob

    def sample(self, x, nsamples, *args, **kwargs):
        assert self.cache is not None
        distribution = self.cache["distribution"]

        y = distribution.sample((nsamples,)).clamp(min=self.eps)
        y = y.to(dtype=x.dtype, device=x.device)
        prob = distribution.log_prob(y).exp()
        prob = prob.to(dtype=x.dtype, device=x.device)
        y, prob = y.transpose(0, 1), prob.transpose(0, 1)
        return y, prob


class EquilibriumGammaMixture(GammaMixture):
    def __init__(self, *args, n_dist=100, eps_learned=1e-10, **kwargs):
        super().__init__(*args, n_dist=n_dist, **kwargs)
        self.num_params = self.n_dist
        self.eps_learned = eps_learned

    def fill_cache(self, params):
        # gamma mixture representation of Bose-Einstein distribution
        k = torch.arange(1, self.n_dist + 1, device=params.device, dtype=params.dtype).unsqueeze(0)
        weights = 6 / (math.pi**2 * k**2)
        learnable_pseudo_correction = (
            1 + self.eps_learned * params
        )  # gradient-dependent correction to enable learning
        log_weights = weights.log() * learnable_pseudo_correction
        weights = F.softmax(log_weights, dim=-1)
        concentration = 2 * torch.ones_like(weights)
        rate = k

        mix = D.Categorical(probs=weights)
        gamma = D.Gamma(concentration, rate)
        distribution = D.MixtureSameFamily(mix, gamma)

        self.cache = {
            "weights": weights,
            "concentration": concentration,
            "rate": rate,
            "distribution": distribution,
        }


class Integrator:
    def __init__(self, approach="trapezoid", N=1000, eps=1e-5):
        INTEGRATOR_DICT = {
            "trapezoid": Trapezoid,
            "simpson": Simpson,
            "boole": Boole,
            "gausslegendre": GaussLegendre,
        }
        self.integrator = INTEGRATOR_DICT[approach]()
        self.N = N

        if eps is None:
            eps = torch.finfo(torch.get_default_dtype()).eps
        self.eps = eps

    def integrate(self, func, N_min=None, N_max=None):
        def func_raw(u_local):
            u_local = u_local.squeeze(-1).unsqueeze(0)
            result = func(u_local)
            return result.transpose(0, 1)

        assert not (N_min and N_max), "Only one of N_min and N_max can be specified."
        if N_max is not None:
            N = min(self.N, N_max)
        elif N_min is not None:
            N = max(self.N, N_min)
        else:
            N = self.N
        return self.integrator.integrate(
            func_raw, dim=1, integration_domain=[[self.eps, 1 - self.eps]], N=N
        )
