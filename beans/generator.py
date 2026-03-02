"""Tools for the momentum distribution."""

import math

import torch
import torch.distributions as D
import torch.nn.functional as F
from numpy.polynomial.laguerre import laggauss


class Generator(torch.nn.Module):
    """Abstract base class for momentum generative models."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def sample(self, nsamples: int, **kwargs):
        raise NotImplementedError

    def log_prob(self, y: torch.Tensor, **kwargs):
        raise NotImplementedError

    def clear_cache(self):
        pass


class GammaMixture(Generator):
    """Momentum generation with a mixture of Gamma distributions."""

    def __init__(
        self,
        is_boson: bool = True,
        n_dist: int = 50,
        conc_mean: float = 2,
        conc_std: float = 1,
        rate_mean: float = 1,
        rate_std: float = 1,
        num_laggauss: int = 64,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.eps = torch.finfo(torch.get_default_dtype()).eps

        self.is_boson = is_boson
        self.num_params = 3 * n_dist
        self.n_dist = n_dist

        assert conc_mean > 0
        assert conc_std > 0
        assert rate_mean > 0
        assert rate_std > 0
        self.conc_mean = conc_mean
        self.conc_std = conc_std
        self.rate_mean = rate_mean
        self.rate_std = rate_std

        assert num_laggauss <= 186, f"num_laggauss={num_laggauss}>186 not supported"
        laggauss_nodes, laggauss_weights = laggauss(num_laggauss)
        self.laggauss_nodes = torch.tensor(laggauss_nodes)[None, None, :]
        self.laggauss_weights = torch.tensor(laggauss_weights)[None, None, :]
        assert (
            torch.isfinite(self.laggauss_nodes).all()
            and torch.isfinite(self.laggauss_weights).all()
        ), f"Gauss-Laguerre nodes+weights are non-finite for num_laggauss={num_laggauss}"

        self.cache = None

    def clear_cache(self):
        self.cache = None

    def fill_cache(self, params: torch.Tensor):
        params = params.view(*params.shape[:-1], self.n_dist, 3)

        # initialize to Gamma(conc_mean+/-conc_std, rate_mean+/-rate_std)
        weights = F.softmax(params[..., 0], dim=-1)
        concentration = 1 + F.softplus(self.conc_std * params[..., 2]) * (
            self.conc_mean - 1
        ) / math.log(2)
        rate = params[..., 1].mul(self.rate_std).exp() * self.rate_mean

        mix = D.Categorical(probs=weights)
        gamma = D.Gamma(concentration, rate)
        distribution = D.MixtureSameFamily(mix, gamma)

        self.cache = {
            "device": params.device,
            "dtype": params.dtype,
            "weights": weights,
            "concentration": concentration,
            "rate": rate,
            "distribution": distribution,
        }

    def log_prob(self, y: torch.Tensor, **kwargs):
        assert self.cache is not None
        distribution = self.cache["distribution"]

        y = y.clamp(min=self.eps).transpose(0, 1)
        logprob = distribution.log_prob(y)
        logprob = logprob.to(dtype=y.dtype, device=y.device)
        logprob = logprob.transpose(0, 1)
        return logprob

    def sample(self, nsamples: int, **kwargs):
        assert self.cache is not None
        distribution = self.cache["distribution"]
        device, dtype = self.cache["device"], self.cache["dtype"]

        y = distribution.sample((nsamples,)).clamp(min=self.eps)
        y = y.to(dtype=dtype, device=device)
        log_prob = distribution.log_prob(y)
        log_prob = log_prob.to(dtype=dtype, device=device)
        y, log_prob = y.transpose(0, 1), log_prob.transpose(0, 1)
        return y, log_prob

    def power_moment(
        self,
        r: float,
        weights: torch.Tensor = None,
        conc: torch.Tensor = None,
        rate: torch.Tensor = None,
        **kwargs,
    ):
        # Evaluate <y^r> with a positive real number r
        # See https://en.wikipedia.org/wiki/Gamma_distribution#Properties
        if weights is None or conc is None or rate is None:
            weights, conc, rate = [self.cache[k] for k in ["weights", "concentration", "rate"]]

        moment = weights * rate ** (-r) * torch.lgamma(conc + r).exp() / torch.lgamma(conc).exp()
        moment = moment.sum(dim=-1)
        return moment

    def general_moment(self, g_func: callable, **kwargs):
        # Evaluate <g(y)> using Gauss-Laguerre quadrature
        weights, conc, rate = [
            self.cache[k].unsqueeze(-1) for k in ["weights", "concentration", "rate"]
        ]
        laggauss_nodes, laggauss_weights = (
            self.laggauss_nodes.to(rate.dtype),
            self.laggauss_weights.to(rate.dtype),
        )

        arg = laggauss_nodes / rate
        g_val = g_func(arg.reshape(rate.shape[0], -1))
        g_val = g_val.reshape(arg.shape)
        moment = (
            weights
            / torch.lgamma(conc).exp()
            * laggauss_weights
            * laggauss_nodes.pow(conc - 1)
            * g_val
        )
        moment = moment.sum([-1, -2])
        return moment


class EquilibriumGammaMixture(GammaMixture):
    """Hard-coded gamma mixture series representation.
    Include tiny learnable correction to avoid complaints from boilerplate code.
    """

    def __init__(self, n_dist: int = 100, eps_learned: float = 1e-10, **kwargs):
        super().__init__(n_dist=n_dist, **kwargs)
        self.num_params = self.n_dist
        self.eps_learned = eps_learned

    def fill_cache(self, params: torch.Tensor):
        # gamma mixture representation of Bose-Einstein distribution
        k = torch.arange(1, self.n_dist + 1, device=params.device, dtype=params.dtype).unsqueeze(0)
        weights = 6 / (math.pi**2 * k**2)
        concentration = 2 * torch.ones_like(weights)
        rate = k

        # learnable correction to have gradients
        learnable_pseudo_correction = 1 + self.eps_learned * params
        log_weights = weights.log() * learnable_pseudo_correction

        weights = F.softmax(log_weights, dim=-1)
        mix = D.Categorical(probs=weights)
        gamma = D.Gamma(concentration, rate)
        distribution = D.MixtureSameFamily(mix, gamma)

        self.cache = {
            "device": params.device,
            "dtype": params.dtype,
            "weights": weights,
            "concentration": concentration,
            "rate": rate,
            "distribution": distribution,
        }
