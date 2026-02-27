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

    def sample(self, nsamples, **kwargs):
        raise NotImplementedError

    def log_prob(self, y, **kwargs):
        raise NotImplementedError

    def clear_cache(self):
        pass


class GammaMixture(Generator):
    """Momentum generation with a mixture of Gamma distributions."""

    def __init__(
        self,
        is_boson=True,
        n_dist=50,
        conc_mean=2,
        conc_std=1,
        rate_mean=1,
        rate_std=1,
        num_laggauss=64,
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

    def fill_cache(self, params, equi_weight=None):
        params = params.view(*params.shape[:-1], self.n_dist, 3)

        # initialize close to Gamma(conc_mean, rate_mean)
        weights = F.softmax(params[..., 0], dim=-1)
        concentration = 1 + F.softplus(self.conc_std * params[..., 2]) * (
            self.conc_mean - 1
        ) / math.log(2)
        rate = params[..., 1].mul(self.rate_std).exp() * self.rate_mean

        # initialization that enforces correct p(0) behaviour
        # TODO: make this more systematic (currently very empirical, can find wrong solution)
        # concentration, weights = concentration.clone(), weights.clone()
        # concentration[:, 0] = 1 if self.is_boson else 2  # fermions perfect for Gamma(2,rate)
        # weight0 = 6 / math.pi**2 / rate[:, 0] * torch.exp(params[:, 0, 0])
        # weight0 = weight0.clamp(min=0, max=1)
        # weights[:, 0] = weight0
        # weights[:, 1:] = F.softmax(weights[..., 1:], dim=-1) * (1 - weight0.unsqueeze(-1))

        if equi_weight is not None:
            # fix number density; has to be evaluated for x=0
            moment = self.power_moment(1, weights=weights, rate=rate, conc=concentration)
            rate_scale = equi_weight * moment
            # rate = rate * rate_scale.unsqueeze(-1)
            conc_scale = 1 / rate_scale
            concentration = concentration * conc_scale.unsqueeze(-1)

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

    def log_prob(self, y, **kwargs):
        assert self.cache is not None
        distribution = self.cache["distribution"]

        y = y.clamp(min=self.eps).transpose(0, 1)
        logprob = distribution.log_prob(y)
        logprob = logprob.to(dtype=y.dtype, device=y.device)
        logprob = logprob.transpose(0, 1)
        return logprob

    def sample(self, nsamples, **kwargs):
        assert self.cache is not None
        distribution = self.cache["distribution"]
        device, dtype = self.cache["device"], self.cache["dtype"]

        y = distribution.sample((nsamples,)).clamp(min=self.eps)
        y = y.to(dtype=dtype, device=device)
        log_prob = distribution.log_prob(y)
        log_prob = log_prob.to(dtype=dtype, device=device)
        y, log_prob = y.transpose(0, 1), log_prob.transpose(0, 1)
        return y, log_prob

    def power_moment(self, r, weights=None, conc=None, rate=None, **kwargs):
        # Evaluate <y^r> with a positive real number r
        # For the equation see https://en.wikipedia.org/wiki/Gamma_distribution#Properties
        if weights is None or conc is None or rate is None:
            weights, conc, rate = [self.cache[k] for k in ["weights", "concentration", "rate"]]

        moment = weights * rate ** (-r) * torch.lgamma(conc + r).exp() / torch.lgamma(conc).exp()
        moment = moment.sum(dim=-1)
        return moment

    def general_moment(self, g_func, **kwargs):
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
