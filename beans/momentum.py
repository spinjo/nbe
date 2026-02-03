"""Tools for the momentum distribution."""

import math

import torch
import torch.distributions as D
import torch.nn.functional as F
from scipy.special import zeta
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

    def reset_cache(self):
        pass


class BetaMixture(Generator):
    """Momentum generation with a mixture of Beta distributions.
    Fast, stable and expressive, but does not support fermions."""

    def __init__(self, net, get_alpha, *args, n_dist=10, parametrization_kwargs={}, **kwargs):
        super().__init__(*args, **kwargs)
        self.net = net(in_channels=2, out_channels=3 * n_dist)

        assert self.data.is_boson, "BetaMixture only supports bosons."
        self.get_alpha = get_alpha

        self.param = Parametrization(**parametrization_kwargs)

    def log_prob(self, x, y, *args, **kwargs):
        distribution = self._get_distribution(x, *args, **kwargs)

        u = self.param.y_to_u(y).transpose(0, 1)
        logprob = distribution.log_prob(u)
        logprob = logprob.transpose(0, 1)

        jac = self.param.du_dy(y=y)
        logprob = logprob + jac.log()
        return logprob

    def sample(self, x, nsamples, *args, **kwargs):
        distribution = self._get_distribution(x, *args, **kwargs)

        u = distribution.sample((nsamples,))
        prob = distribution.log_prob(u).exp()
        u, prob = u.transpose(0, 1), prob.transpose(0, 1)

        y = self.param.u_to_y(u)
        jac = self.param.dy_du(y=y)
        prob = prob * jac
        return y, prob

    def _get_distribution(self, x, *args, **kwargs):
        alpha = self.get_alpha(x, *args, **kwargs)
        logalpha = alpha.log()
        logx = x.log()

        inputs = torch.stack([logx, logalpha], dim=-1)
        params = self.net(inputs).squeeze(-1)

        params = params.view(*params.shape[:-1], -1, 3)
        weights = F.softmax(params[..., 0], dim=-1)
        alpha = F.softplus(params[..., 1])
        beta = F.softplus(params[..., 2])

        mix = D.Categorical(probs=weights)
        beta = D.Beta(alpha, beta)
        distribution = D.MixtureSameFamily(mix, beta)
        return distribution


class GammaMixture(Generator):
    """Momentum generation with a mixture of Beta distributions.
    Fast, stable and expressive, but does not support fermions."""

    def __init__(self, net, get_alpha, *args, n_dist=10, concentration_0=2, rate_0=1, **kwargs):
        super().__init__(*args, **kwargs)
        self.net = net(in_channels=2, out_channels=3 * n_dist)

        assert self.data.is_boson, "GammaMixture only supports bosons."
        self.get_alpha = get_alpha
        self.eps = torch.finfo(torch.get_default_dtype()).eps

        self.n_dist = n_dist
        self.concentration_0 = concentration_0
        self.rate_0 = rate_0

        # cache x-dependent norm, because it is expensive to compute
        self.cache = {}

    def reset_cache(self):
        self.cache = {}

    def log_prob(self, x, y, *args, **kwargs):
        distribution = self._get_distribution(x, *args, **kwargs)

        y = y.clamp(min=self.eps).transpose(0, 1)
        logprob = distribution.log_prob(y)
        logprob = logprob.to(dtype=x.dtype, device=x.device)
        logprob = logprob.transpose(0, 1)
        return logprob

    def sample(self, x, nsamples, *args, **kwargs):
        distribution = self._get_distribution(x, *args, **kwargs)

        y = distribution.sample((nsamples,)).clamp(min=self.eps)
        y = y.to(dtype=x.dtype, device=x.device)
        prob = distribution.log_prob(y).exp()
        prob = prob.to(dtype=x.dtype, device=x.device)
        y, prob = y.transpose(0, 1), prob.transpose(0, 1)
        return y, prob

    def _get_distribution(self, x, *args, **kwargs):
        if self.cache.get("distribution", None) is not None:
            return self.cache["distribution"]

        alpha = self.get_alpha(x, *args, **kwargs)
        logalpha, logx = alpha.log(), x.log()

        inputs = torch.stack([logx, logalpha], dim=-1)
        params = self.net(inputs).squeeze(-1)

        params = params.view(*params.shape[:-1], -1, 3)

        # initialize to Gamma(2,1)
        weights = F.softmax(params[..., 0], dim=-1)
        concentration = 1 + F.softplus(params[..., 2]) * (self.concentration_0 - 1) / math.log(2)
        rate = params[..., 1].exp() * self.rate_0

        # initialization that enforces correct p(0) behaviour
        # concentration, weights = concentration.clone(), weights.clone()
        # concentration[:, 0] = 1
        # weight0 = 6 / math.pi**2 / rate[:, 0] #* torch.exp(params[:, 0, 0])
        # weight0 = weight0.clamp(max=1)
        # weights[:,0] = weight0
        # weights[:,1:] = F.softmax(weights[..., 1:], dim=-1) * (1 - weight0)

        mix = D.Categorical(probs=weights)
        gamma = D.Gamma(concentration, rate)
        distribution = D.MixtureSameFamily(mix, gamma)
        self.cache["distribution"] = distribution
        self.cache["weights"] = weights.squeeze(0)
        self.cache["rate"] = rate.squeeze(0)
        self.cache["concentration"] = concentration.squeeze(0)
        return distribution


class ErlangMixture(GammaMixture):
    def __init__(self, net, *args, n_dist=100, dk=1, max_k=None, **kwargs):
        Generator.__init__(self, *args, **kwargs)
        self.net = net(in_channels=1, out_channels=2 * n_dist)
        self.n_dist = n_dist
        if dk is not None:
            assert max_k is None
            self.dk = dk
        elif max_k is not None:
            assert dk is None
            self.dk = max_k / n_dist

        self.eps = torch.finfo(torch.get_default_dtype()).eps

        # cache x-dependent norm, because it is expensive to compute
        self.cache = {}

    def reset_cache(self):
        self.cache = {}

    def _get_distribution(self, x, *args, **kwargs):
        if self.cache.get("distribution", None) is not None:
            return self.cache["distribution"]
        logx = x.log().unsqueeze(-1)

        params = self.net(logx).squeeze(-1)

        params = params.view(*params.shape[:-1], -1, 2)
        weights = F.softmax(params[..., 0], dim=-1)
        concentration = params[..., 1].exp() * 2
        rate = self.dk * torch.arange(1, self.n_dist + 1, device=x.device, dtype=params.dtype)
        rate = rate.unsqueeze(0).expand(weights.shape)

        mix = D.Categorical(probs=weights)
        gamma = D.Gamma(concentration, rate)
        distribution = D.MixtureSameFamily(mix, gamma)
        self.cache["distribution"] = distribution
        self.cache["weights"] = weights.squeeze(0)
        self.cache["rate"] = rate.squeeze(0)
        self.cache["concentration"] = concentration.squeeze(0)
        return distribution


class EquilibriumGammaMixture(GammaMixture):
    # note: this is not learnable!
    def __init__(
        self,
        net,
        *args,
        alpha,
        n_dist=100,
        **kwargs,
    ):
        Generator.__init__(self, *args, **kwargs)
        self.net = net(in_channels=1, out_channels=n_dist)
        self.n_dist = n_dist

        assert self.data.mass == 0.0
        assert self.data.is_boson  # fermions more complicated
        assert alpha == "phasespace"  # could also implement others

        self.eps = torch.finfo(torch.get_default_dtype()).eps

        # cache x-dependent norm, because it is expensive to compute
        self.cache = {}

    def reset_cache(self):
        self.cache = {}

    def _get_distribution(self, x, *args, **kwargs):
        if self.cache.get("distribution", None) is not None:
            return self.cache["distribution"]
        logx = x.log().unsqueeze(-1)

        params = self.net(logx).squeeze(-1)

        # initialize to analytical solution
        k = torch.arange(1, self.n_dist + 1, device=x.device, dtype=x.dtype).unsqueeze(0)
        true_weights = 6 / (math.pi**2 * k**2)
        log_weights = true_weights.log() * (1 + 1e-10 * params)
        weights = F.softmax(log_weights, dim=-1)
        concentration = 2 * torch.ones_like(weights)
        rate = k

        mix = D.Categorical(probs=weights)
        gamma = D.Gamma(concentration, rate)
        distribution = D.MixtureSameFamily(mix, gamma)
        self.cache["distribution"] = distribution
        return distribution


class RejectionSampler(Generator):
    """Momentum generation with rejection sampling.
    The most flexible approach, but requires care to run efficiently.
    We will eventually need this for fermions."""

    def __init__(
        self,
        net,
        get_alpha,
        *args,
        integrator_kwargs=dict(N=1000, eps=None),
        parametrization_kwargs=dict(alpha=2, beta=4),
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.net = net(in_channels=3, out_channels=1)
        self.get_alpha = get_alpha

        if not self.data.is_boson:
            raise NotImplementedError("Fermion stuff to be done.")

        self.param = Parametrization(**parametrization_kwargs)
        self.integrator = Integrator(**integrator_kwargs)

        # cache x-dependent norm, because it is expensive to compute
        self.cache = {}

    def reset_cache(self):
        self.cache = {}

    def _get_norm(self, x, *args, N_min=None, **kwargs):
        if self.cache.get("norm", None) is not None:
            return self.cache["norm"]

        def func_norm(u_local):
            return self._get_prob_unnormalized(x, u_local, *args, **kwargs)

        norm = self.integrator.integrate(func_norm, N_min=N_min)
        norm = norm.clamp(min=torch.finfo(torch.get_default_dtype()).eps)
        self.cache["norm"] = norm
        return norm

    def log_prob(self, x, y, *args, **kwargs):
        u = self.param.y_to_u(y)
        prob_unnormalized_u = self._get_prob_unnormalized(x, u, *args, **kwargs)

        norm_u = self._get_norm(x, *args, N_max=y.shape[1], **kwargs)
        prob_u = prob_unnormalized_u / norm_u.unsqueeze(-1)
        logprob_u = prob_u.log()

        jacobian = self.param.du_dy(y=y)
        logprob_y = logprob_u + jacobian.log()
        return logprob_y

    def sample(self, x, nsamples, *args, **kwargs):
        raise NotImplementedError("Needed once we do momentum importance sampling.")

    def _get_u_grid(self, y):
        N = max(self.grid_min, y.shape[1])
        u_grid = torch.linspace(self.grid_eps, 1 - self.grid_eps, N).unsqueeze(0)
        return u_grid

    def _get_prob_unnormalized(self, x, u, *args, **kwargs):
        alpha = self.get_alpha(x, *args, **kwargs)
        logalpha = alpha.log()
        logx = x.log()
        logx = logx.unsqueeze(-1).expand_as(u)
        logalpha = logalpha.unsqueeze(-1).expand_as(u)

        inputs = torch.stack([logx, logalpha, u], dim=-1)
        output = self.net(inputs).squeeze(-1)
        prob_unnormalized = output.exp()
        return prob_unnormalized


class EquilibriumRejectionSampler(RejectionSampler):
    def __init__(
        self,
        *args,
        get_alpha,
        alpha,
        get_number_density,
        get_alpha_coefficient,
        integrator_kwargs=dict(N=1000, eps=None),
        parametrization_kwargs=dict(alpha=2, beta=4),
        **kwargs,
    ):
        Generator.__init__(self, *args, **kwargs)

        assert self.data.mass == 0.0
        assert alpha == "number_density"

        self.param = Parametrization(**parametrization_kwargs)
        self.integrator = Integrator(**integrator_kwargs)

        self.get_alpha = get_alpha
        self.alpha = alpha
        self.get_number_density = get_number_density
        self.get_alpha_coefficient = get_alpha_coefficient

        # cache x-dependent norm, because it is expensive to compute
        self.cache = {}

    def _get_prob_unnormalized(self, x, u, *args, **kwargs):
        y = self.param.u_to_y(u)
        n = self.get_number_density(x, *args, **kwargs).unsqueeze(-1)

        if self.data.is_boson:
            T = (math.pi**2 / zeta(3) * n).pow(1 / 3)
            f = 1 / (torch.exp(y / T) - 1)
        else:
            T = (4 / 3 * math.pi**2 / zeta(3) * n).pow(1 / 3)
            f = 1 / (torch.exp(y / T) + 1)

        alpha_coefficient = self.get_alpha_coefficient(self.alpha, x, y, *args, **kwargs)
        prob_unnormalized = f / alpha_coefficient
        return prob_unnormalized


class Parametrization:
    """Parametrize momentum y in [0, inf] based on u in [0, 1]
    using a parametrized transformation.

    The default values for alpha and beta make the probability density in y similar
    to the fermion/boson equilibrium distributions for uniformly distributed u.
    """

    def __init__(self, alpha=2.5, beta=2.5, eps=None):
        assert alpha >= 1
        assert beta > 0

        self.alpha = alpha
        self.beta = beta

        self.eps = torch.finfo(torch.get_default_dtype()).eps if eps is None else eps

    def y_to_u(self, y):
        u = y**self.alpha / (self.beta**self.alpha + y**self.alpha)
        return u.clamp(min=self.eps, max=1 - self.eps)

    def u_to_y(self, u):
        u = u.clamp(min=self.eps, max=1 - self.eps)
        return ((u * self.beta**self.alpha) / (1 - u)) ** (1 / self.alpha)

    def du_dy(self, y=None, u=None):
        if y is None:
            y = self.u_to_y(u)
        num = self.alpha * self.beta**self.alpha * y ** (self.alpha - 1)
        denom = (self.beta**self.alpha + y**self.alpha) ** 2
        return num / denom

    def dy_du(self, y=None, u=None):
        return 1 / self.du_dy(y=y, u=u)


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
