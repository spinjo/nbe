"""Tools for the momentum distribution."""

import math

import torch
import torch.distributions as D
import torch.nn.functional as F
from scipy.special import zeta
from torchquad import Boole, GaussLegendre, Simpson, Trapezoid


class MomentumGenerator(torch.nn.Module):
    """Abstract base class for momentum generative models."""

    def __init__(self, data, *args, **kwargs):
        super().__init__()
        self.data = data

    def sample(self, x, *args, nsamples=1, **kwargs):
        raise NotImplementedError

    def log_prob(self, x, y, *args, **kwargs):
        raise NotImplementedError

    def reset_cache(self):
        pass


class BetaMixture(MomentumGenerator):
    """Momentum generation with a mixture of Beta distributions.
    Fast, stable and expressive, but does not support fermions."""

    def __init__(self, net, get_alpha, *args, n_dist=10, parametrization_kwargs={}, **kwargs):
        super().__init__(*args, **kwargs)
        self.net = net(in_channels=2, out_channels=3 * n_dist)

        assert self.data.is_boson, "BetaMixture only supports bosons."
        self.get_alpha = get_alpha
        self.eps = torch.finfo(torch.get_default_dtype()).eps

        self.param = MomentumParametrization(**parametrization_kwargs)

    def log_prob(self, x, y, *args, **kwargs):
        u = self.param.y_to_u(y)

        u = u.clamp(self.eps, 1 - self.eps)
        u = u.transpose(0, 1)
        distribution = self._get_distribution(x, *args, **kwargs)
        logprob = distribution.log_prob(u)
        logprob = logprob.transpose(0, 1)

        jac = self.param.du_dy(y=y)
        logprob = logprob + jac.log()
        return logprob

    def sample(self, x, *args, nsamples=1, **kwargs):
        distribution = self._get_distribution(x, *args, **kwargs)
        u = distribution.sample((nsamples,))
        u = u.clamp(self.eps, 1 - self.eps)
        prob = distribution.log_prob(u).exp()
        u = u.transpose(0, 1)
        prob = prob.transpose(0, 1)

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

        mix = D.Categorical(probs=weights, validate_args=False)
        beta = D.Beta(alpha, beta, validate_args=False)
        distribution = D.MixtureSameFamily(mix, beta)
        return distribution


class GammaMixture(MomentumGenerator):
    """Momentum generation with a mixture of Beta distributions.
    Fast, stable and expressive, but does not support fermions."""

    def __init__(self, net, get_alpha, *args, n_dist=10, **kwargs):
        super().__init__(*args, **kwargs)
        self.net = net(in_channels=2, out_channels=3 * n_dist)

        assert self.data.is_boson, "GammaMixture only supports bosons."
        self.get_alpha = get_alpha
        self.eps = torch.finfo(torch.get_default_dtype()).eps

    def log_prob(self, x, y, *args, **kwargs):
        y = y.clamp(min=self.eps)
        y = y.transpose(0, 1)
        distribution = self._get_distribution(x, *args, **kwargs)
        logprob = distribution.log_prob(y)
        logprob = logprob.transpose(0, 1)
        return logprob

    def sample(self, x, *args, nsamples=1, **kwargs):
        distribution = self._get_distribution(x, *args, **kwargs)
        y = distribution.sample((nsamples,))
        y = y.clamp(min=self.eps)
        prob = distribution.log_prob(y).exp()
        y = y.transpose(0, 1)
        prob = prob.transpose(0, 1)
        return y, prob

    def _get_distribution(self, x, *args, **kwargs):
        alpha = self.get_alpha(x, *args, **kwargs)
        logalpha = alpha.log()
        logx = x.log()

        inputs = torch.stack([logx, logalpha], dim=-1)
        params = self.net(inputs).squeeze(-1)

        params = params.view(*params.shape[:-1], -1, 3)
        weights = F.softmax(params[..., 0], dim=-1)
        alpha = params[..., 1].exp() * 3  # initialize to Gamma(3,1)
        theta = params[..., 2].exp()

        mix = D.Categorical(probs=weights, validate_args=False)
        gamma = D.Gamma(alpha, theta, validate_args=False)
        distribution = D.MixtureSameFamily(mix, gamma)
        return distribution


class RejectionSampler(MomentumGenerator):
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

        self.param = MomentumParametrization(**parametrization_kwargs)
        self.integrator = MomentumIntegrator(**integrator_kwargs)

        # cache x-dependent norm, because it is expensive to compute
        self.cache_norm = None

    def reset_cache(self):
        self.cache_norm = None

    def _get_norm(self, x, *args, N_min=None, **kwargs):
        if self.cache_norm is not None:
            return self.cache_norm

        def func_norm(u_local):
            return self._get_prob_unnormalized(x, u_local, *args, **kwargs)

        norm = self.integrator.integrate(func_norm, N_min=N_min)
        norm = norm.clamp(min=torch.finfo(torch.get_default_dtype()).eps)
        self.cache_norm = norm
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

    def sample(self, x, *args, nsamples=1, **kwargs):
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
        alpha_type,
        get_number_density,
        get_alpha_coefficient,
        integrator_kwargs=dict(N=1000, eps=None),
        parametrization_kwargs=dict(alpha=2, beta=4),
        **kwargs,
    ):
        MomentumGenerator.__init__(self, *args, **kwargs)

        assert self.data.mass == 0
        assert alpha_type == "number_density"

        self.param = MomentumParametrization(**parametrization_kwargs)
        self.integrator = MomentumIntegrator(**integrator_kwargs)

        self.get_alpha = get_alpha
        self.alpha_type = alpha_type
        self.get_number_density = get_number_density
        self.get_alpha_coefficient = get_alpha_coefficient

        # cache x-dependent norm, because it is expensive to compute
        self.cache_norm = None

    def _get_prob_unnormalized(self, x, u, *args, **kwargs):
        y = self.param.u_to_y(u)
        n = self.get_number_density(x, *args, **kwargs).unsqueeze(-1)

        if self.data.is_boson:
            T = (math.pi**2 / zeta(3) * n).pow(1 / 3)
            f = 1 / (torch.exp(y / T) - 1)
        else:
            T = (4 / 3 * math.pi**2 / zeta(3) * n).pow(1 / 3)
            f = 1 / (torch.exp(y / T) + 1)

        alpha_coefficient = self.get_alpha_coefficient(self.alpha_type, x, y, *args, **kwargs)
        prob_unnormalized = f / alpha_coefficient
        return prob_unnormalized


class MomentumParametrization:
    """Parametrize momentum y in [0, inf] based on u in [0, 1]
    using a parametrized transformation.

    The default values for alpha and beta make the probability density in y similar
    to the fermion/boson equilibrium distributions for uniformly distributed u."""

    def __init__(self, alpha=2.5, beta=2.5):
        assert alpha >= 1
        assert beta > 0

        self.alpha = alpha
        self.beta = beta

    def y_to_u(self, y):
        return y**self.alpha / (self.beta**self.alpha + y**self.alpha)

    def u_to_y(self, u):
        return ((u * self.beta**self.alpha) / (1 - u)) ** (1 / self.alpha)

    def du_dy(self, y=None, u=None):
        if y is None:
            y = self.u_to_y(u)
        num = self.alpha * self.beta**self.alpha * y ** (self.alpha - 1)
        denom = (self.beta**self.alpha + y**self.alpha) ** 2
        return num / denom

    def dy_du(self, y=None, u=None):
        return 1 / self.du_dy(y=y, u=u)


class MomentumIntegrator:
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
