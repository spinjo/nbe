import math

import torch
import torch.distributions as D
import torch.func
import torch.nn.functional as F
from torch.nn import Module

from .laggauss import get_nodes_weights


class GammaMixture(Module):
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

        # buffer holding the prepared params for the cached path; non-persistent (prepare() changes its shape)
        self.register_buffer("params", torch.zeros(self.num_params), persistent=False)

    def prepare(self, params: torch.Tensor):
        self.params = params

    def _unpack_params(self, params: torch.Tensor, max: float = 20):
        # reshape (not view): vmap-safe; channels 0/1/2 = logits/rate/conc
        params = params.reshape(*params.shape[:-1], self.n_dist, 3)
        log_weights = F.log_softmax(params[..., 0].clamp(max=max), dim=-1)
        arg = F.softplus(self.conc_std * params[..., 2].clamp(max=max))
        concentration = 1 + arg * (self.conc_mean - 1) / math.log(2)
        rate = params[..., 1].mul(self.rate_std).clamp(max=max).exp() * self.rate_mean
        rate = rate.clamp(min=self.tiny)
        return log_weights, concentration, rate

    @staticmethod
    def _gamma_log_prob(z: torch.Tensor, conc: torch.Tensor, rate: torch.Tensor):
        # written out to stay torch.func-pure (no D.*)
        return conc * rate.log() - torch.lgamma(conc) + (conc - 1) * z.log() - rate * z

    def _mixture_log_prob(
        self, z: torch.Tensor, log_weights: torch.Tensor, conc: torch.Tensor, rate: torch.Tensor
    ):
        # z: (..., 1) broadcasts over n_dist
        lp_comp = self._gamma_log_prob(z, conc, rate)
        lp = torch.logsumexp(log_weights + lp_comp, dim=-1)
        return lp.clamp(min=math.log(self.tiny))

    def _broadcast_unpacked(self, y: torch.Tensor):
        # pad unpacked (*batch, n_dist) with singletons to (*batch, *[1]*extras, n_dist) so it
        # broadcasts with z = y.unsqueeze(-1)
        log_weights, conc, rate = self._unpack_params(self.params)
        n_batch = log_weights.ndim - 1
        n_extras = max(0, y.ndim - n_batch)
        target = (*log_weights.shape[:-1], *([1] * n_extras), log_weights.shape[-1])
        return log_weights.view(target), conc.view(target), rate.view(target)

    def forward(self, y: torch.Tensor):
        # used by torch.func.functional_call (substitutes self.params for natgrad)
        return self.log_prob(y)

    def log_prob(self, y: torch.Tensor):
        log_weights, conc, rate = self._broadcast_unpacked(y)
        z = y.clamp(min=self.y_min).unsqueeze(-1)
        return self._mixture_log_prob(z, log_weights, conc, rate)

    def log_prob_params(self, params: torch.Tensor, y: torch.Tensor):
        # sample-aligned pure twin of log_prob: params (..., Na) leading dims align with y (...) --
        # per-sample ((Na,), ()) under vmap or batched ((Ns, Na), (Ns,)). log_prob keeps the
        # one-paramset-many-y broadcast for the cached path.
        log_weights, conc, rate = self._unpack_params(params)
        z = y.clamp(min=self.y_min).unsqueeze(-1)
        return self._mixture_log_prob(z, log_weights, conc, rate)

    def _sample(self, log_weights, conc, rate, nsamples: int):
        # Categorical built on the fly so the module stores no D.* object
        mix = D.Categorical(logits=log_weights, validate_args=False)
        idx = mix.sample((nsamples,)).transpose(0, 1)
        conc = conc.gather(-1, idx)
        rate = rate.gather(-1, idx)
        y = torch._standard_gamma(conc) / rate
        return y.clamp(min=self.y_min)

    def sample(self, nsamples: int):
        log_weights, conc, rate = self._unpack_params(self.params)
        y = self._sample(log_weights, conc, rate, nsamples)
        return y.to(dtype=self.params.dtype, device=self.params.device)

    def power_moment(self, power: float):
        log_weights, conc, rate = self._unpack_params(self.params)
        return self._power_moment(power, log_weights.exp(), conc, rate)

    def _power_moment(
        self,
        power: float,
        weights: torch.Tensor,
        conc: torch.Tensor,
        rate: torch.Tensor,
    ):
        # https://en.wikipedia.org/wiki/Gamma_distribution#Properties
        moment = weights * rate**-power * (torch.lgamma(conc + power) - torch.lgamma(conc)).exp()
        moment = moment.sum(dim=-1)
        return moment

    def general_moment(self, g_func: callable, **kwargs):
        log_weights, conc, rate = self._unpack_params(self.params)
        return self._general_moment(g_func, log_weights.exp(), conc, rate, **kwargs)

    def _general_moment(
        self,
        g_func: callable,
        weights: torch.Tensor,
        conc: torch.Tensor,
        rate: torch.Tensor,
        arg_shape: torch.Size | None = None,
        num_laggauss: int | None = None,
    ):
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
    # kinematic transform around a GammaMixture; mass_T is θ-independent (set by particle.prepare)

    def __init__(self, generator: GammaMixture, temperature: float):
        super().__init__()
        self.generator = generator
        self.temperature = temperature
        # buffer holding the prepared mass_T for the cached path; non-persistent (shape changes after prepare)
        self.register_buffer("mass_T", torch.zeros(()), persistent=False)

    def prepare(self, params: torch.Tensor, mass_T: torch.Tensor):
        self.generator.prepare(params)
        self.mass_T = mass_T

    def _broadcast_mass_T(self, y: torch.Tensor):
        # pad mass_T to y.ndim, as in GammaMixture._broadcast_unpacked. scalar mass_T (the
        # functional_call substitution) broadcasts everywhere unchanged.
        mass_T = self.mass_T
        if mass_T.ndim == 0:
            return mass_T
        n_batch = mass_T.ndim - 1  # mass_T is (*batch, 1)
        n_extras = max(0, y.ndim - n_batch)
        return mass_T.reshape(*mass_T.shape[:-1], *([1] * n_extras))

    def forward(self, y: torch.Tensor):
        # used by torch.func.functional_call
        return self.log_prob(y)

    def log_prob(self, y: torch.Tensor):
        mass_T = self._broadcast_mass_T(y)
        y = y.clamp(min=self.generator.y_min)
        y_T = y / self.temperature
        energy_T = (y_T**2 + mass_T**2).sqrt()
        kin_T = y_T**2 / (energy_T + mass_T)
        log_prob_kin_T = self.generator.log_prob(kin_T)
        log_prob_y_T = log_prob_kin_T + y_T.log() - energy_T.log()
        return log_prob_y_T - math.log(self.temperature)

    def log_prob_params(self, params: torch.Tensor, y: torch.Tensor, mass_T: torch.Tensor):
        # explicit-args twin of log_prob, sample-aligned like GammaMixture.log_prob_params;
        # general mass form (mass_T~0 cancels numerically)
        y_T = y.clamp(min=self.generator.y_min) / self.temperature
        energy_T = (y_T**2 + mass_T**2).sqrt()
        kin_T = y_T**2 / (energy_T + mass_T)
        log_prob_kin_T = self.generator.log_prob_params(params, kin_T)
        return log_prob_kin_T + y_T.log() - energy_T.log() - math.log(self.temperature)

    def sample(self, nsamples: int):
        kin_T = self.generator.sample(nsamples)
        mass_T = self.mass_T
        if mass_T.ndim > 0:
            # mirror general_moment: pad to kin_T.ndim so (B, 1) stays (B, 1) and broadcasts with (B, Ns)
            mass_T = mass_T.reshape(*mass_T.shape, *([1] * (kin_T.ndim - mass_T.ndim)))
        y_T = (kin_T * (kin_T + 2 * mass_T)).sqrt()
        return y_T * self.temperature

    def square_moment(self):
        # power_moment returns (B,); mass_T is (B, 1) or scalar, squeeze to (B,) to match.
        mass_T = self.mass_T.squeeze(-1) if self.mass_T.ndim > 0 else self.mass_T
        return self.temperature**2 * (
            self.generator.power_moment(2) + 2 * mass_T * self.generator.power_moment(1)
        )

    def general_moment(self, g_func_y: callable, **kwargs):
        mass_T = self.mass_T

        def g_func_kin_T(kin_T):
            m = (
                mass_T.reshape(*mass_T.shape, *[1] * (kin_T.ndim - mass_T.ndim))
                if mass_T.ndim > 0
                else mass_T
            )
            y = (kin_T * (kin_T + 2 * m)).sqrt() * self.temperature
            return g_func_y(y)

        return self.generator.general_moment(g_func_kin_T, **kwargs)
