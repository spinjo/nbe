import math

import torch
import torch.distributions as D
import torch.nn.functional as F
from torch.nn import Module

from .laggauss import get_nodes_weights


def _pad_like(t: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    # broadcast (B,) state against ref's trailing axes: (B,) -> (B, 1, ..., 1)
    return t.reshape(t.shape[0], *([1] * (ref.ndim - 1)))


class GammaMixture(Module):
    """Stateless mixture-of-Gammas density. Every entry point takes the mixture `params` explicitly
    (torch.func-safe, vmappable); the caller (LearnedParticle) owns the prepared params. The module
    only holds construction-time config (n_dist, reparam constants) -- no buffers, no prepare()."""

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

    def _general_moment(
        self,
        g_func: callable,
        weights: torch.Tensor,
        conc: torch.Tensor,
        rate: torch.Tensor,
        num_laggauss: int | None = None,
    ):
        # E[g] over the mixture via Laguerre-Gauss; unpacked params are (..., n_dist) -- batched
        # (B, n_dist) and per-sample (n_dist,) under vmap both work
        num_laggauss = self.num_laggauss if num_laggauss is None else num_laggauss
        lg_nodes, lg_weights = get_nodes_weights(num_laggauss, dtype=rate.dtype, device=rate.device)

        weights = weights.unsqueeze(-1)  # (..., n_dist, 1) against (num_laggauss,) nodes
        conc = conc.unsqueeze(-1)
        rate = rate.unsqueeze(-1)
        arg = lg_nodes / rate  # (..., n_dist, num_laggauss)

        g_val = g_func(arg.flatten(start_dim=-2))
        g_val = g_val.reshape(*g_val.shape[:-1], *arg.shape[-2:])

        log_kernel = (conc - 1) * lg_nodes.clamp(min=self.tiny).log() - torch.lgamma(
            conc.clamp(min=self.tiny)
        )
        term = weights * log_kernel.clamp(max=-math.log(self.tiny)).exp() * g_val
        return (lg_weights * term).sum([-1, -2])

    def _sample(self, log_weights, conc, rate, nsamples: int):
        # Categorical built on the fly so the module stores no D.* object
        mix = D.Categorical(logits=log_weights, validate_args=False)
        idx = mix.sample((nsamples,)).transpose(0, 1)
        conc = conc.gather(-1, idx)
        rate = rate.gather(-1, idx)
        y = torch._standard_gamma(conc) / rate
        return y.clamp(min=self.y_min)

    def _align_unpacked(self, params: torch.Tensor, y: torch.Tensor):
        # unpack params (*batch, Na) and pad (*batch, n_dist) with singletons to
        # (*batch, *[1]*extras, n_dist) so it broadcasts with z = y.unsqueeze(-1). extras = y's
        # trailing axes beyond the param batch -- the one-paramset-many-y layout; under vmap both
        # ndims are unbatched so extras=0 (per-sample alignment).
        log_weights, conc, rate = self._unpack_params(params)
        n_batch = log_weights.ndim - 1
        n_extras = max(0, y.ndim - n_batch)
        target = (*log_weights.shape[:-1], *([1] * n_extras), log_weights.shape[-1])
        return log_weights.view(target), conc.view(target), rate.view(target)

    def log_prob(self, params: torch.Tensor, y: torch.Tensor):
        log_weights, conc, rate = self._align_unpacked(params, y)
        z = y.clamp(min=self.y_min).unsqueeze(-1)
        return self._mixture_log_prob(z, log_weights, conc, rate)

    def sample(self, params: torch.Tensor, nsamples: int):
        log_weights, conc, rate = self._unpack_params(params)
        y = self._sample(log_weights, conc, rate, nsamples)
        return y.to(dtype=params.dtype, device=params.device)

    def power_moment(self, params: torch.Tensor, power: float):
        log_weights, conc, rate = self._unpack_params(params)
        return self._power_moment(power, log_weights.exp(), conc, rate)

    def general_moment(self, params: torch.Tensor, g_func: callable, num_laggauss=None):
        log_weights, conc, rate = self._unpack_params(params)
        return self._general_moment(g_func, log_weights.exp(), conc, rate, num_laggauss)


class RelativeKineticEnergyGenerator(Module):
    """Stateless kinematic transform (y <-> relative kinetic energy) wrapping a GammaMixture.
    mass_T = m/T is passed explicitly by the caller (theta-independent). Holds only the inner
    generator and the (constant) temperature -- no prepared state."""

    def __init__(self, generator: GammaMixture, temperature: float):
        super().__init__()
        self.generator = generator
        self.temperature = temperature

    def _kin_from_y_T(self, y_T: torch.Tensor, mass_T: torch.Tensor):
        # kin_T plus the log-jacobian of the y-space density (includes the y_T = y/T rescale)
        energy_T = (y_T**2 + mass_T**2).sqrt()
        kin_T = y_T**2 / (energy_T + mass_T)
        log_jac = y_T.log() - energy_T.log() - math.log(self.temperature)
        return kin_T, log_jac

    def _y_from_kin_T(self, kin_T: torch.Tensor, mass_T: torch.Tensor):
        return (kin_T * (kin_T + 2 * mass_T)).sqrt() * self.temperature

    @staticmethod
    def _align_mass_T(mass_T: torch.Tensor, ref: torch.Tensor):
        # per-sample scalar passes through; batched (B, 1) -> (B, 1, ..., 1) to broadcast with ref
        if mass_T.ndim == 0:
            return mass_T
        return mass_T.reshape(mass_T.shape[0], *([1] * (ref.ndim - 1)))

    def log_prob(self, params: torch.Tensor, y: torch.Tensor, mass_T: torch.Tensor):
        mass_T = self._align_mass_T(mass_T, y)
        kin_T, log_jac = self._kin_from_y_T(
            y.clamp(min=self.generator.y_min) / self.temperature, mass_T
        )
        return self.generator.log_prob(params, kin_T) + log_jac

    def general_moment(
        self, params: torch.Tensor, g_func_y: callable, mass_T: torch.Tensor, num_laggauss=None
    ):
        def g_func_kin_T(kin_T):
            return g_func_y(self._y_from_kin_T(kin_T, mass_T))

        return self.generator.general_moment(params, g_func_kin_T, num_laggauss)

    def sample(self, params: torch.Tensor, mass_T: torch.Tensor, nsamples: int):
        kin_T = self.generator.sample(params, nsamples)
        return self._y_from_kin_T(kin_T, self._align_mass_T(mass_T, kin_T))

    def square_moment(self, params: torch.Tensor, mass_T: torch.Tensor):
        m1 = self.generator.power_moment(params, 1)
        m2 = self.generator.power_moment(params, 2)
        return self.temperature**2 * (m2 + 2 * mass_T.squeeze(-1) * m1)
