import math

import torch
import torch.distributions as D
import torch.nn.functional as F
from torch.nn import Module

from .laggauss import get_nodes_weights


class GammaMixture(Module):
    """Stateless mixture-of-Gammas density; every entry point takes the mixture `params` explicitly
    (torch.func-safe, vmappable)."""

    def __init__(
        self,
        n_dist: int = 50,
        conc_mean: float = 2,
        conc_std: float = 5,
        rate_mean: float = 1,
        rate_std: float = 1,
        num_laggauss: int = 16,
        rate_floor: float = 0.0,
        conc_floor: float = 0.0,
    ):
        super().__init__()
        self.eps = torch.finfo(torch.get_default_dtype()).eps
        self.tiny = torch.finfo(torch.get_default_dtype()).tiny ** 0.2  # away from overflow
        self.y_min = self.eps

        self.num_params = 3 * n_dist
        self.n_dist = n_dist

        assert conc_mean >= 1
        assert conc_std > 0
        assert rate_mean > 0
        assert rate_std > 0
        assert rate_floor >= 0
        assert conc_floor >= 0
        self.conc_mean = conc_mean
        self.conc_std = conc_std
        self.rate_mean = rate_mean
        self.rate_std = rate_std

        # rate_floor>0 forbids unphysically broad components (mean = conc/rate). They sit far in the
        # tail where y^2*f ~ 0 (a flat direction the y^2*f loss can't see) yet blow up moments like
        # the number density. Default 0 -> only the overflow guard, i.e. unchanged behaviour.
        self._rate_min = max(self.tiny, rate_floor * rate_mean)
        # conc_floor>0 forbids components with concentration < 1+conc_floor. Raw f(y) ~ y^(2*conc-3) as
        # y->0 (from the y^2*f<->kinetic-energy Jacobian): conc<1.5 makes f(y) DIVERGE at y->0, a blind
        # spot of the y^2*f loss (it vanishes there regardless of conc>=1) that only bites when f itself
        # is evaluated at a genuinely soft momentum -- e.g. a soft final-state leg in an n>=3-body
        # collision (2->2 kinematics never probes y->0). Default 0 -> the pre-existing conc>=1 floor,
        # unchanged behaviour.
        self._conc_min = 1.0 + conc_floor

        self.num_laggauss = num_laggauss

    def _unpack_params(self, params: torch.Tensor, max: float = 20):
        # channels 0/1/2 = logits/rate/conc; reshape (not view) for vmap-safety
        params = params.reshape(*params.shape[:-1], self.n_dist, 3)
        log_weights = F.log_softmax(params[..., 0].clamp(max=max), dim=-1)
        arg = F.softplus(self.conc_std * params[..., 2].clamp(max=max))
        concentration = 1 + arg * (self.conc_mean - 1) / math.log(2)
        concentration = concentration.clamp(min=self._conc_min)
        rate = params[..., 1].mul(self.rate_std).clamp(max=max).exp() * self.rate_mean
        rate = rate.clamp(min=self._rate_min)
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
        extra_dims: int = 0,
    ):
        # E[g] over the mixture via Laguerre-Gauss. extra_dims>0 inserts that many singleton axes
        # between the batch axis and n_dist so g_func can broadcast over an external arg-grid of that
        # rank (one moment per phase-space point); the output carries those axes.
        num_laggauss = self.num_laggauss if num_laggauss is None else num_laggauss
        lg_nodes, lg_weights = get_nodes_weights(num_laggauss, dtype=rate.dtype, device=rate.device)

        shape = (*weights.shape[:-1], *([1] * extra_dims), weights.shape[-1], 1)
        weights = weights.reshape(shape)  # broadcasts against (num_laggauss,) nodes
        conc = conc.reshape(shape)
        rate = rate.reshape(shape)
        arg = lg_nodes / rate

        g_val = g_func(arg.flatten(start_dim=-2))
        g_val = g_val.reshape(*g_val.shape[:-1], *arg.shape[-2:])

        log_kernel = (conc - 1) * lg_nodes.clamp(min=self.tiny).log() - torch.lgamma(
            conc.clamp(min=self.tiny)
        )
        term = weights * log_kernel.clamp(max=-math.log(self.tiny)).exp() * g_val
        return (lg_weights * term).sum([-1, -2])

    def reweight(self, params: torch.Tensor, b):
        """Reparametrize the mixture to the energy-reweighted density p(z)*exp(-b*z), EXACTLY up to an
        overall normalization (which the caller's number/scale pin absorbs). This is how the ansatz's
        explicit exp(-b*z) factor is "multiplied into the sum": the Gamma family is closed under an
        exponential reweighting, so component Gamma(c, r) -> Gamma(c, r+b) with its log-weight shifted
        by c*log(r/(r+b)) and conc unchanged. Because the factor lives in the returned params,
        sample(), log_prob() and the moments all see it CONSISTENTLY -- no separate physics-only factor
        to keep in sync.

        b>0 cools (down-weights kinetic energy), b<0 heats; for a physical exp(-beta*E) reweighting on
        a RelativeKineticEnergyGenerator use b = beta*T (the exp(-beta*m) constant is part of the
        absorbed normalization). Requires r+b>0 per component -- caller trust-region-guards b; floored
        at _rate_min (a component whose rate floors is reweighted only approximately, fine in the tail).

        Closure identity (verified in tests): mixture_log_prob(reweight(params,b), z) ==
        mixture_log_prob(params, z) - b*z + const, const = logsumexp(raw_logits)-logsumexp(raw_logits')
        (exponential tilting of the Gamma family, in statistics terms)."""
        _, conc, rate = self._unpack_params(params)  # natural, with the same clamps used everywhere
        new_rate = (rate + b).clamp(min=self._rate_min)
        p = params.reshape(*params.shape[:-1], self.n_dist, 3).clone()
        p[..., 1] = (
            new_rate / self.rate_mean
        ).log() / self.rate_std  # invert rate = exp(p*std)*mean
        p[..., 0] = p[..., 0] + conc * (rate / new_rate).log()  # log-weight shift c*log(r/(r+b))
        return p.reshape(params.shape)

    def _sample(self, log_weights, conc, rate, nsamples: int):
        mix = D.Categorical(logits=log_weights, validate_args=False)
        idx = mix.sample((nsamples,)).transpose(0, 1)
        conc = conc.gather(-1, idx)
        rate = rate.gather(-1, idx)
        y = torch._standard_gamma(conc) / rate
        return y.clamp(min=self.y_min)

    def _align_unpacked(self, params: torch.Tensor, y: torch.Tensor):
        # pad params with singletons (extras = y's trailing axes beyond the param batch) so they
        # broadcast with z = y.unsqueeze(-1)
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

    def general_moment(
        self, params: torch.Tensor, g_func: callable, num_laggauss=None, extra_dims=0
    ):
        log_weights, conc, rate = self._unpack_params(params)
        return self._general_moment(g_func, log_weights.exp(), conc, rate, num_laggauss, extra_dims)


def z_to_unit(z: torch.Tensor):
    # z=(E-m)/T>=0 -> unit cube: u = 1-exp(-z); log|du/dz| = -z. State-independent reference transform
    # (MadNIS flow base). u clamped open (0,1) for the RQ-spline; the log-det stays exact.
    eps = torch.finfo(z.dtype).eps
    return (-torch.expm1(-z)).clamp(min=eps, max=1 - eps), -z


def z_from_unit(u: torch.Tensor):
    # inverse of z_to_unit: z = -log1p(-u); log|dz/du| = z
    eps = torch.finfo(u.dtype).eps
    z = -torch.log1p(-u.clamp(min=eps, max=1 - eps))
    return z, z


# ---- dynamic per-control-point unit-cube maps: b/k are broadcastable tensors set per control point
# by prepare(); the particle picks the pair.


def z_to_unit_scaled(z: torch.Tensor, b: torch.Tensor):
    # M1: u = 1-exp(-b*z); log|du/dz| = log(b) - b*z. b = 1/E[z] matches an exponential's mean.
    eps = torch.finfo(z.dtype).eps
    bz = b * z
    return (-torch.expm1(-bz)).clamp(min=eps, max=1 - eps), b.log() - bz


def z_from_unit_scaled(u: torch.Tensor, b: torch.Tensor):
    # inverse of z_to_unit_scaled
    eps = torch.finfo(u.dtype).eps
    bz = -torch.log1p(-u.clamp(min=eps, max=1 - eps))
    return bz / b, bz - b.log()


def z_to_unit_weibull(z: torch.Tensor, b: torch.Tensor, k: torch.Tensor, max_exp: float = 700.0):
    # M2: u = 1-exp(-(b*z)^k); log|du/dz| = log(k) + k*log(b) + (k-1)*log(z) - (b*z)^k.
    # (b*z)^k in log-space (clamped) to stay finite for large k*log(b*z).
    eps = torch.finfo(z.dtype).eps
    tiny = torch.finfo(z.dtype).tiny ** 0.2
    log_bz = (b * z).clamp(min=tiny).log()
    x = (k * log_bz).clamp(max=max_exp).exp()
    u = (-torch.expm1(-x)).clamp(min=eps, max=1 - eps)
    log_det = k.log() + k * b.log() + (k - 1) * z.clamp(min=tiny).log() - x
    return u, log_det


def solve_weibull_k(
    cv2: torch.Tensor, iters: int = 8, k_min: float = 0.2, k_max: float = 20.0
) -> torch.Tensor:
    # k matching Weibull(k)'s CV^2 = Gamma(1+2/k)/Gamma(1+1/k)^2 - 1 to cv2 (monotone decreasing in k).
    # Newton in the log-domain: log(Gamma(1+2/k)/Gamma(1+1/k)^2) = log1p(cv2). k=1 (CV=1) init.
    log_ratio_target = torch.log1p(cv2.clamp(min=0))
    k = torch.ones_like(cv2)
    for _ in range(iters):
        inv_k = 1.0 / k
        f = torch.lgamma(1 + 2 * inv_k) - 2 * torch.lgamma(1 + inv_k) - log_ratio_target
        fprime = (2 / k**2) * (torch.digamma(1 + inv_k) - torch.digamma(1 + 2 * inv_k))
        k = (k - f / fprime.clamp(max=-1e-8)).clamp(min=k_min, max=k_max)
    return k


def z_from_unit_weibull(u: torch.Tensor, b: torch.Tensor, k: torch.Tensor):
    # inverse of z_to_unit_weibull: x = (b*z)^k = -log1p(-u) -> z = x^(1/k)/b
    eps = torch.finfo(u.dtype).eps
    tiny = torch.finfo(u.dtype).tiny ** 0.2
    x = -torch.log1p(-u.clamp(min=eps, max=1 - eps))
    z = (x.clamp(min=tiny).log() / k).exp() / b
    log_det = k.log() + k * b.log() + (k - 1) * z.clamp(min=tiny).log() - x
    return z, -log_det


class RelativeKineticEnergyGenerator(Module):
    """Stateless kinematic transform (y <-> relative kinetic energy) wrapping a GammaMixture.
    mass_T = m/T is passed explicitly by the caller."""

    def __init__(self, generator: GammaMixture, temperature: float):
        super().__init__()
        self.generator = generator
        self.temperature = temperature

    def _kin_from_y_T(self, y_T: torch.Tensor, mass_T: torch.Tensor):
        # kin_T plus the log-jacobian of the y-space density (incl. the y_T = y/T rescale)
        energy_T = (y_T**2 + mass_T**2).sqrt()
        kin_T = y_T**2 / (energy_T + mass_T)
        log_jac = y_T.log() - energy_T.log() - math.log(self.temperature)
        return kin_T, log_jac

    def _y_from_kin_T(self, kin_T: torch.Tensor, mass_T: torch.Tensor):
        return (kin_T * (kin_T + 2 * mass_T)).sqrt() * self.temperature

    @staticmethod
    def _align_mass_T(mass_T: torch.Tensor, ref: torch.Tensor):
        # scalar passes through; batched (B, 1) -> (B, 1, ..., 1) to broadcast with ref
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
        self,
        params: torch.Tensor,
        g_func_y: callable,
        mass_T: torch.Tensor,
        num_laggauss=None,
        extra_dims=0,
    ):
        # align mass_T against kin_T's extra_dims arg-grid axes
        if mass_T.ndim:
            mass_T = mass_T.reshape(mass_T.shape[0], *([1] * extra_dims), 1)

        def g_func_kin_T(kin_T):
            return g_func_y(self._y_from_kin_T(kin_T, mass_T))

        return self.generator.general_moment(
            params, g_func_kin_T, num_laggauss, extra_dims=extra_dims
        )

    def sample(self, params: torch.Tensor, mass_T: torch.Tensor, nsamples: int):
        kin_T = self.generator.sample(params, nsamples)
        return self._y_from_kin_T(kin_T, self._align_mass_T(mass_T, kin_T))

    def reweight(self, params: torch.Tensor, b):
        # exp(-beta*E) reweighting as an exact mixture reparametrization in kin/T space (z=kin_T=(E-m)/T),
        # so exp(-beta*E) = exp(-beta*m)*exp(-(beta*T)*z); b = beta*T. See GammaMixture.reweight.
        return self.generator.reweight(params, b)

    def square_moment(self, params: torch.Tensor, mass_T: torch.Tensor):
        m1 = self.generator.power_moment(params, 1)
        m2 = self.generator.power_moment(params, 2)
        return self.temperature**2 * (m2 + 2 * mass_T.squeeze(-1) * m1)
