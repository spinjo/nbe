import math

import torch
import torch.distributions as D
import torch.nn.functional as F

from .quadrature import get_nodes_weights, resolve_use_hermgauss

torch._dynamo.config.recompile_limit = 32


def standard_gamma(conc: torch.Tensor):
    return torch._standard_gamma(conc)


def gamma_log_norm(conc: torch.Tensor, rate: torch.Tensor):
    return conc * rate.log() - torch.lgamma(conc)


def gamma_log_prob(z: torch.Tensor, conc: torch.Tensor, rate: torch.Tensor):
    return gamma_log_norm(conc, rate) + (conc - 1) * z.log() - rate * z


@torch.compile(options={"triton.persistent_reductions": False, "coordinate_descent_tuning": True})
def _mixture_log_prob(z, log_norm, conc, rate, z_min: float, log_tiny: float):
    z = z.clamp(min=z_min).unsqueeze(-1)
    comp = log_norm + (conc - 1) * z.log() - rate * z  # <= ~MAX_RAW, so no max-shift
    return comp.exp().sum(dim=-1).log().clamp(min=log_tiny)


def pad_like(t, ref):
    # (R,) -> (R, 1, ..., 1) to broadcast against ref's trailing axes
    return t.reshape(t.shape[0], *([1] * (ref.ndim - 1)))


def align_row_params(log_weights, conc, rate, ref):
    """Pad (..., n_dist) params with singletons for ref's trailing axes beyond the param batch, so
    the row axis lines up under ref.unsqueeze(-1) instead of colliding with a sample axis."""
    n_extras = max(0, ref.ndim - (log_weights.ndim - 1))
    if n_extras == 0:
        return log_weights, conc, rate
    shape = (*log_weights.shape[:-1], *([1] * n_extras), log_weights.shape[-1])
    return tuple(t.reshape(shape) for t in (log_weights, conc, rate))


class GammaMixture:
    """Stateless mixture-of-Gammas density; params are passed explicitly to every entry point,
    all of which are vmappable except the samplers."""

    # flat parameter layout: (n_dist, CHANNELS), channel 0 = logit, 1 = rate, 2 = concentration
    CHANNELS = 3
    MAX_RAW = 20.0  # ceiling on a raw channel about to be exp()'d

    def __init__(
        self,
        n_dist: int = 50,
        conc_mean: float = 2,
        conc_std: float = 5,
        rate_mean: float = 1,
        rate_std: float = 1,
        num_quad: int = 16,
        quadrature: str = "adaptive",
        mT_crit: float = 0.1,
        rate_floor: float = 0.0,
        conc_floor: float = 0.0,
        rate_ceil: float = 0.0,
        conc_ceil: float = 0.0,
    ):
        finfo = torch.finfo(torch.get_default_dtype())
        self._log_tiny = math.log(finfo.tiny**0.2)  # density floor, softened away from underflow
        # the overflow limit, not -log(tiny), which would clip legitimate Gamma kernels
        self._exp_max = math.log(finfo.max) - 10.0
        self.z_min = finfo.eps

        self.num_params = self.CHANNELS * n_dist
        self.n_dist = n_dist

        # conc_mean == 1 makes concentration constant: a null Jacobian block
        assert conc_mean > 1, f"conc_mean must exceed 1, got {conc_mean}"
        self.conc_mean = conc_mean
        self.conc_std = conc_std
        self.rate_mean = rate_mean
        self.rate_std = rate_std

        self._rate_min = max(finfo.tiny, rate_floor * rate_mean)
        self._conc_min = 1.0 + conc_floor
        self._rate_max = rate_ceil * rate_mean if rate_ceil > 0 else math.inf
        self._conc_max = 1.0 + conc_ceil if conc_ceil > 0 else math.inf

        self.num_quad = num_quad
        self.quadrature = quadrature
        self.mT_crit = mT_crit

    def use_hermgauss(self, mass_T):
        return resolve_use_hermgauss(self.quadrature, mass_T=mass_T, mT_crit=self.mT_crit)

    def _channels(self, params: torch.Tensor):
        # reshape, not view, for vmap-safety
        return params.reshape(*params.shape[:-1], self.n_dist, self.CHANNELS)

    def _raw_logits(self, params: torch.Tensor):
        # the one source of the clamped logits, so weights and log_norm agree on where it bites
        return self._channels(params)[..., 0].clamp(max=self.MAX_RAW)

    @torch.compile
    def _unpack_params(self, params: torch.Tensor):
        log_weights = F.log_softmax(self._raw_logits(params), dim=-1)
        channels = self._channels(params)
        # conc clamps before the scale, so conc_ceil binds instead of sitting behind the raw clamp
        arg = F.softplus(self.conc_std * channels[..., 2].clamp(max=self.MAX_RAW))
        concentration = 1 + arg * (self.conc_mean - 1) / math.log(2)
        concentration = concentration.clamp(min=self._conc_min, max=self._conc_max)
        rate = channels[..., 1].mul(self.rate_std).clamp(max=self.MAX_RAW).exp() * self.rate_mean
        rate = rate.clamp(min=self._rate_min, max=self._rate_max)
        return log_weights, concentration, rate

    def log_norm(self, params: torch.Tensor):
        return torch.logsumexp(self._raw_logits(params), dim=-1)

    def shift_log_norm(self, params: torch.Tensor, delta):
        # log_norm moves by exactly delta, weights unchanged, unless a logit hits MAX_RAW
        p = self._channels(params).clone()
        p[..., 0] += delta
        return p.reshape(params.shape)

    def _log_prob_comp(self, params: torch.Tensor, z: torch.Tensor):
        log_weights, conc, rate = align_row_params(*self._unpack_params(params), z)
        return log_weights + gamma_log_prob(z.clamp(min=self.z_min).unsqueeze(-1), conc, rate)

    def log_prob(self, params: torch.Tensor, z: torch.Tensor):
        log_weights, conc, rate = align_row_params(*self._unpack_params(params), z)
        log_norm = log_weights + gamma_log_norm(conc, rate)
        return _mixture_log_prob(z, log_norm, conc, rate, self.z_min, self._log_tiny)

    def log_prob_components(self, params: torch.Tensor, z: torch.Tensor):
        """Additive terms of log_prob: (..., n_dist), logsumexp over the last axis == log_prob."""
        comp = self._log_prob_comp(params, z)
        # lift the whole set so log_prob's floor is reproduced additively, not by clipping a term
        total = torch.logsumexp(comp, dim=-1, keepdim=True)
        return comp + (total.clamp(min=self._log_tiny) - total)

    def _sample(self, log_weights, conc, rate, nsamples: int):
        mix = D.Categorical(logits=log_weights, validate_args=False)
        # movedim, not transpose(0, 1): the draw axis goes last for any batch rank
        idx = mix.sample((nsamples,)).movedim(0, -1)
        z = standard_gamma(conc.gather(-1, idx)) / rate.gather(-1, idx)
        return z.clamp(min=self.z_min)

    def sample(self, params: torch.Tensor, nsamples: int):
        return self._sample(*self._unpack_params(params), nsamples)

    def power_moment(self, params: torch.Tensor, power: float):
        log_weights, conc, rate = self._unpack_params(params)
        weights = log_weights.exp() * rate**-power
        return (weights * (torch.lgamma(conc + power) - torch.lgamma(conc)).exp()).sum(dim=-1)

    def general_moment(self, params: torch.Tensor, g_func: callable, use_hermgauss):
        """E[g] over the mixture by Gauss quadrature; use_hermgauss is a bool or a per-batch-row
        bool Tensor selecting the rule."""
        log_weights, conc, rate = self._unpack_params(params)
        # a trailing singleton to broadcast against the (num_quad,) nodes
        weights, conc, rate = (t.unsqueeze(-1) for t in (log_weights.exp(), conc, rate))

        def _quad(uh: bool):
            lg_nodes, lg_weights = get_nodes_weights(
                self.num_quad, dtype=rate.dtype, device=rate.device, use_hermgauss=uh
            )
            arg = lg_nodes / rate
            # flattened so a caller's (B, 1) mass_T still broadcasts against the node grid
            g_val = g_func(arg.flatten(start_dim=-2))
            g_val = g_val.reshape(*g_val.shape[:-1], *arg.shape[-2:])
            log_kernel = (conc - 1) * lg_nodes.log() - torch.lgamma(conc)
            term = weights * log_kernel.clamp(max=self._exp_max).exp() * g_val
            return (lg_weights * term).sum([-1, -2])

        # torch.where over both rules keeps a per-row bool mask vmap- and grad-safe
        if torch.is_tensor(use_hermgauss):
            return torch.where(use_hermgauss.to(torch.bool), _quad(True), _quad(False))
        return _quad(bool(use_hermgauss))


def z_to_unit(z: torch.Tensor, b: torch.Tensor):
    # u is clamped open for the RQ-spline, the log-det deliberately is not
    eps = torch.finfo(z.dtype).eps
    bz = b * z
    return (-torch.expm1(-bz)).clamp(min=eps, max=1 - eps), b.log() - bz


def z_from_unit(u: torch.Tensor, b: torch.Tensor):
    eps = torch.finfo(u.dtype).eps
    bz = -torch.log1p(-u.clamp(min=eps, max=1 - eps))
    return bz / b, bz - b.log()


def align_mass_T(mass_T: torch.Tensor, ndim: int = 2):
    # scalar passes through; batched (B,) or (B, 1) -> (B, 1, ..., 1) of rank ndim
    if mass_T.ndim == 0:
        return mass_T
    return mass_T.reshape(mass_T.shape[0], *([1] * (ndim - 1)))


class RelativeKineticEnergyGenerator:
    """Stateless y <-> relative-kinetic-energy transform wrapping a GammaMixture."""

    def __init__(self, mixture: GammaMixture, temperature: float):
        self.mixture = mixture
        self.temperature = temperature

    def _y_from_kin_T(self, kin_T: torch.Tensor, mass_T: torch.Tensor):
        return (kin_T * (kin_T + 2 * mass_T)).sqrt() * self.temperature

    @torch.compile
    def _kin_from_y(self, y: torch.Tensor, mass_T: torch.Tensor):
        # kin_T plus the log-jacobian of the y-space density, including the y_T = y/T rescale
        y_T = y.clamp(min=self.mixture.z_min) / self.temperature
        mass_T = align_mass_T(mass_T, y.ndim)
        energy_T = (y_T**2 + mass_T**2).sqrt()
        kin_T = y_T**2 / (energy_T + mass_T)
        return kin_T, y_T.log() - energy_T.log() - math.log(self.temperature)

    def log_prob(self, params: torch.Tensor, y: torch.Tensor, mass_T: torch.Tensor):
        kin_T, log_jac = self._kin_from_y(y, mass_T)
        return self.mixture.log_prob(params, kin_T) + log_jac

    def log_prob_components(self, params: torch.Tensor, y: torch.Tensor, mass_T: torch.Tensor):
        kin_T, log_jac = self._kin_from_y(y, mass_T)
        return self.mixture.log_prob_components(params, kin_T) + log_jac.unsqueeze(-1)

    def general_moment(
        self, params: torch.Tensor, g_func_y: callable, mass_T: torch.Tensor, use_hermgauss
    ):
        mass_T = align_mass_T(mass_T)
        return self.mixture.general_moment(
            params, lambda kin_T: g_func_y(self._y_from_kin_T(kin_T, mass_T)), use_hermgauss
        )

    def sample(self, params: torch.Tensor, mass_T: torch.Tensor, nsamples: int):
        kin_T = self.mixture.sample(params, nsamples)
        return self._y_from_kin_T(kin_T, align_mass_T(mass_T, kin_T.ndim))

    def tilt_energy(self, params: torch.Tensor, mass_T: torch.Tensor, power: int):
        """Expanded mixture tables for the E^power reweighting: with E = m_eff + T*z affine in
        z=kin_T, E^power*mixture is exactly a (power+1)*n_dist mixture.
        Returns (normalized log_weights, conc, rate, log<E^power>)."""
        log_weights, conc, rate = self.mixture._unpack_params(params)
        T = self.temperature
        m_eff = align_mass_T(mass_T).to(rate) * T
        coeffs = [math.comb(power, k) * m_eff ** (power - k) * T**k for k in range(power + 1)]
        log_rate, lgamma_c = rate.log(), torch.lgamma(conc)
        # log(a_k) = -inf for a massless m_eff -> that branch gets weight 0, correct
        logw = torch.cat(
            [
                log_weights + a.log() + (torch.lgamma(conc + k) - lgamma_c) - k * log_rate
                for k, a in enumerate(coeffs)
            ],
            dim=-1,
        )
        conc = torch.cat([conc + k for k in range(power + 1)], dim=-1)
        rate = torch.cat([rate] * (power + 1), dim=-1)
        log_norm = torch.logsumexp(logw, dim=-1, keepdim=True)
        return logw - log_norm, conc, rate, log_norm.squeeze(-1)

    def square_moment(self, params: torch.Tensor, mass_T: torch.Tensor):
        """E[y^2] via y^2 = T^2*z*(z + 2*mass_T); boson convention, a fermion's Pauli correction is
        the caller's."""
        m1 = self.mixture.power_moment(params, 1)
        m2 = self.mixture.power_moment(params, 2)
        return self.temperature**2 * (m2 + 2 * align_mass_T(mass_T, m1.ndim) * m1)
