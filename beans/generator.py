import math

import torch
import torch.distributions as D
import torch.nn.functional as F
from torch.nn import Module

from .quadrature import QUADRATURES, get_nodes_weights, resolve_use_hermgauss


def standard_gamma(conc: torch.Tensor):
    # Gamma(conc, rate=1); the private torch entry point avoids building a D.Gamma per draw
    return torch._standard_gamma(conc)


class GammaMixture(Module):
    """Stateless mixture-of-Gammas density; every entry point takes the mixture `params` explicitly
    and is torch.func-safe (vmappable) except `_sample`, whose Categorical draw is not."""

    # flat parameter layout: (n_dist, CHANNELS) with channel 0 = logit, 1 = rate, 2 = concentration.
    # Anything indexing the flat buffer by hand must stride by CHANNELS off LOGIT_CHANNEL.
    CHANNELS = 3
    LOGIT_CHANNEL = 0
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
        super().__init__()
        finfo = torch.finfo(torch.get_default_dtype())
        self.tiny = finfo.tiny**0.2  # log-density / node floor, softened away from underflow
        self._log_tiny = math.log(self.tiny)
        # cap on an exponent about to be exp()'d, from the OVERFLOW limit -- -log(self.tiny) is six
        # orders below it in float32 and would clip legitimate Gamma kernels there
        self._exp_max = math.log(finfo.max) - 10.0
        self.z_min = finfo.eps

        self.num_params = self.CHANNELS * n_dist
        self.n_dist = n_dist

        # conc_mean == 1 makes concentration = 1 + softplus(.)*0 constant, i.e. a null Jacobian block
        assert conc_mean > 1, f"conc_mean must exceed 1, got {conc_mean}"
        assert conc_std > 0
        assert rate_mean > 0
        assert rate_std > 0
        assert rate_floor >= 0
        assert conc_floor >= 0
        assert rate_ceil >= 0
        assert conc_ceil >= 0
        self.conc_mean = conc_mean
        self.conc_std = conc_std
        self.rate_mean = rate_mean
        self.rate_std = rate_std

        # TRAP: the rate_* knobs are RELATIVE TO rate_mean (multiplicative), the conc_* knobs are an
        # OFFSET FROM 1 (additive). Same-looking config keys, deliberately different meanings, because
        # rate is a scale and concentration is a shape with a hard floor at 1. All default to 0 = off.
        # rate_floor forbids unphysically broad components (mean = conc/rate): they sit far in the tail
        # where y^2*f ~ 0 (invisible to the loss) yet blow up moments like the number density.
        # conc_floor forbids conc < 1+conc_floor: raw f(y) ~ y^(2*conc-3) as y->0 non-relativistically,
        # so conc<1.5 diverges there (massless: f ~ y^(conc-3), threshold conc<3).
        # rate_ceil/conc_ceil keep every component resolvable (one near overflow has a dead Jacobian).
        self._rate_min = max(finfo.tiny, rate_floor * rate_mean)
        self._conc_min = 1.0 + conc_floor
        self._rate_max = rate_ceil * rate_mean if rate_ceil > 0 else math.inf
        self._conc_max = 1.0 + conc_ceil if conc_ceil > 0 else math.inf

        self.num_quad = num_quad
        # general_moment quadrature (power_moment is closed-form, unaffected): "laggauss" is exact for
        # the Gamma kernel; "hermgauss" resolves a sqrt(zeta) factor spectrally (for massive species);
        # "adaptive" picks per-element by mass/T vs mT_crit (only the kinematic wrapper knows the mass).
        assert quadrature in QUADRATURES, f"quadrature={quadrature!r} not in {QUADRATURES}"
        self.quadrature = quadrature
        self.mT_crit = mT_crit

    def _channels(self, params: torch.Tensor):
        # flat buffer -> (..., n_dist, CHANNELS); reshape (not view) for vmap-safety
        return params.reshape(*params.shape[:-1], self.n_dist, self.CHANNELS)

    def _raw_logits(self, params: torch.Tensor):
        # the one source of the clamped logits, so the normalized weights and log_norm/shift_log_norm
        # can never diverge on where the clamp bites
        return self._channels(params)[..., 0].clamp(max=self.MAX_RAW)

    def _unpack_params(self, params: torch.Tensor):
        # channels 0/1/2 = logits/rate/conc
        log_weights = F.log_softmax(self._raw_logits(params), dim=-1)
        params = self._channels(params)
        # conc clamps PRE-scale: the overflow ceiling is then 1 + softplus(conc_std*MAX_RAW)*
        # (conc_mean-1)/log(2) (~145 at the shipped 5/20/2), leaving conc_ceil binding rather than inert
        arg = F.softplus(self.conc_std * params[..., 2].clamp(max=self.MAX_RAW))
        concentration = 1 + arg * (self.conc_mean - 1) / math.log(2)
        concentration = concentration.clamp(min=self._conc_min, max=self._conc_max)
        rate = params[..., 1].mul(self.rate_std).clamp(max=self.MAX_RAW).exp() * self.rate_mean
        rate = rate.clamp(min=self._rate_min, max=self._rate_max)
        return log_weights, concentration, rate

    def log_norm(self, params: torch.Tensor):
        # un-normalized log-total of the mixture; shift_log_norm moves it by exactly delta
        return torch.logsumexp(self._raw_logits(params), dim=-1)

    def shift_log_norm(self, params: torch.Tensor, delta):
        # Uniform logit shift: softmax-invariant on the normalized weights, but moves log_norm by
        # exactly delta -- a scale knob for a caller whose scale parameter IS log_norm (particle.corr).
        # TRAP: a logit saturating _raw_logits' clamp breaks that exactness; detecting it costs a host
        # sync, so it is left to the clamp.
        p = self._channels(params).clone()
        p[..., self.LOGIT_CHANNEL] = p[..., self.LOGIT_CHANNEL] + delta
        return p.reshape(params.shape)

    @staticmethod
    def _gamma_log_prob(z: torch.Tensor, conc: torch.Tensor, rate: torch.Tensor):
        # written out to stay torch.func-pure (no D.*)
        return conc * rate.log() - torch.lgamma(conc) + (conc - 1) * z.log() - rate * z

    def _log_prob_comp(self, params: torch.Tensor, z: torch.Tensor):
        # per-component log-densities, (..., n_dist). params are padded with singletons (extras =
        # z's trailing axes beyond the param batch) so they broadcast against z.unsqueeze(-1).
        log_weights, conc, rate = self._unpack_params(params)
        n_extras = max(0, z.ndim - (log_weights.ndim - 1))
        target = (*log_weights.shape[:-1], *([1] * n_extras), log_weights.shape[-1])
        log_weights, conc, rate = (t.reshape(target) for t in (log_weights, conc, rate))
        return log_weights + self._gamma_log_prob(z.clamp(min=self.z_min).unsqueeze(-1), conc, rate)

    def log_prob(self, params: torch.Tensor, z: torch.Tensor):
        return torch.logsumexp(self._log_prob_comp(params, z), dim=-1).clamp(min=self._log_tiny)

    def log_prob_components(self, params: torch.Tensor, z: torch.Tensor):
        """Additive terms of log_prob: (..., n_dist). logsumexp over the last axis == log_prob,
        including its log(tiny) floor -- without it the two disagree in the far tail."""
        comp = self._log_prob_comp(params, z)
        # lift the whole set by the deficit so the floor is reproduced additively, not by clipping one
        # component: logsumexp(comp + d) == logsumexp(comp) + d
        total = torch.logsumexp(comp, dim=-1, keepdim=True)
        return comp + (total.clamp(min=self._log_tiny) - total)

    def _sample(self, log_weights, conc, rate, nsamples: int):
        mix = D.Categorical(logits=log_weights, validate_args=False)
        # movedim, not transpose(0, 1): the draw axis goes last for ANY batch rank
        idx = mix.sample((nsamples,)).movedim(0, -1)
        z = standard_gamma(conc.gather(-1, idx)) / rate.gather(-1, idx)
        return z.clamp(min=self.z_min)

    def sample(self, params: torch.Tensor, nsamples: int):
        z = self._sample(*self._unpack_params(params), nsamples)
        return z.to(dtype=params.dtype, device=params.device)

    # the _-prefixed moments take EXPLICIT component tables, so parked/signed_particle can pass
    # SIGNED weights (the moment is linear in them, and _unpack_params can never produce those)
    @staticmethod
    def _power_moment(power: float, weights: torch.Tensor, conc: torch.Tensor, rate: torch.Tensor):
        # https://en.wikipedia.org/wiki/Gamma_distribution#Properties
        moment = weights * rate**-power * (torch.lgamma(conc + power) - torch.lgamma(conc)).exp()
        return moment.sum(dim=-1)

    def power_moment(self, params: torch.Tensor, power: float):
        log_weights, conc, rate = self._unpack_params(params)
        return self._power_moment(power, log_weights.exp(), conc, rate)

    def _general_moment(
        self,
        g_func: callable,
        weights: torch.Tensor,
        conc: torch.Tensor,
        rate: torch.Tensor,
        num_quad: int | None = None,
        extra_dims: int = 0,
        use_hermgauss=False,
    ):
        """E[g] over the mixture by Gauss quadrature. extra_dims>0 inserts that many singleton axes
        between the batch axis and n_dist so g_func can broadcast over an external arg-grid of that
        rank (one moment per phase-space point); the output carries those axes. use_hermgauss
        (bool | per-batch-row bool Tensor) selects the rule."""
        num_quad = self.num_quad if num_quad is None else num_quad

        shape = (*weights.shape[:-1], *([1] * extra_dims), weights.shape[-1], 1)
        weights = weights.reshape(shape)  # broadcasts against (num_quad,) nodes
        conc = conc.reshape(shape)
        rate = rate.reshape(shape)

        def _quad(uh: bool):
            lg_nodes, lg_weights = get_nodes_weights(
                num_quad, dtype=rate.dtype, device=rate.device, use_hermgauss=uh
            )
            arg = lg_nodes / rate
            g_val = g_func(arg.flatten(start_dim=-2))
            g_val = g_val.reshape(*g_val.shape[:-1], *arg.shape[-2:])
            # Both rules integrate INT e^{-zeta} f dzeta ~ sum w f (same convention), so the Gamma base
            # kernel zeta^{conc-1} is identical -- the hermite nodes only differ in WHERE they sit
            # (chosen so a sqrt(zeta) integrand factor is resolved spectrally; a massive species' y-map
            # supplies it, a massless one does not -> quadrature.resolve_use_hermgauss).
            # conc >= 1 by construction, so lgamma needs no guard; only the node can reach 0
            log_kernel = (conc - 1) * lg_nodes.clamp(min=self.tiny).log() - torch.lgamma(conc)
            term = weights * log_kernel.clamp(max=self._exp_max).exp() * g_val
            return (lg_weights * term).sum([-1, -2])

        # A bool tensor is a per-batch-element rule (different particle masses in one batch): compute
        # both and select. torch.where keeps it vmap/grad-safe (no data-dependent control flow); the
        # doubled cost is g_func over the whole node grid.
        if torch.is_tensor(use_hermgauss):
            # trailing singletons align the batch-axis mask against the (batch..., *extra) moment;
            # a tuple arg keeps reshape valid for a 0-dim (vmap-traced, uniform-mass) mask too.
            assert use_hermgauss.ndim <= 1, (
                f"the adaptive-rule mask must be per batch row, got shape "
                f"{tuple(use_hermgauss.shape)}: anything wider silently adds an axis to the moment"
            )
            mask = use_hermgauss.to(torch.bool).reshape(
                tuple(use_hermgauss.shape) + (1,) * extra_dims
            )
            return torch.where(mask, _quad(True), _quad(False))
        return _quad(bool(use_hermgauss))

    def general_moment(
        self,
        params: torch.Tensor,
        g_func: callable,
        num_quad=None,
        extra_dims: int = 0,
        use_hermgauss=False,
    ):
        log_weights, conc, rate = self._unpack_params(params)
        return self._general_moment(
            g_func, log_weights.exp(), conc, rate, num_quad, extra_dims, use_hermgauss=use_hermgauss
        )


def z_to_unit(z: torch.Tensor, b: torch.Tensor):
    # z=(E-m)/T>=0 -> unit cube: u = 1-exp(-b*z), the MadNIS flow's base transform. b is the
    # per-control-point scale prepare() fits (1/E[z]); b=1 is the state-free reference map. u is
    # clamped open for the RQ-spline, the log-det deliberately is NOT so it stays finite there.
    eps = torch.finfo(z.dtype).eps
    bz = b * z
    return (-torch.expm1(-bz)).clamp(min=eps, max=1 - eps), b.log() - bz


def z_from_unit(u: torch.Tensor, b: torch.Tensor):
    # inverse of z_to_unit
    eps = torch.finfo(u.dtype).eps
    bz = -torch.log1p(-u.clamp(min=eps, max=1 - eps))
    return bz / b, bz - b.log()


class RelativeKineticEnergyGenerator(Module):
    """Stateless kinematic transform (y <-> relative kinetic energy) wrapping a GammaMixture.
    mass_T = m/T is passed explicitly by the caller."""

    def __init__(self, generator: GammaMixture, temperature: float):
        super().__init__()
        self.generator = generator
        self.temperature = temperature

    def _y_from_kin_T(self, kin_T: torch.Tensor, mass_T: torch.Tensor):
        return (kin_T * (kin_T + 2 * mass_T)).sqrt() * self.temperature

    @staticmethod
    def _align_mass_T(mass_T: torch.Tensor, ref: torch.Tensor):
        # scalar passes through; batched (B, 1) -> (B, 1, ..., 1) to broadcast with ref
        if mass_T.ndim == 0:
            return mass_T
        return mass_T.reshape(mass_T.shape[0], *([1] * (ref.ndim - 1)))

    def _kin_from_y(self, y: torch.Tensor, mass_T: torch.Tensor):
        # kin_T plus the log-jacobian of the y-space density (incl. the y_T = y/T rescale)
        y_T = y.clamp(min=self.generator.z_min) / self.temperature
        mass_T = self._align_mass_T(mass_T, y)
        energy_T = (y_T**2 + mass_T**2).sqrt()
        kin_T = y_T**2 / (energy_T + mass_T)
        return kin_T, y_T.log() - energy_T.log() - math.log(self.temperature)

    def log_prob(self, params: torch.Tensor, y: torch.Tensor, mass_T: torch.Tensor):
        kin_T, log_jac = self._kin_from_y(y, mass_T)
        return self.generator.log_prob(params, kin_T) + log_jac

    def log_prob_components(self, params: torch.Tensor, y: torch.Tensor, mass_T: torch.Tensor):
        kin_T, log_jac = self._kin_from_y(y, mass_T)
        return self.generator.log_prob_components(params, kin_T) + log_jac.unsqueeze(-1)

    def general_moment(
        self,
        params: torch.Tensor,
        g_func_y: callable,
        mass_T: torch.Tensor,
        num_quad=None,
        extra_dims=0,
        use_hermgauss=None,
    ):
        # use_hermgauss=None resolves the "adaptive" policy here, since only the kinematic wrapper
        # knows the mass (mass/T sets whether the momentum distribution is exponential -> laguerre or
        # Gaussian -> hermite). The resolve syncs on "adaptive" and the answer only moves with mass_T,
        # so the particle hoists it to once per prepare() and passes it in.
        # TRAP: the mask must be per BATCH ROW -- production passes mass_T as (B, 1), and a (B, 1) mask
        # broadcasts general_moment's torch.where against a (B, *extra) moment one axis too far left.
        if use_hermgauss is None:
            mT_rows = mass_T.reshape(-1) if torch.is_tensor(mass_T) and mass_T.ndim > 1 else mass_T
            use_hermgauss = resolve_use_hermgauss(
                self.generator.quadrature, mass_T=mT_rows, mT_crit=self.generator.mT_crit
            )

        if mass_T.ndim:  # align against kin_T's extra_dims arg-grid axes
            mass_T = mass_T.reshape(mass_T.shape[0], *([1] * extra_dims), 1)

        def g_func_kin_T(kin_T):
            return g_func_y(self._y_from_kin_T(kin_T, mass_T))

        return self.generator.general_moment(
            params, g_func_kin_T, num_quad, extra_dims=extra_dims, use_hermgauss=use_hermgauss
        )

    def sample(self, params: torch.Tensor, mass_T: torch.Tensor, nsamples: int):
        kin_T = self.generator.sample(params, nsamples)
        return self._y_from_kin_T(kin_T, self._align_mass_T(mass_T, kin_T))

    def tilt_energy(self, params: torch.Tensor, mass_T: torch.Tensor, power: int = 1):
        """Expanded mixture tables for the E^power reweighting, E = m_eff + T*z affine in z=kin_T.
        With E^power = sum_k a_k*z^k (a_k>=0), E^power*mixture is exactly a (power+1)*n_dist mixture:
        component (c_d+k, r_d) with weight pi_d*a_k*(Gamma(c_d+k)/Gamma(c_d))/r_d^k. power=1 gives the
        y^2*f outer measure (q' propto E*q), power=2 the matched sampler for a y^2*E*f measure.
        Returns (log_weights normalized, conc, rate, log_norm = log<E^power>)."""
        m_eff = mass_T * self.temperature
        if isinstance(m_eff, torch.Tensor) and m_eff.ndim:  # (B,) -> (B, 1) to broadcast on n_dist
            m_eff = m_eff.reshape(m_eff.shape[0], 1)
        T = self.temperature
        if power == 1:
            coeffs = [m_eff, T]
        elif power == 2:
            coeffs = [m_eff**2, 2 * m_eff * T, T**2]
        else:
            raise ValueError(f"tilt_energy supports power in {{1, 2}}, got {power!r}")

        log_weights, conc, rate = self.generator._unpack_params(params)  # same clamps as everywhere
        log_rate, lgamma_c = rate.log(), torch.lgamma(conc)
        logw_parts, conc_parts = [], []
        for k, a_k in enumerate(coeffs):
            a_k = torch.as_tensor(a_k, dtype=rate.dtype, device=rate.device)
            # log(a_k)=-inf when a_k=0 (massless m_eff) -> that branch gets weight 0, correct
            logw_parts.append(
                log_weights + a_k.log() + (torch.lgamma(conc + k) - lgamma_c) - k * log_rate
            )
            conc_parts.append(conc + k)
        logw = torch.cat(logw_parts, dim=-1)
        conc = torch.cat(conc_parts, dim=-1)
        rate = torch.cat([rate] * len(coeffs), dim=-1)
        log_norm = torch.logsumexp(logw, dim=-1, keepdim=True)
        return logw - log_norm, conc, rate, log_norm.squeeze(-1)

    def square_moment(self, params: torch.Tensor, mass_T: torch.Tensor):
        """E[y^2] from the z-space mixture, via y^2 = T^2*z*(z + 2*mass_T). Boson convention: the
        caller supplies the Pauli correction for a fermion."""
        m1 = self.generator.power_moment(params, 1)
        m2 = self.generator.power_moment(params, 2)
        return self.temperature**2 * (m2 + 2 * self._align_mass_T(mass_T, m1) * m1)
