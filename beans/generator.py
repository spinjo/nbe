import math

import torch
import torch.distributions as D
import torch.nn.functional as F
from torch.nn import Module

from .quadrature import QUADRATURES, get_nodes_weights, resolve_use_hermgauss

_UNSET = object()  # "resolve it yourself"; None is a meaningful use_hermgauss value (laggauss)


def standard_gamma(conc: torch.Tensor):
    """Gamma(conc, rate=1) draws. torch._standard_gamma is private, but calling it directly avoids
    building a torch.distributions.Gamma object per draw; wrapped here so an upgrade is a one-line fix."""
    return torch._standard_gamma(conc)


class GammaMixture(Module):
    """Stateless mixture-of-Gammas density; every entry point takes the mixture `params` explicitly.

    Every entry point is torch.func-safe (vmappable) except `_sample`, whose Categorical draw is
    not; `shift_log_norm`'s only caveat is the max clamp documented at its own site."""

    # flat parameter layout: (n_dist, CHANNELS) with channel 0 = logit, 1 = rate, 2 = concentration.
    # Anything indexing the flat buffer by hand must stride by CHANNELS off LOGIT_CHANNEL.
    CHANNELS = 3
    LOGIT_CHANNEL = 0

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
        self.eps = finfo.eps
        self.tiny = finfo.tiny**0.2  # log-density / node floor, softened away from underflow
        # cap on an exponent about to be exp()'d, from the OVERFLOW limit -- -log(self.tiny) is six
        # orders below it in float32 and would clip legitimate Gamma kernels there
        self._exp_max = math.log(finfo.max) - 10.0
        self.z_min = self.eps

        self.num_params = self.CHANNELS * n_dist
        self.n_dist = n_dist

        assert conc_mean > 1, (  # == 1 makes concentration = 1 + softplus(.)*0 constant
            f"conc_mean must exceed 1, got {conc_mean}: at 1 the concentration channel "
            f"is identically 1 and a third of num_params becomes a null Jacobian column"
        )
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

        # rate_floor>0 forbids unphysically broad components (mean = conc/rate). They sit far in the
        # tail where y^2*f ~ 0 (a flat direction the y^2*f loss can't see) yet blow up moments like
        # the number density. 0 -> only the overflow guard.
        # NOTE the rate_* knobs are RELATIVE TO rate_mean (multiplicative); the conc_* knobs are an
        # OFFSET FROM 1 (additive). Same-looking config keys, deliberately different meanings,
        # because rate is a scale and concentration is a shape with a hard floor at 1.
        self._rate_min = max(finfo.tiny, rate_floor * rate_mean)  # rate_floor * rate_mean
        # conc_floor>0 forbids components with concentration < 1+conc_floor: raw f(y) ~ y^(2*conc-3) as
        # y->0 in the NON-RELATIVISTIC limit, so conc<1.5 makes f(y) diverge there; for a massless
        # species f ~ y^(conc-3) and the threshold is conc<3 instead. 0 -> only the hard conc>=1 floor.
        self._conc_min = 1.0 + conc_floor  # 1 + conc_floor (offset from the hard floor)

        # rate_ceil/conc_ceil cap each component well below the exp(max=20) overflow ceiling (rate <=
        # exp(20)*rate_mean ~4.85e8, conc up to ~145 at conc_std=5), keeping every component resolvable
        # (a component near overflow has a dead Jacobian). 0 -> off (math.inf), unchanged behaviour.
        self._rate_max = rate_ceil * rate_mean if rate_ceil > 0 else math.inf  # x rate_mean
        self._conc_max = 1.0 + conc_ceil if conc_ceil > 0 else math.inf  # 1 + conc_ceil

        self.num_quad = num_quad
        # general_moment quadrature (power_moment is closed-form, unaffected): "laggauss" is exact for
        # the Gamma kernel; "hermgauss" resolves a sqrt(zeta) factor spectrally (for massive species);
        # "adaptive" picks per-element by mass/T vs mT_crit (kinematic wrapper knows the mass).
        assert quadrature in QUADRATURES, f"quadrature={quadrature!r} not in {QUADRATURES}"
        self.quadrature = quadrature
        self.mT_crit = mT_crit

    def _raw_logits(self, params: torch.Tensor, max: float = 20):
        # channel 0 = logits; reshape (not view) for vmap-safety. Shared with _unpack_params so the
        # clamp never diverges between the normalized weights and log_norm/shift_log_norm below.
        return params.reshape(*params.shape[:-1], self.n_dist, self.CHANNELS)[..., 0].clamp(max=max)

    def _unpack_params(self, params: torch.Tensor, max: float = 20):
        # channels 0/1/2 = logits/rate/conc; reshape (not view) for vmap-safety
        log_weights = F.log_softmax(self._raw_logits(params, max=max), dim=-1)
        params = params.reshape(*params.shape[:-1], self.n_dist, self.CHANNELS)
        # clamp PRE-scale: the overflow ceiling is then 1 + softplus(conc_std*max)*(conc_mean-1)/log(2)
        # (~145 at the shipped 5/20/2), leaving conc_ceil as the binding ceiling rather than inert
        arg = F.softplus(self.conc_std * params[..., 2].clamp(max=max))
        concentration = 1 + arg * (self.conc_mean - 1) / math.log(2)
        concentration = concentration.clamp(min=self._conc_min, max=self._conc_max)
        rate = params[..., 1].mul(self.rate_std).clamp(max=max).exp() * self.rate_mean
        rate = rate.clamp(min=self._rate_min, max=self._rate_max)
        return log_weights, concentration, rate

    def log_norm(self, params: torch.Tensor, max: float = 20):
        # un-normalized log-total of the mixture. shift_log_norm moves it by exactly delta, which is
        # what makes it usable as a caller's scale parameter (particle.py's `corr`).
        return torch.logsumexp(self._raw_logits(params, max=max), dim=-1)

    def shift_log_norm(self, params: torch.Tensor, delta):
        # shift every logit channel uniformly by delta: softmax-invariant on the normalized mixture
        # weights (log_weights unchanged), but moves log_norm by exactly delta -- the number-pin
        # mechanism when a caller's scale parameter IS log_norm.
        # A logit that would saturate _raw_logits' max clamp breaks the uniform-shift invariance for
        # that component; detecting it here costs a host sync on the pin path, so it is left to the
        # clamp itself (which is where the shift stops being exact).
        p = params.reshape(*params.shape[:-1], self.n_dist, self.CHANNELS).clone()
        p[..., self.LOGIT_CHANNEL] = p[..., self.LOGIT_CHANNEL] + delta
        return p.reshape(params.shape)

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
        return lp.clamp(min=math.log(self.tiny))  # floor mirrored in log_prob_components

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
        num_quad: int | None = None,
        extra_dims: int = 0,
        use_hermgauss=None,
    ):
        # E[g] over the mixture via Gauss quadrature. extra_dims>0 inserts that many singleton axes
        # between the batch axis and n_dist so g_func can broadcast over an external arg-grid of that
        # rank (one moment per phase-space point); the output carries those axes. use_hermgauss (None|
        # bool|bool-Tensor) selects the rule; the kinematic wrapper passes the mass-resolved value.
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
        # both rules and select. torch.where keeps it vmap/grad-safe (both branches always run, no
        # data-dependent control flow); the doubled cost is g_func over the whole node grid.
        if torch.is_tensor(use_hermgauss):
            # trailing singletons align the batch-axis mask against the (batch..., *extra) moment;
            # a tuple arg keeps reshape valid for a 0-dim (vmap-traced, uniform-mass) mask too.
            assert use_hermgauss.ndim <= 1, (
                f"the adaptive-rule mask must be per batch row, got shape "
                f"{tuple(use_hermgauss.shape)}: anything wider broadcasts the select and silently "
                f"returns a moment with an extra axis"
            )
            mask = use_hermgauss.to(torch.bool).reshape(
                tuple(use_hermgauss.shape) + (1,) * extra_dims
            )
            return torch.where(mask, _quad(True), _quad(False))
        return _quad(bool(use_hermgauss) if use_hermgauss is not None else False)

    def polynomial_tilt(self, params: torch.Tensor, coeffs):
        """Expanded tables for the mixture reweighted by a polynomial P(z)=sum_k a_k*z^k (a_k>=0):
        P(z)*mixture is exactly a (deg+1)*n_dist mixture, component (c_d+k, r_d) with weight
        pi_d*a_k*(Gamma(c_d+k)/Gamma(c_d))/r_d^k.

        coeffs: sequence of a_k broadcastable against (..., 1). Returns (log_weights', conc', rate',
        log_norm) with log_weights' normalized and log_norm = log(sum_k a_k*power_moment(k))."""
        log_weights, conc, rate = self._unpack_params(params)  # (..., n_dist), same clamps
        log_rate = rate.log()
        lgamma_c = torch.lgamma(conc)
        logw_parts, conc_parts, rate_parts = [], [], []
        # one H2D for the whole coefficient list instead of one per coefficient; the log still runs
        # on device, so the values are unchanged (math.log differs from torch.log in the last ulp)
        if not any(torch.is_tensor(a) for a in coeffs):
            coeffs = torch.as_tensor(list(coeffs), dtype=rate.dtype, device=rate.device)
        for k, a_k in enumerate(coeffs):
            a_k = torch.as_tensor(a_k, dtype=rate.dtype, device=rate.device)
            # log(a_k)=-inf when a_k=0 (e.g. m_eff=0 massless) -> that branch gets weight 0, correct
            logw_parts.append(
                log_weights + a_k.log() + (torch.lgamma(conc + k) - lgamma_c) - k * log_rate
            )
            conc_parts.append(conc + k)
            rate_parts.append(rate)
        logw = torch.cat(logw_parts, dim=-1)
        conc = torch.cat(conc_parts, dim=-1)
        rate = torch.cat(rate_parts, dim=-1)
        log_norm = torch.logsumexp(logw, dim=-1, keepdim=True)
        return logw - log_norm, conc, rate, log_norm.squeeze(-1)

    def _sample(self, log_weights, conc, rate, nsamples: int):
        mix = D.Categorical(logits=log_weights, validate_args=False)
        # movedim, not transpose(0, 1): the draw axis goes last for ANY batch rank, including the
        # unbatched params log_prob accepts
        idx = mix.sample((nsamples,)).movedim(0, -1)
        conc = conc.gather(-1, idx)
        rate = rate.gather(-1, idx)
        z = standard_gamma(conc) / rate
        return z.clamp(min=self.z_min)

    def _align_unpacked(self, params: torch.Tensor, z: torch.Tensor):
        # pad params with singletons (extras = z's trailing axes beyond the param batch) so they
        # broadcast against z.unsqueeze(-1)
        log_weights, conc, rate = self._unpack_params(params)
        n_batch = log_weights.ndim - 1
        n_extras = max(0, z.ndim - n_batch)
        target = (*log_weights.shape[:-1], *([1] * n_extras), log_weights.shape[-1])
        # reshape, not view: the same vmap-safety rule the rest of the class follows
        return log_weights.reshape(target), conc.reshape(target), rate.reshape(target)

    def log_prob(self, params: torch.Tensor, z: torch.Tensor):
        log_weights, conc, rate = self._align_unpacked(params, z)
        z = z.clamp(min=self.z_min).unsqueeze(-1)
        return self._mixture_log_prob(z, log_weights, conc, rate)

    def log_prob_components(self, params: torch.Tensor, z: torch.Tensor):
        """Additive terms of log_prob: (..., n_dist). logsumexp over the last axis == log_prob,
        including log_prob's log(tiny) floor -- without it the two disagree in the far tail."""
        log_weights, conc, rate = self._align_unpacked(params, z)
        z = z.clamp(min=self.z_min).unsqueeze(-1)
        comp = log_weights + self._gamma_log_prob(z, conc, rate)
        # lift the whole set by the deficit so the floor is reproduced additively, not by clipping
        # one component: logsumexp(comp + d) == logsumexp(comp) + d
        total = torch.logsumexp(comp, dim=-1, keepdim=True)
        return comp + (total.clamp(min=math.log(self.tiny)) - total)

    def sample(self, params: torch.Tensor, nsamples: int):
        log_weights, conc, rate = self._unpack_params(params)
        z = self._sample(log_weights, conc, rate, nsamples)
        return z.to(dtype=params.dtype, device=params.device)

    def power_moment(self, params: torch.Tensor, power: float):
        log_weights, conc, rate = self._unpack_params(params)
        return self._power_moment(power, log_weights.exp(), conc, rate)

    def general_moment(
        self,
        params: torch.Tensor,
        g_func: callable,
        num_quad=None,
        extra_dims=0,
        use_hermgauss=None,
    ):
        log_weights, conc, rate = self._unpack_params(params)
        return self._general_moment(
            g_func, log_weights.exp(), conc, rate, num_quad, extra_dims, use_hermgauss=use_hermgauss
        )


def z_to_unit(z: torch.Tensor):
    # z=(E-m)/T>=0 -> unit cube: u = 1-exp(-z); log|du/dz| = -z. State-independent reference transform
    # (MadNIS flow base). u clamped open (0,1) for the RQ-spline; the log-det is deliberately the
    # UNCLAMPED value, so it stays finite where the clamp binds.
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
    # u = 1-exp(-b*z); log|du/dz| = log(b) - b*z. b = 1/E[z] matches an exponential's mean.
    eps = torch.finfo(z.dtype).eps
    bz = b * z
    return (-torch.expm1(-bz)).clamp(min=eps, max=1 - eps), b.log() - bz


def z_from_unit_scaled(u: torch.Tensor, b: torch.Tensor):
    # inverse of z_to_unit_scaled
    eps = torch.finfo(u.dtype).eps
    bz = -torch.log1p(-u.clamp(min=eps, max=1 - eps))
    return bz / b, bz - b.log()


# Weibull unit-map constants; none was ever a caller-supplied knob.
_MAX_EXP = 700.0  # fp64 exp ceiling for (b*z)^k in log-space
_WEIBULL_NEWTON_ITERS = 8
_K_MIN, _K_MAX = 0.2, 20.0


def z_to_unit_weibull(z: torch.Tensor, b: torch.Tensor, k: torch.Tensor):
    # u = 1-exp(-(b*z)^k); log|du/dz| = log(k) + k*log(b) + (k-1)*log(z) - (b*z)^k.
    # (b*z)^k in log-space (clamped) to stay finite for large k*log(b*z).
    eps = torch.finfo(z.dtype).eps
    tiny = torch.finfo(z.dtype).tiny ** 0.2
    log_bz = (b * z).clamp(min=tiny).log()
    x = (k * log_bz).clamp(max=_MAX_EXP).exp()
    u = (-torch.expm1(-x)).clamp(min=eps, max=1 - eps)
    log_det = k.log() + k * b.log() + (k - 1) * z.clamp(min=tiny).log() - x
    return u, log_det


def solve_weibull_k(cv2: torch.Tensor) -> torch.Tensor:
    # k matching Weibull(k)'s CV^2 = Gamma(1+2/k)/Gamma(1+1/k)^2 - 1 to cv2 (monotone decreasing in k).
    # Newton in the log-domain: log(Gamma(1+2/k)/Gamma(1+1/k)^2) = log1p(cv2). k=1 (CV=1) init.
    log_ratio_target = torch.log1p(cv2.clamp(min=0))
    k = torch.ones_like(cv2)
    for _ in range(_WEIBULL_NEWTON_ITERS):
        inv_k = 1.0 / k
        f = torch.lgamma(1 + 2 * inv_k) - 2 * torch.lgamma(1 + inv_k) - log_ratio_target
        fprime = (2 / k**2) * (torch.digamma(1 + inv_k) - torch.digamma(1 + 2 * inv_k))
        k = (k - f / fprime.clamp(max=-1e-8)).clamp(min=_K_MIN, max=_K_MAX)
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
            y.clamp(min=self.generator.z_min) / self.temperature, mass_T
        )
        return self.generator.log_prob(params, kin_T) + log_jac

    def log_prob_components(self, params: torch.Tensor, y: torch.Tensor, mass_T: torch.Tensor):
        mass_T = self._align_mass_T(mass_T, y)
        kin_T, log_jac = self._kin_from_y_T(
            y.clamp(min=self.generator.z_min) / self.temperature, mass_T
        )
        return self.generator.log_prob_components(params, kin_T) + log_jac.unsqueeze(-1)

    def general_moment(
        self,
        params: torch.Tensor,
        g_func_y: callable,
        mass_T: torch.Tensor,
        num_quad=None,
        extra_dims=0,
        use_hermgauss=_UNSET,
    ):
        # resolve "adaptive" here (only the kinematic wrapper knows the mass: mass/T sets whether the
        # momentum distribution is exponential -> laguerre or Gaussian -> hermite). The mask must be
        # per BATCH ROW: production passes mass_T as (B, 1), and a (B, 1) mask would broadcast the
        # torch.where in _general_moment against a (B, *extra) moment one axis too far left.
        # `use_hermgauss` lets a caller pass the already-resolved policy (see
        # quadrature.resolve_use_hermgauss): the resolve syncs on "adaptive", and the answer only
        # moves with mass_T, so the particle hoists it to once per prepare().
        if use_hermgauss is _UNSET:
            mT_rows = mass_T.reshape(-1) if torch.is_tensor(mass_T) and mass_T.ndim > 1 else mass_T
            use_hermgauss = resolve_use_hermgauss(
                self.generator.quadrature, mass_T=mT_rows, mT_crit=self.generator.mT_crit
            )

        # align mass_T against kin_T's extra_dims arg-grid axes
        if mass_T.ndim:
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
        """Expanded tables (+ log_norm) for the mixture reweighted by E^power, E = m_eff + T*z affine
        in z=kin_T (m_eff = mass_T*T). power=1 gives the y^2*f outer measure (q' propto E*q); power=2
        gives the matched sampler for a y^2*E*f measure. log_norm = log<E^power>. See
        GammaMixture.polynomial_tilt."""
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
        return self.generator.polynomial_tilt(params, coeffs)

    def log_norm(self, params: torch.Tensor):
        return self.generator.log_norm(params)

    def shift_log_norm(self, params: torch.Tensor, delta):
        return self.generator.shift_log_norm(params, delta)

    def square_moment(self, params: torch.Tensor, mass_T: torch.Tensor):
        """E[y^2] from the z-space mixture, via y^2 = T^2*z*(z + 2*mass_T). Boson convention: the
        caller supplies the Pauli correction for a fermion."""
        m1 = self.generator.power_moment(params, 1)
        m2 = self.generator.power_moment(params, 2)
        return self.temperature**2 * (m2 + 2 * self._align_mass_T(mass_T, m1) * m1)
