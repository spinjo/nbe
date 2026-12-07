import math

import torch
import torch.distributions as D
import torch.nn.functional as F

from .quadrature import get_nodes_weights


def gamma_log_norm(conc: torch.Tensor, rate: torch.Tensor):
    return conc * rate.log() - torch.lgamma(conc)


def gamma_log_prob(z: torch.Tensor, conc: torch.Tensor, rate: torch.Tensor):
    return gamma_log_norm(conc, rate) + (conc - 1) * z.log() - rate * z


# persistent reductions off: faster on the wide fp64 component axis
_REDUCE = {"triton.persistent_reductions": False, "coordinate_descent_tuning": True}


def _log_components(z, log_norm, conc, rate, z_min: float):
    z = z.clamp(min=z_min).unsqueeze(-1)
    return log_norm + (conc - 1) * z.log() - rate * z


@torch.compile(options=_REDUCE)
def _mixture_log_prob(z, log_norm, conc, rate, z_min: float):
    # max-shifted: exact at any depth of the tail, and its gradient (the softmax) stays finite
    return torch.logsumexp(_log_components(z, log_norm, conc, rate, z_min), dim=-1)


@torch.compile(options=_REDUCE)
def _mixture_prob(z, log_norm, conc, rate, z_min: float):
    # the density itself: comp <= ~MAX_RAW needs no shift, and a tail below the smallest double
    # is an exact 0 with gradient 0
    return _log_components(z, log_norm, conc, rate, z_min).exp().sum(dim=-1)


_WINDOW_ITERS = 64  # safeguarded Halley steps on log x; bisection alone needs them all
_WINDOW_CHUNK = 1 << 22  # elements of the density's (B, n, K) component table per chunk
_WINDOW_TAIL = 40.0  # bracket a component's draw to its mode + 40 (1 + sqrt c): e^-40 of its mass


def _window_mass(conc, x_lo, x, upper):
    # Gamma(conc) mass on [x_lo, x]; past the mode by the upper tail: a far window keeps digits
    lower = torch.special.gammainc(conc, x) - torch.special.gammainc(conc, x_lo)
    tail = torch.special.gammaincc(conc, x_lo) - torch.special.gammaincc(conc, x)
    return torch.where(upper, tail, lower).clamp(min=0)


def _gamma_quantile_guess(c, p, q):
    # Numerical Recipes 3 invgammp's start, lower mass p / upper mass q = 1 - p: a few Halley steps
    big = c > 1
    pp = torch.minimum(p, q).clamp(min=torch.finfo(p.dtype).tiny)
    s = (-2 * pp.log()).sqrt()
    w = (2.30753 + 0.27061 * s) / (1 + s * (0.99229 + 0.04481 * s)) - s
    w = w.where(p < 0.5, -w)
    x_big = c * (1 - 1 / (9 * c) - w / (3 * c.sqrt())).clamp(min=0).pow(3)
    tc = 1 - c * (0.253 + 0.12 * c)
    x_small = torch.where(p < tc, (p / tc).pow(1 / c), 1 - torch.log1p(-(p - tc) / (1 - tc)))
    return x_big.where(big, x_small).clamp(min=1e-3)


def _invert_window(c, x_lo, x_cap, target, mass, upper: bool):
    """x in [x_lo, x_cap] with Gamma(c) mass target on [x_lo, x], for flat tensors on one branch:
    Halley on t = log x (dM/dt = x pdf(x)) from a quantile guess, bisecting wherever a step leaves
    the bracket; converged entries leave the active set, so the CDF calls follow their median."""
    cdf = torch.special.gammaincc if upper else torch.special.gammainc
    sign = -1.0 if upper else 1.0
    base, lgc = cdf(c, x_lo), torch.lgamma(c)
    lo, hi = x_lo.log(), x_cap.log()
    level = base - target if upper else base + target  # the CDF value of this branch at x
    p, q = (1 - level, level) if upper else (level, 1 - level)
    t = _gamma_quantile_guess(c, p, q).log().clamp(min=lo, max=hi)
    out = t.clone()
    act = torch.arange(t.numel(), device=t.device)
    for it in range(_WINDOW_ITERS):
        x = t.exp()
        g = sign * (cdf(c, x) - base) - target
        below = g < 0
        lo, hi = t.where(below, lo), hi.where(below, t)
        newton = g / (c * t - x - lgc).exp()
        step = newton / (1 - 0.5 * (newton * (c - x)).clamp(-1, 1))
        halley = t - step
        inside = (halley >= lo) & (halley <= hi)
        t = halley.where(inside, (lo + hi) / 2)
        if it % 2 == 1:
            done = (g.abs() <= 1e-15 * mass) | (step.abs().where(inside, hi - lo) < 1e-13)
            out[act] = t
            keep = (~done).nonzero().squeeze(-1)
            if keep.numel() == 0:
                break
            act = act[keep]
            c, lgc, base, target, mass, t, lo, hi = (
                v[keep] for v in (c, lgc, base, target, mass, t, lo, hi)
            )
    else:
        out[act] = t
    return out.exp().clamp(min=x_lo, max=x_cap)


def _cut_log_mass(log_weights, conc, rate, z_lo, z_hi):
    """Per-component log mass (B, K) of a Gamma mixture inside [z_lo, z_hi] (B, 1) and its total
    (B, 1), with x_lo = rate z_lo, x_hi and the upper-tail branch for the sampler."""
    z_lo = z_lo.clamp(min=torch.finfo(z_lo.dtype).tiny)
    x_lo, x_hi = rate * z_lo, rate * z_hi
    upper = x_lo > conc - 1
    log_mass = log_weights + _window_mass(conc, x_lo, x_hi, upper).log()
    return log_mass, torch.logsumexp(log_mass, dim=-1, keepdim=True), x_lo, x_hi, upper


def _mixture_log_prob_chunked(log_weights, conc, rate, z):
    lw, cc, rr = align_row_params(log_weights, conc, rate, z)
    log_norm = lw + gamma_log_norm(cc, rr)
    chunk = max(1, _WINDOW_CHUNK // (z.shape[0] * conc.shape[-1]))  # bounds the (B, n, K) table
    return torch.cat(
        [_mixture_log_prob(zc, log_norm, cc, rr, 0.0) for zc in z.split(chunk, dim=-1)], dim=-1
    )


def window_log_mass(log_weights, conc, rate, z_lo, z_hi):
    """log of a Gamma mixture's (B, K) mass inside each window [z_lo, z_hi] (B, m): one per row
    (m = 1) or one per point; -inf where it holds none in fp64."""
    table = [t.unsqueeze(-2) for t in (log_weights, conc, rate)]  # (B, 1, K) against (B, m, 1)
    z_lo, z_hi = torch.broadcast_tensors(z_lo, z_hi)
    chunk = max(1, _WINDOW_CHUNK // (z_lo.shape[0] * conc.shape[-1]))  # bounds the (B, m, K) table
    return torch.cat(
        [
            _cut_log_mass(*table, lo.unsqueeze(-1), hi.unsqueeze(-1))[1].squeeze(-1)
            for lo, hi in zip(z_lo.split(chunk, dim=-1), z_hi.split(chunk, dim=-1), strict=True)
        ],
        dim=-1,
    )


@torch.no_grad()
def truncated_mixture_log_prob(log_weights, conc, rate, z, log_P):
    """sample_truncated_mixture's log density at z (B, n), each in its row's window or its own,
    of log mass log_P (window_log_mass, (B, 1) or (B, n)); -inf where a window is empty."""
    log_q = _mixture_log_prob_chunked(log_weights, conc, rate, z) - log_P
    return log_q.where(~torch.isneginf(log_P), -math.inf)


@torch.no_grad()
def sample_truncated_mixture(log_weights, conc, rate, z_lo, z_hi, nsamples: int):
    """nsamples draws per row of a Gamma mixture (B, K) cut to [z_lo, z_hi] (B, 1), by inverse
    CDF. Returns z (B, nsamples) and the cut density's log; a row whose window holds no mass gets
    +inf."""
    log_mass, log_P, x_lo, x_hi, upper = _cut_log_mass(log_weights, conc, rate, z_lo, z_hi)
    empty = torch.isneginf(log_P)
    idx = D.Categorical(logits=log_mass.where(~empty, 0.0), validate_args=False).sample((nsamples,))
    idx = idx.movedim(0, -1)
    x_cap = torch.minimum(x_hi, torch.maximum(x_lo, conc) + _WINDOW_TAIL * (1 + conc.sqrt()))
    c, r, xl, xc, up, m_k = (
        t.gather(-1, idx)
        for t in (conc, rate, x_lo.expand_as(conc), x_cap, upper, log_mass - log_weights)
    )
    mass = m_k.exp()
    target = torch.rand_like(c) * mass
    x = torch.empty_like(c)
    for branch in (False, True):
        sel = up == branch
        x[sel] = _invert_window(c[sel], xl[sel], xc[sel], target[sel], mass[sel], branch)
    z = x / r
    log_q = truncated_mixture_log_prob(log_weights, conc, rate, z, log_P)
    return z, log_q.where(~empty, math.inf)


def kin_from_y(y, mass):
    """The kinetic energy E - m = y^2/(E + m) of momentum y at mass m, free of the cancellation;
    in any one unit (y/T and m/T give kin/T)."""
    return y.square() / ((y.square() + mass.square()).sqrt() + mass)


def y_from_kin(kin, mass):
    """kin_from_y's inverse: y = sqrt(kin (kin + 2 m))."""
    return (kin * (kin + 2 * mass)).sqrt()


def pad_like(t, ref):
    # (R,) or (R, 1) -> (R, 1, ..., 1) to broadcast against ref's trailing axes; 0-d passes through
    if t.ndim == 0:
        return t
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
        num_quad: int = 32,
        quadrature: str = "adaptive",
        rate_floor: float = 0.0,
        conc_floor: float = 0.0,
        rate_ceil: float = 0.0,
        conc_ceil: float = 0.0,
    ):
        finfo = torch.finfo(torch.get_default_dtype())
        # exp's overflow limit: a tighter one would clip legitimate Gamma kernels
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

    def _channels(self, params: torch.Tensor):
        # reshape, not view, for vmap-safety
        return params.reshape(*params.shape[:-1], self.n_dist, self.CHANNELS)

    def _raw_logits(self, params: torch.Tensor):
        # the one source of the clamped logits, so weights and log_norm agree on where it bites
        return self._channels(params)[..., 0].clamp(max=self.MAX_RAW)

    @torch.compile
    def unpack(self, params: torch.Tensor):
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

    def _components(self, params: torch.Tensor, z: torch.Tensor):
        log_weights, conc, rate = align_row_params(*self.unpack(params), z)
        return log_weights + gamma_log_norm(conc, rate), conc, rate

    def log_prob(self, params: torch.Tensor, z: torch.Tensor):
        return _mixture_log_prob(z, *self._components(params, z), self.z_min)

    def prob(self, params: torch.Tensor, z: torch.Tensor):
        """exp(log_prob) without the log: the value path, an underflowing tail an exact 0."""
        return _mixture_prob(z, *self._components(params, z), self.z_min)

    def sample(self, log_weights, conc, rate, nsamples: int):
        mix = D.Categorical(logits=log_weights, validate_args=False)
        # movedim, not transpose(0, 1): the draw axis goes last for any batch rank
        idx = mix.sample((nsamples,)).movedim(0, -1)
        z = torch._standard_gamma(conc.gather(-1, idx)) / rate.gather(-1, idx)
        return z.clamp(min=self.z_min)

    def power_moment(self, params: torch.Tensor, power: float):
        log_weights, conc, rate = self.unpack(params)
        weights = log_weights.exp() * rate**-power
        return (weights * (torch.lgamma(conc + power) - torch.lgamma(conc)).exp()).sum(dim=-1)

    def general_moment(self, params: torch.Tensor, g_func: callable, use_hermgauss, num_quad=None):
        """E[g] over the mixture by Gauss quadrature; use_hermgauss is a bool or a per-batch-row
        bool Tensor selecting the rule; num_quad overrides the mixture's node count."""
        log_weights, conc, rate = self.unpack(params)
        # a trailing singleton to broadcast against the (num_quad,) nodes
        weights, conc, rate = (t.unsqueeze(-1) for t in (log_weights.exp(), conc, rate))

        def _quad(uh: bool):
            lg_nodes, lg_weights = get_nodes_weights(
                num_quad or self.num_quad, dtype=rate.dtype, device=rate.device, use_hermgauss=uh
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


class RelativeKineticEnergyGenerator:
    """Stateless y <-> relative-kinetic-energy transform wrapping a GammaMixture."""

    def __init__(self, mixture: GammaMixture, temperature: float):
        self.mixture = mixture
        self.temperature = temperature

    def _y_from_kin_T(self, kin_T: torch.Tensor, mass_T: torch.Tensor):
        return y_from_kin(kin_T, mass_T) * self.temperature

    @torch.compile
    def _kin_from_y(self, y: torch.Tensor, mass_T: torch.Tensor):
        # kin_T plus the log-jacobian of the y-space density, including the y_T = y/T rescale
        y_T = y.clamp(min=self.mixture.z_min) / self.temperature
        mass_T = pad_like(mass_T, y)
        energy_T = (y_T**2 + mass_T**2).sqrt()
        kin_T = y_T**2 / (energy_T + mass_T)
        return kin_T, y_T.log() - energy_T.log() - math.log(self.temperature)

    def log_prob(self, params: torch.Tensor, y: torch.Tensor, mass_T: torch.Tensor):
        kin_T, log_jac = self._kin_from_y(y, mass_T)
        return self.mixture.log_prob(params, kin_T) + log_jac

    def kin_prob(self, params: torch.Tensor, y: torch.Tensor, mass_T: torch.Tensor):
        """The mixture's density per d kin_T at y, without the jacobian: q_y = q_kin y / (E T)."""
        return self.mixture.prob(params, self._kin_from_y(y, mass_T)[0])

    def general_moment(
        self,
        params: torch.Tensor,
        g_func_y: callable,
        mass_T: torch.Tensor,
        use_hermgauss,
        num_quad=None,
    ):
        return self.mixture.general_moment(
            params,
            lambda kin_T: g_func_y(self._y_from_kin_T(kin_T, pad_like(mass_T, kin_T))),
            use_hermgauss,
            num_quad,
        )

    def sample(self, params: torch.Tensor, mass_T: torch.Tensor, nsamples: int):
        kin_T = self.mixture.sample(*self.mixture.unpack(params), nsamples)
        return self._y_from_kin_T(kin_T, pad_like(mass_T, kin_T))

    def tilt_energy(self, params: torch.Tensor, mass_T: torch.Tensor, power: int):
        """(log_weights, conc, rate) of the mixture tilted by E^power: E = m_eff + T z is affine
        in z = kin_T, so the tilt is exactly a (power + 1) n_dist component Gamma mixture."""
        log_weights, conc, rate = self.mixture.unpack(params)
        T = self.temperature
        m_eff = pad_like(mass_T, rate).to(rate) * T
        coeffs = [math.comb(power, k) * m_eff ** (power - k) * T**k for k in range(power + 1)]
        log_rate, lgamma_c = rate.log(), torch.lgamma(conc)
        # a massless m_eff: log(a_k) = -inf, weight 0
        logw = torch.cat(
            [
                log_weights + a.log() + (torch.lgamma(conc + k) - lgamma_c) - k * log_rate
                for k, a in enumerate(coeffs)
            ],
            dim=-1,
        )
        conc = torch.cat([conc + k for k in range(power + 1)], dim=-1)
        rate = torch.cat([rate] * (power + 1), dim=-1)
        return logw - torch.logsumexp(logw, dim=-1, keepdim=True), conc, rate

    def square_moment(self, params: torch.Tensor, mass_T: torch.Tensor):
        """E[y^2] via y^2 = T^2*z*(z + 2*mass_T); Bose / MB (no Pauli factor), a fermion's Pauli
        correction is the caller's."""
        m1 = self.mixture.power_moment(params, 1)
        m2 = self.mixture.power_moment(params, 2)
        return self.temperature**2 * (m2 + 2 * pad_like(mass_T, m1) * m1)
