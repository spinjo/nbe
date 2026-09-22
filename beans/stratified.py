"""Stratified outer y-sampling for the natgrad Boltzmann solve.

One jittered draw per 1/B-quantile stratum replaces B iid outer-momentum draws, keeping every
weighted sum sum_i h(y_i)/(B q(y_i)) unbiased and removing the between-strata part of its variance.
Each law is q(z) = M(z)*w(z)/Z in z = kin/T: a Gamma mixture M times an optional bounded acceptance
weight w in (0, 1]. w=None inverts the closed-form mixture CDF, otherwise the CDF comes from
anchored Gauss-Legendre panels. A random permutation assigns strata to slots and each slot inverts
its own row's law, so heterogeneous rows stay unbiased. The inverse-CDF residual, O(tol) plus the
weighted table's quadrature error, is the only bias.
"""

import warnings
from dataclasses import dataclass

import torch

from beans.generator import align_row_params, gamma_log_prob, pad_like
from beans.quadrature import get_legendre_nodes_weights

# a bias knob: it displaces the sampling density from the outer_log_prob its consumer evaluates
DEFAULT_TOL = 1e-6
MAX_ITERS = 40


def mixture_cdf(log_weights, conc, rate, z, upper=False):
    """Mixture CDF F(z) = sum_d pi_d P(c_d, r_d z), or with upper its complement 1 - F free of the
    cancellation, broadcasting z (..., 1) over the n_dist axis.

    params are (n_dist,) shared across all of z, or (R, n_dist) one row per leading R-slice of z.
    """
    log_weights, conc, rate = align_row_params(log_weights, conc, rate, z)
    inc = torch.special.gammaincc if upper else torch.special.gammainc
    return (log_weights.exp() * inc(conc, rate * z.unsqueeze(-1))).sum(-1)


def _mixture_log_pdf(log_weights, conc, rate, z):
    log_weights, conc, rate = align_row_params(log_weights, conc, rate, z)
    z = z.unsqueeze(-1)
    return torch.logsumexp(log_weights + gamma_log_prob(z, conc, rate), dim=-1)


def _tail_newton(z, tail_mass_fn, pdf_fn, p, upper, tol):
    """Solve tail_mass_fn(z) = p <= 1/2 elementwise to |log(mass/p)| <= tol, where tail_mass_fn is
    the mass above z where upper and below z elsewhere, and pdf_fn the density.

    Newton on log(mass/p): in log z for a lower tail, exact for a power-law head, and in z for an
    upper one, exact for an exponential tail. A step that leaves the sign bracket or fails to halve
    the residual bisects geometrically instead.
    """
    tiny = torch.finfo(torch.float64).tiny
    lo, hi = torch.zeros_like(z), torch.full_like(z, float("inf"))
    g_old = hi
    for _ in range(MAX_ITERS):
        mass = tail_mass_fn(z)
        g = (mass / p).log()  # +-inf on an underflowed mass falls through to the bracket
        done = g.abs() <= tol
        if bool(done.all()):
            break
        beyond = torch.where(upper, g < 0, g > 0)
        hi = torch.where(beyond, torch.minimum(hi, z), hi)
        lo = torch.where(beyond, lo, torch.maximum(lo, z))
        step = mass * g / pdf_fn(z).clamp(min=tiny)
        z_new = torch.where(upper, z + step, z * (-step / z).exp()).clamp(max=4.0 * z)
        bracketed = (lo > 0) & torch.isfinite(hi)
        newton = (z_new > lo) & (z_new < hi) & ~(bracketed & (g.abs() > 0.5 * g_old))
        mid = torch.where(torch.isfinite(hi), (lo.clamp(min=hi / 16) * hi).sqrt(), 4.0 * z)
        z = torch.where(done, z, torch.where(newton, z_new, mid))
        g_old = g.abs()
    else:  # cap hit: the O(tol) bias guarantee no longer holds
        if not bool(((tail_mass_fn(z) / p).log().abs() <= tol).all()):
            warnings.warn(
                f"inverse-CDF Newton hit its {MAX_ITERS}-iteration cap; bias may exceed tol",
                stacklevel=3,
            )
    return z


def mixture_icdf(log_weights, conc, rate, u, *, tol):
    """Mixture quantile z with F(z) = u, to a relative error tol on the smaller tail mass
    min(u, 1-u). params are (n_dist,), shared by every element of a (B,) u, or (B, n_dist), one
    mixture per element."""
    log_weights, conc, rate = log_weights.double(), conc.double(), rate.double()
    log_weights = log_weights - torch.logsumexp(log_weights, dim=-1, keepdim=True)
    pi = log_weights.exp()
    u = u.double().clamp(1e-12, 1 - 1e-12)
    upper = u >= 0.5

    # start: Wilson-Hilferty quantile of the moment-matched single Gamma
    m1, m2 = (pi * conc / rate).sum(-1), (pi * conc * (conc + 1) / rate**2).sum(-1)
    t = 2 * (m2 - m1**2).clamp(min=torch.finfo(torch.float64).tiny) / (9 * m1**2)
    z = m1 * (1 - t + torch.special.ndtri(u) * t.sqrt()).clamp(min=0) ** 3
    # F(z) <= max_d (r_d z)^c_d / Gamma(c_d+1) bounds the u-quantile from below
    head = ((u.log().unsqueeze(-1) + torch.lgamma(conc + 1)) / conc).exp() / rate
    z = torch.maximum(z, head.amin(-1))

    conc_rows = conc.expand(*u.shape, -1)
    conc_up, conc_lo = conc_rows[upper], conc_rows[~upper]

    def tail_mass(zz):
        x = rate * zz.unsqueeze(-1)
        inc = torch.empty_like(x)  # each element pays for its own tail's incomplete gamma only
        inc[upper] = torch.special.gammaincc(conc_up, x[upper])
        inc[~upper] = torch.special.gammainc(conc_lo, x[~upper])
        return (pi * inc).sum(-1)

    def pdf(zz):
        return _mixture_log_pdf(log_weights, conc, rate, zz).exp()

    return _tail_newton(z, tail_mass, pdf, torch.where(upper, 1 - u, u), upper, tol)


@dataclass
class StratifiedLaw:
    """Declares an outer-draw law q(z) = M(z)*w(z)/Z in kin/T space.

    log_weights/conc/rate: (R, C) Gamma-mixture M, R = 1 (pooled, every batch row shares this law)
    or R = Ns (one law per control point). temperature/mass_T: (R,), the z -> y kinematic map
    y = T*sqrt(z*(z+2*mass_T)). weight_fn(z) broadcasts against z and returns the acceptance weight
    in (0, 1]; None means w == 1. n_rows is the true batch-row count, which a particle emitting
    pooled tables sets to Ns so the sampler still reshapes to (Ns, nsamples).
    """

    log_weights: torch.Tensor
    conc: torch.Tensor
    rate: torch.Tensor
    temperature: torch.Tensor
    mass_T: torch.Tensor
    weight_fn: object
    n_rows: int


def _law_y_from_z(law, z):
    T, a = pad_like(law.temperature, z), pad_like(law.mass_T, z)
    return (T * (z * (z + 2 * a)).sqrt()).clamp(min=torch.finfo(T.dtype).eps)


def _law_pdf(law, z):
    # unnormalized q(z) = M(z)*w(z); only the weighted path calls this, so weight_fn is never None
    lp = _mixture_log_pdf(law.log_weights, law.conc, law.rate, z)
    return lp.exp() * law.weight_fn(z)


def _panel_integrate(law, z_lo, z_hi):
    """Batched 16-point Gauss-Legendre integral of the unnormalized law over the panels
    [z_lo, z_hi] (...,). Exact well below tol for the smooth M*w integrands used here."""
    width = (z_hi - z_lo).unsqueeze(-1)
    nodes, weights = get_legendre_nodes_weights(16, dtype=torch.float64, device=z_lo.device)
    z = z_lo.unsqueeze(-1) + width * nodes
    return (width * weights * _law_pdf(law, z)).sum(-1)


def _row_quantile_nodes(log_weights, conc, rate, N_tab):
    """Per-row tabulation nodes of the mixture alone, at CDF levels [1e-9, 1-1e-9] whose endpoints
    double as _weighted_cdf_table's tail anchors; (R, n_dist) params -> (R, N_tab) ascending nodes.
    Approximate, since node placement sets panel resolution only: each level picks the component
    whose cumulative-weight slot holds it and takes that component's Wilson-Hilferty quantile."""
    log_weights, conc, rate = log_weights.double(), conc.double(), rate.double()
    v = torch.linspace(1e-9, 1 - 1e-9, N_tab, dtype=torch.float64, device=log_weights.device)
    v = v.expand(log_weights.shape[0], -1).contiguous()
    pi = torch.softmax(log_weights, -1)
    cw = pi.cumsum(-1)
    cw = cw / cw[..., -1:]  # renormalize away the fp round-off in the cumulative sum
    d = torch.searchsorted(cw, v).clamp(max=pi.shape[-1] - 1)
    pi_d, conc_d, rate_d = pi.gather(-1, d), conc.gather(-1, d), rate.gather(-1, d)
    v_within = ((v - (cw - pi).gather(-1, d)) / pi_d).clamp(1e-12, 1 - 1e-12)
    t = 2.0 / (9.0 * conc_d)
    shape = (1.0 - t + torch.special.ndtri(v_within) * t.sqrt()).clamp(min=1e-4)
    return ((conc_d / rate_d) * shape**3).sort(dim=-1).values


def _interp_inverse_rows(z_pts, F_pts, u):
    """Piecewise-linear inverse of a tabulated monotone CDF: z_pts, F_pts (R, M) ascending per row,
    u (R, K) unsorted -> z."""
    idx = torch.searchsorted(F_pts, u).clamp(1, z_pts.shape[-1] - 1)
    F_lo, F_hi = F_pts.gather(-1, idx - 1), F_pts.gather(-1, idx)
    z_lo, z_hi = z_pts.gather(-1, idx - 1), z_pts.gather(-1, idx)
    frac = ((u - F_lo) / (F_hi - F_lo).clamp(min=torch.finfo(torch.float64).tiny)).clamp(0.0, 1.0)
    return z_lo + frac * (z_hi - z_lo)


def _weighted_cdf_table(law, N_tab):
    """Anchored panel-quadrature table for q(z) = M(z)*w(z)/Z: (R, N_tab) nodes with the
    unnormalized mass below and above each, plus the (R,) normalizer Z. The tail masses beyond the
    outermost nodes come from a closed-form mixture-CDF anchor times w there, which varies
    negligibly over so thin a tail. Both directions are summed, so neither tail cancels."""
    mixture = (law.log_weights, law.conc, law.rate)
    z_pts = _row_quantile_nodes(*mixture, N_tab)
    z_first, z_last = z_pts[:, 0], z_pts[:, -1]
    below_first = law.weight_fn(z_first) * mixture_cdf(*mixture, z_first)
    above_last = law.weight_fn(z_last) * mixture_cdf(*mixture, z_last, upper=True)
    panel = _panel_integrate(law, z_pts[:, :-1], z_pts[:, 1:])
    zero = torch.zeros_like(z_pts[:, :1])
    below = below_first.unsqueeze(-1) + torch.cat([zero, panel.cumsum(-1)], dim=-1)
    above = above_last.unsqueeze(-1) + torch.cat([panel.flip(-1).cumsum(-1).flip(-1), zero], dim=-1)
    return z_pts, below, above, below[:, -1] + above_last


def _sample_weighted(law, u, *, N_tab=64, tol=DEFAULT_TOL):
    """Solve q(z) = u row-wise for a weighted law, via an anchored quadrature table then Newton.

    u is (R, K), one row per law row. tol bounds the Newton residual against the tabulated CDF;
    N_tab sets the Newton start and that table's own panel-quadrature error."""
    u = u.clamp(1e-12, 1 - 1e-12)
    upper = u >= 0.5
    z_pts, below, above, Z = _weighted_cdf_table(law, N_tab)
    Z = Z.unsqueeze(-1)
    z_init = _interp_inverse_rows(z_pts, below / Z, u)
    tiny = torch.finfo(torch.float64).tiny

    def tail_mass(zz):
        idx = torch.searchsorted(z_pts, zz).clamp(1, z_pts.shape[-1] - 1)
        node = torch.where(upper, idx, idx - 1)
        z_node = z_pts.gather(-1, node)
        base = torch.where(upper, above.gather(-1, node), below.gather(-1, node))
        # signed: past the outermost node the panel eats into the anchor mass
        start, end = torch.where(upper, zz, z_node), torch.where(upper, z_node, zz)
        return ((base + _panel_integrate(law, start, end)) / Z).clamp(min=tiny)

    def pdf(zz):
        return _law_pdf(law, zz) / Z

    return _tail_newton(z_init, tail_mass, pdf, torch.where(upper, 1 - u, u), upper, tol)


@torch.no_grad()
def sample_stratified(particle, nsamples, *, tol=DEFAULT_TOL):
    """Stratified analogue of particle.sample_outer(nsamples), in the particle's own tilted measure
    -> y of shape (Ns, nsamples). A particle declaring no law falls back to an iid draw."""
    law = particle.stratified_law()
    if law is None:
        return particle.sample_outer(nsamples)[0]

    Ns = law.n_rows
    B = Ns * nsamples
    dev = law.log_weights.device

    # perm assigns strata to slots (it is the shuffle), the uniform jitters within the stratum
    perm = torch.randperm(B, device=dev).double()
    u = (perm + torch.rand(B, device=dev, dtype=torch.float64)) / B

    if law.weight_fn is None:
        # a pooled (R=1) law broadcasts to Ns rows
        log_weights = law.log_weights.expand(Ns, -1).repeat_interleave(nsamples, dim=0)
        conc = law.conc.expand(Ns, -1).repeat_interleave(nsamples, dim=0)
        rate = law.rate.expand(Ns, -1).repeat_interleave(nsamples, dim=0)
        z = mixture_icdf(log_weights, conc, rate, u, tol=tol)
    else:
        # a pooled law solves the whole (B,) batch as one row
        R = law.log_weights.shape[0]
        u_w = u.reshape(1, B) if R == 1 else u.reshape(Ns, nsamples)
        z = _sample_weighted(law, u_w, tol=tol)

    y = _law_y_from_z(law, z.reshape(Ns, nsamples))
    return y.to(law.log_weights.dtype)
