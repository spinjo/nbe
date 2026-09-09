"""Stratified outer y-sampling for the natgrad Boltzmann solve.

One jittered draw per 1/B-quantile stratum replaces B iid outer-momentum draws, keeping every
weighted sum sum_i h(y_i)/(B q(y_i)) unbiased while cutting its variance from O(1/B) to O(1/B^2).
Each law is q(z) = M(z)*w(z)/Z in z = kin/T: a Gamma mixture M times an optional bounded acceptance
weight w in (0, 1]. w=None inverts the closed-form mixture CDF, otherwise the CDF comes from
anchored Gauss-Legendre panels. A random permutation assigns strata to slots and each slot inverts
its own row's law, so heterogeneous rows stay unbiased. The O(tol) inverse-CDF residual is the only
bias.
"""

import warnings
from dataclasses import dataclass

import torch

from beans.generator import align_row_params, gamma_log_prob, pad_like
from beans.quadrature import get_legendre_nodes_weights

# a bias knob: it displaces the sampling density from the outer_log_prob its consumer evaluates
DEFAULT_TOL = 1e-6


def _safeguarded_newton(z, cdf_fn, pdf_fn, u, iters, tol):
    """Globally convergent bracketing Newton for a monotone cdf_fn(z) = u, with pdf_fn = cdf_fn'.

    A Newton step that would leave the residual-sign bracket [lo, hi] bisects instead; while hi is
    still infinite the upward step is capped at 4x so a near-zero pdf cannot fling z past the root.
    """
    tiny = torch.finfo(torch.float64).tiny
    lo = torch.zeros_like(z)
    hi = torch.full_like(z, float("inf"))
    for _ in range(iters):
        resid = cdf_fn(z) - u
        if bool((resid.abs() <= tol).all()):
            break
        hi = torch.where(resid >= 0, torch.minimum(hi, z), hi)
        lo = torch.where(resid < 0, torch.maximum(lo, z), lo)
        z_newton = z - resid / pdf_fn(z).clamp(min=tiny)
        inside = (z_newton > lo) & (z_newton <= hi)  # closed at hi: a converged element has hi==z
        z_bounded = torch.where(inside, z_newton, 0.5 * (lo + hi))
        z_unbounded = torch.minimum(z_newton, 4.0 * z)
        z = torch.where(torch.isfinite(hi), z_bounded, z_unbounded)
    else:  # cap hit: the O(tol) bias guarantee no longer holds
        if bool(((cdf_fn(z) - u).abs() > tol).any()):
            warnings.warn(
                f"inverse-CDF Newton hit its {iters}-iteration cap; sampling bias may exceed tol",
                stacklevel=3,
            )
    return z


def mixture_cdf(log_weights, conc, rate, z):
    """Mixture CDF F(z) = sum_d pi_d P(c_d, r_d z), broadcasting z (..., 1) over the n_dist axis.

    params are (n_dist,) shared across all of z, or (R, n_dist) one row per leading R-slice of z.
    """
    log_weights, conc, rate = align_row_params(log_weights, conc, rate, z)
    z = z.unsqueeze(-1)
    return (log_weights.exp() * torch.special.gammainc(conc, rate * z)).sum(-1)


def _mixture_log_pdf(log_weights, conc, rate, z):
    log_weights, conc, rate = align_row_params(log_weights, conc, rate, z)
    z = z.unsqueeze(-1)
    return torch.logsumexp(log_weights + gamma_log_prob(z, conc, rate), dim=-1)


def _twostage_init(log_weights, conc, rate, u):
    """Approximate mixture quantile, close enough to start Newton from: searchsorted each row's
    cumulative component weights at u to pick a component, then that component's Wilson-Hilferty
    Gamma quantile. (..., n_dist) params and (...,) u -> (...,) z, elementwise."""
    log_weights, conc, rate = log_weights.double(), conc.double(), rate.double()
    u = u.double()
    # an unnormalized pi_d would put the within-component level off by 1/sum(pi)
    log_weights = log_weights - torch.logsumexp(log_weights, dim=-1, keepdim=True)
    pi = log_weights.exp()
    cw = pi.cumsum(-1)
    cw = cw / cw[..., -1:]  # renormalize away the fp round-off in the cumulative sum
    d = torch.searchsorted(cw, u.unsqueeze(-1)).clamp(max=pi.shape[-1] - 1)
    lo = torch.cat([torch.zeros_like(cw[..., :1]), cw[..., :-1]], dim=-1)
    lo_d = lo.gather(-1, d).squeeze(-1)
    pi_d = pi.gather(-1, d).squeeze(-1)
    conc_d = conc.gather(-1, d).squeeze(-1)
    rate_d = rate.gather(-1, d).squeeze(-1)
    u_within = (u - lo_d) / pi_d.clamp(min=torch.finfo(torch.float64).tiny)
    u_within = u_within.clamp(1e-12, 1 - 1e-12)
    t = 2.0 / (9.0 * conc_d)
    shape = (1.0 - t + torch.special.ndtri(u_within) * t.sqrt()).clamp(min=1e-4)
    return (conc_d / rate_d) * shape**3


def mixture_icdf(log_weights, conc, rate, u, *, iters=40, tol):
    """Mixture quantile z with F(z) = u, by safeguarded Newton to a CDF residual of tol. params are
    (n_dist,), shared by every element of a (B,) u, or (B, n_dist), one mixture per element."""
    rows = tuple(t.expand(*u.shape, -1) for t in (log_weights, conc, rate))
    z = _twostage_init(*rows, u).clamp(min=torch.finfo(torch.float64).tiny)

    log_weights, conc, rate = log_weights.double(), conc.double(), rate.double()
    log_weights = log_weights - torch.logsumexp(log_weights, dim=-1, keepdim=True)
    u = u.double().clamp(1e-12, 1 - 1e-12)

    def cdf(zz):
        return mixture_cdf(log_weights, conc, rate, zz)

    def pdf(zz):
        return _mixture_log_pdf(log_weights, conc, rate, zz).exp()

    return _safeguarded_newton(z, cdf, pdf, u, iters, tol)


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
    Approximate, since node placement sets panel resolution only."""
    R, C = log_weights.shape
    v = torch.linspace(1e-9, 1 - 1e-9, N_tab, dtype=torch.float64, device=log_weights.device)
    rows = tuple(t.unsqueeze(1).expand(R, N_tab, C) for t in (log_weights, conc, rate))
    return _twostage_init(*rows, v.repeat(R, 1)).sort(dim=-1).values


def _interp_inverse_rows(z_pts, F_pts, u):
    """Piecewise-linear inverse of a tabulated monotone CDF: z_pts, F_pts (R, M) ascending per row,
    u (R, K) unsorted -> z."""
    idx = torch.searchsorted(F_pts, u).clamp(1, z_pts.shape[-1] - 1)
    F_lo, F_hi = F_pts.gather(-1, idx - 1), F_pts.gather(-1, idx)
    z_lo, z_hi = z_pts.gather(-1, idx - 1), z_pts.gather(-1, idx)
    frac = ((u - F_lo) / (F_hi - F_lo).clamp(min=torch.finfo(torch.float64).tiny)).clamp(0.0, 1.0)
    return z_lo + frac * (z_hi - z_lo)


def _weighted_cdf_table(law, N_tab):
    """Anchored panel-quadrature CDF table for q(z) = M(z)*w(z)/Z: (R, N_tab) nodes and cumulative
    unnormalized F, plus the (R,) normalizer Z. The tail masses beyond the outermost nodes come from
    a closed-form mixture-CDF anchor times w there, which varies negligibly over so thin a tail."""
    z_pts = _row_quantile_nodes(law.log_weights, law.conc, law.rate, N_tab)
    panel = _panel_integrate(law, z_pts[:, :-1], z_pts[:, 1:])
    F_tab = torch.cat([torch.zeros_like(z_pts[:, :1]), panel.cumsum(-1)], dim=-1)
    F_M_lo = mixture_cdf(law.log_weights, law.conc, law.rate, z_pts[:, 0])
    F_M_hi = mixture_cdf(law.log_weights, law.conc, law.rate, z_pts[:, -1])
    w_lo, w_hi = law.weight_fn(z_pts[:, 0]), law.weight_fn(z_pts[:, -1])
    F_tab = F_tab + (w_lo * F_M_lo).unsqueeze(-1)
    Z_tab = F_tab[:, -1] + w_hi * (1 - F_M_hi)
    return z_pts, F_tab, Z_tab


def _sample_weighted(law, u, *, N_tab=64, iters=40, tol=DEFAULT_TOL):
    """Solve q(z) = u row-wise for a weighted law, via an anchored quadrature CDF table then Newton.

    u is (R, K), one row per law row. N_tab sets the Newton start and hence the iteration count,
    never the final accuracy, which tol bounds either way; it also dominates this path's cost."""
    u = u.clamp(1e-12, 1 - 1e-12)
    z_pts, F_tab, Z_tab = _weighted_cdf_table(law, N_tab)
    Z_col = Z_tab.unsqueeze(-1)
    z_init = _interp_inverse_rows(z_pts, F_tab / Z_col, u)

    def cdf_fn(zz):
        idx = torch.searchsorted(z_pts, zz).clamp(1, z_pts.shape[-1] - 1)
        lo_p, F_lo = z_pts.gather(-1, idx - 1), F_tab.gather(-1, idx - 1)
        return (F_lo + _panel_integrate(law, lo_p, zz)) / Z_col

    def pdf_fn(zz):
        return _law_pdf(law, zz) / Z_col

    return _safeguarded_newton(z_init, cdf_fn, pdf_fn, u, iters, tol)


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
        # expand is a no-op once the law carries Ns rows; it broadcasts a pooled (R=1) law out to Ns
        log_weights = law.log_weights.expand(Ns, -1).repeat_interleave(nsamples, dim=0)
        conc = law.conc.expand(Ns, -1).repeat_interleave(nsamples, dim=0)
        rate = law.rate.expand(Ns, -1).repeat_interleave(nsamples, dim=0)
        z = mixture_icdf(log_weights, conc, rate, u, tol=tol)
    else:
        # a pooled law solves the whole (B,) batch as one row; a per-row one keeps the
        # (Ns, nsamples) row-major shape _law_y_from_z already expects
        R = law.log_weights.shape[0]
        u_w = u.reshape(1, B) if R == 1 else u.reshape(Ns, nsamples)
        z = _sample_weighted(law, u_w, tol=tol)

    y = _law_y_from_z(law, z.reshape(Ns, nsamples))
    return y.to(law.log_weights.dtype)
