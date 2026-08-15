"""Stratified outer y-sampling for the natgrad Boltzmann solve.

Replaces B iid outer-momentum draws with an equal-mass stratified draw (one jittered point per
1/B-quantile stratum), which keeps every weighted sum S[h] = sum_i h(y_i)/(B q(y_i)) unbiased while
cutting its variance toward O(1/B^3) for smooth integrands.

Every outer-draw law is, in z = kin/T space, q(z) = M(z)*w(z)/Z: a Gamma mixture M times an
optional bounded acceptance weight w in (0,1]. w=None means an exact closed-form CDF; w!=None needs
anchored Gauss-Legendre quadrature (see _weighted_cdf_table/_sample_weighted). Each particle class
declares its law via stratified_law() (see StratifiedLaw); None means "not stratifiable", an iid
fallback. Every slot gets its own one of B equal strata via a random permutation (a 1-D Latin
hypercube) and inverts its own row's law -- unbiased per row regardless of heterogeneity. The
O(tol) inverse-CDF residual is the only bias.
"""

import warnings
from dataclasses import dataclass

import torch

from beans.generator import GammaMixture
from beans.quadrature import get_legendre_nodes_weights

# CDF-residual accuracy of the inverse-CDF solve: a BIAS knob (the sampling density is displaced
# from the outer_log_prob its consumer evaluates by O(tol)), not a variance knob. 1e-6 sits well
# below the solve's own MC accuracy floor.
DEFAULT_TOL = 1e-6

# rate-parameterized Gamma log-density; the mixture's own staticmethod, not a second copy of it
_gamma_log_pdf = GammaMixture._gamma_log_prob


def _safeguarded_newton(z, cdf_fn, pdf_fn, u, iters, tol=1e-13):
    """Bracketing Newton for a monotone CDF: solves cdf_fn(z)=u, pdf_fn=cdf_fn'. Globally convergent.

    Maintains a bracket [lo, hi] from the residual sign; takes a Newton step only when it stays
    inside the bracket, else bisects. While hi is still infinite the upward step is capped at 4x so
    a near-zero pdf cannot fling z past the root. Stops once every element's CDF residual is within
    tol (iters is the safety cap).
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
        ok = (z_newton > lo) & (
            z_newton <= hi
        )  # closed at hi: a converged element has resid>=0 -> hi==z
        z_bounded = torch.where(ok, z_newton, 0.5 * (lo + hi))
        z_unbounded = torch.minimum(
            z_newton, 4.0 * z
        )  # resid<0 here so z_newton>z; just cap growth
        z = torch.where(torch.isfinite(hi), z_bounded, z_unbounded)
    else:  # cap hit without convergence: the O(tol) bias guarantee no longer holds
        if bool(((cdf_fn(z) - u).abs() > tol).any()):
            warnings.warn(
                f"inverse-CDF Newton hit its {iters}-iteration cap; sampling bias may exceed tol",
                stacklevel=3,
            )
    return z


def _wilson_hilferty(conc, rate, u):
    """Approximate Gamma quantile z with P(conc, rate*z) ~ u, elementwise over broadcast shapes.

    The standard-normal quantile through the cube-root variance stabilizer; fp64. Init only --
    every caller either polishes it with Newton or needs no more than quantile-space ordering.
    """
    conc, rate, u = torch.broadcast_tensors(conc, rate, u)
    conc, rate = conc.double(), rate.double()
    u = u.double().clamp(1e-12, 1 - 1e-12)
    t = 2.0 / (9.0 * conc)
    return (conc / rate) * (1.0 - t + torch.special.ndtri(u) * t.sqrt()).clamp(min=1e-4) ** 3


def _align_row_params(log_weights, conc, rate, ref):
    """Pad (..., n_dist) params with singleton axes so they broadcast against ref of ANY rank.

    ref may carry extra trailing axes beyond the row-batch prefix (e.g. panel/tabulation axes);
    those need a singleton inserted before n_dist so unsqueeze(-1) broadcasting lines up the row
    axis instead of colliding with a trailing sample axis. No-op when ref has no extra axes.
    """
    batch_rank = log_weights.ndim - 1
    n_extras = max(0, ref.ndim - batch_rank)
    if n_extras == 0:
        return log_weights, conc, rate
    shape = (*log_weights.shape[:-1], *([1] * n_extras), log_weights.shape[-1])
    return log_weights.reshape(shape), conc.reshape(shape), rate.reshape(shape)


def mixture_cdf(log_weights, conc, rate, z):
    """Mixture CDF F(z) = sum_d pi_d P(c_d, r_d z), broadcasting z (..., 1) over the n_dist axis.

    params (n_dist,) shared across all of z, OR (R, n_dist) one row per leading R-slice of z
    (z may carry extra trailing axes beyond R, e.g. a panel-quadrature axis) -- both broadcast
    against z.unsqueeze(-1) via _align_row_params.
    """
    log_weights, conc, rate = _align_row_params(log_weights, conc, rate, z)
    z = z.unsqueeze(-1)
    return (log_weights.exp() * torch.special.gammainc(conc, rate * z)).sum(-1)


def _mixture_log_pdf(log_weights, conc, rate, z):
    log_weights, conc, rate = _align_row_params(log_weights, conc, rate, z)
    z = z.unsqueeze(-1)
    return torch.logsumexp(log_weights + _gamma_log_pdf(z, conc, rate), dim=-1)


def _gl16_panel_integrate(z_lo, z_hi, integrand_fn):
    """Batched 16-point Gauss-Legendre quadrature of integrand_fn over [z_lo, z_hi], elementwise.

    z_lo, z_hi: any matching shape (...,). integrand_fn maps (..., 16) -> (..., 16) (evaluated at
    the panel's GL nodes). Returns (...,). Exact for the smooth, analytic M(z)*w(z) integrands
    used here (Gamma mixture times a bounded sigmoid/sqrt-ratio weight) to well below tol.
    """
    width = (z_hi - z_lo).unsqueeze(-1)
    # shared cached [0, 1] rule; float64 regardless of the run dtype, as the quadrature always was
    nodes, weights = get_legendre_nodes_weights(16, dtype=torch.float64, device=z_lo.device)
    z = z_lo.unsqueeze(-1) + width * nodes
    return (width * weights * integrand_fn(z)).sum(-1)


def mixture_icdf(log_weights, conc, rate, u, *, init=None, iters=40, tol=1e-13):
    """Mixture quantile z with F(z) = u (safeguarded Newton).

    params are (n_dist,), shared by every element of u, OR (B, n_dist), one row per element of u
    (u must then be (B,)), inverting a different mixture per batch element. tol is the CDF-residual
    convergence target; init defaults to the mixture mean.
    """
    log_weights, conc, rate = log_weights.double(), conc.double(), rate.double()
    log_weights = log_weights - torch.logsumexp(log_weights, dim=-1, keepdim=True)
    pi = log_weights.exp()
    u = u.double().clamp(1e-12, 1 - 1e-12)

    z = (pi * conc / rate).sum(-1).expand_as(u).clone() if init is None else init.double()
    z = z.clamp(min=torch.finfo(torch.float64).tiny)

    def cdf(zz):
        return (pi * torch.special.gammainc(conc, rate * zz.unsqueeze(-1))).sum(-1)

    def pdf(zz):
        return _mixture_log_pdf(log_weights, conc, rate, zz).exp()

    return _safeguarded_newton(z, cdf, pdf, u, iters, tol)


def _twostage_init(log_weights, conc, rate, u):
    """Per-row init for mixture_icdf: (B, n_dist) params, (B,) u -> (B,) z0.

    Batched two-stage point: searchsorted each row's own cumulative component weight at u to pick a
    component, then a raw within-component Wilson-Hilferty quantile. Elementwise, so no B^2 blowup
    when every row differs. Init err ~1e-3 in CDF units -> ~3-6 Newton polish iters.
    """
    log_weights, conc, rate = log_weights.double(), conc.double(), rate.double()
    u = u.double()
    # renormalize once, as mixture_icdf does: the cumulative table below is normalized either way,
    # so an unnormalized pi_d would put the within-component level off by 1/sum(pi)
    log_weights = log_weights - torch.logsumexp(log_weights, dim=-1, keepdim=True)
    pi = log_weights.exp()
    cw = pi.cumsum(-1)
    cw = cw / cw[..., -1:]  # renormalize away the fp round-off in the cumulative sum
    d = torch.searchsorted(cw, u.unsqueeze(-1)).clamp(max=pi.shape[-1] - 1)  # (B, 1)
    lo = torch.cat([torch.zeros_like(cw[..., :1]), cw[..., :-1]], dim=-1)
    lo_d = lo.gather(-1, d).squeeze(-1)
    pi_d = pi.gather(-1, d).squeeze(-1)
    conc_d = conc.gather(-1, d).squeeze(-1)
    rate_d = rate.gather(-1, d).squeeze(-1)
    u_within = (u - lo_d) / pi_d.clamp(min=torch.finfo(torch.float64).tiny)
    return _wilson_hilferty(conc_d, rate_d, u_within)


def _pad_row(x, ref):
    """Reshape a (R,) per-row tensor to broadcast against ref: any rank, leading axis R."""
    return x.reshape(x.shape[0], *([1] * (ref.ndim - 1)))


@dataclass
class StratifiedLaw:
    """Declares an outer-draw law q(z) = M(z)*w(z)/Z in kin/T space (see sample_stratified).

    log_weights/conc/rate: (R, C) Gamma-mixture M, R = 1 (pooled, every batch row shares this law)
    or R = Ns (one law per control point). temperature/mass_T: (R,), the z->y kinematic map
    y = T*sqrt(z*(z+2*mass_T)). weight_fn(z) -> Tensor broadcasting against z (leading axis R): the
    acceptance weight w in (0,1]; None means w==1 (closed-form path). n_rows: the true batch-row
    count (0 -> log_weights.shape[0]); a particle sets this to Ns while slicing its own state to
    R=1 tables when every row provably shares one law, so the sampler can tabulate once and reshape
    the draw back to (Ns, nsamples).
    """

    log_weights: torch.Tensor
    conc: torch.Tensor
    rate: torch.Tensor
    temperature: torch.Tensor
    mass_T: torch.Tensor
    weight_fn: object = None
    y_min: float = 0.0
    n_rows: int = 0


def _law_y_from_z(law, z):
    T, a = _pad_row(law.temperature, z), _pad_row(law.mass_T, z)
    return (T * (z * (z + 2 * a)).sqrt()).clamp(min=law.y_min)


def _law_pdf(law, z):
    # unnormalized q(z) = M(z)*w(z); only the weighted path calls this, so weight_fn is never None
    lp = _mixture_log_pdf(law.log_weights, law.conc, law.rate, z)
    return lp.exp() * law.weight_fn(z)


def _row_quantile_nodes(log_weights, conc, rate, N_tab):
    """N_tab per-row tabulation nodes of the MIXTURE ALONE (ignoring w), nominally spanning CDF
    levels [1e-9, 1-1e-9] (the endpoints double as _weighted_cdf_table's tail anchors).
    (R, n_dist) params -> (R, N_tab) nodes, ascending per row.

    Approximate (_twostage_init) rather than an exact mixture_icdf solve: node placement only sets
    panel resolution, never correctness, since _weighted_cdf_table evaluates the CDF exactly at
    whatever nodes come out.
    """
    R = log_weights.shape[0]
    v = torch.linspace(1e-9, 1 - 1e-9, N_tab, dtype=torch.float64, device=log_weights.device)
    v_flat = v.unsqueeze(0).expand(R, N_tab).reshape(-1)
    lw_flat = log_weights.repeat_interleave(N_tab, dim=0)
    conc_flat = conc.repeat_interleave(N_tab, dim=0)
    rate_flat = rate.repeat_interleave(N_tab, dim=0)
    z_flat = _twostage_init(lw_flat, conc_flat, rate_flat, v_flat)
    return z_flat.reshape(R, N_tab).sort(dim=-1).values


def _interp_inverse_rows(z_pts, F_pts, u):
    """Piecewise-linear inverse of a tabulated monotone CDF: z_pts, F_pts (R, M) ascending per row,
    u (R, K) -> z. u need not be sorted."""
    idx = torch.searchsorted(F_pts, u).clamp(1, z_pts.shape[-1] - 1)
    F_lo, F_hi = F_pts.gather(-1, idx - 1), F_pts.gather(-1, idx)
    z_lo, z_hi = z_pts.gather(-1, idx - 1), z_pts.gather(-1, idx)
    frac = ((u - F_lo) / (F_hi - F_lo).clamp(min=torch.finfo(torch.float64).tiny)).clamp(0.0, 1.0)
    return z_lo + frac * (z_hi - z_lo)


def _weighted_cdf_table(law, N_tab):
    """Anchored panel-quadrature CDF table for q(z) = M(z)*w(z)/Z: (R, N_tab) nodes/cumulative-F
    (unnormalized) and (R,) the normalizer Z. Panels between the nodes integrate M*w via 16-pt
    Gauss-Legendre; the two tail masses beyond the outermost nodes are folded in via a closed-form
    mixture-CDF anchor times w at that endpoint (w varies negligibly over so thin a tail)."""
    z_pts = _row_quantile_nodes(law.log_weights, law.conc, law.rate, N_tab).contiguous()
    panel = _gl16_panel_integrate(z_pts[:, :-1], z_pts[:, 1:], lambda zz: _law_pdf(law, zz))
    F_tab = torch.cat([torch.zeros_like(z_pts[:, :1]), panel.cumsum(-1)], dim=-1)
    F_M_lo = mixture_cdf(law.log_weights, law.conc, law.rate, z_pts[:, 0])
    F_M_hi = mixture_cdf(law.log_weights, law.conc, law.rate, z_pts[:, -1])
    w_lo, w_hi = law.weight_fn(z_pts[:, 0]), law.weight_fn(z_pts[:, -1])
    F_tab = (F_tab + (w_lo * F_M_lo).unsqueeze(-1)).contiguous()
    Z_tab = F_tab[:, -1] + w_hi * (1 - F_M_hi)
    return z_pts, F_tab, Z_tab


def _sample_weighted(law, u, *, N_tab, iters=40, tol=DEFAULT_TOL):
    """Solve q(z)=u row-wise for a weighted law (w != 1), via an anchored GL-quadrature CDF table +
    safeguarded Newton. u: (R, K), one row per law row (R=1 pooled, R=Ns heterogeneous -- see
    sample_stratified)."""
    u = u.clamp(1e-12, 1 - 1e-12)
    z_pts, F_tab, Z_tab = _weighted_cdf_table(law, N_tab)
    Z_col = Z_tab.unsqueeze(-1)
    z_init = _interp_inverse_rows(z_pts, F_tab / Z_col, u)

    def cdf_fn(zz):
        idx = torch.searchsorted(z_pts, zz).clamp(1, z_pts.shape[-1] - 1)
        lo_p, F_lo = z_pts.gather(-1, idx - 1), F_tab.gather(-1, idx - 1)
        return (F_lo + _gl16_panel_integrate(lo_p, zz, lambda t: _law_pdf(law, t))) / Z_col

    def pdf_fn(zz):
        return _law_pdf(law, zz) / Z_col

    return _safeguarded_newton(z_init, cdf_fn, pdf_fn, u, iters, tol)


# Weighted-law tabulation node count. cdf_fn integrates an exact panel from the nearest node at
# every Newton iterate, so this sets init quality and iteration count only -- final accuracy is
# bounded by tol either way. Cost is O(Ns*N_tab*16*n_dist) and dominates the weighted path, so keep
# it no higher than a good init needs.
_WEIGHTED_N_TAB = 64


def stratified_uniforms(B, device=None):
    """The (B,) jittered one-point-per-stratum grid sample_stratified inverts: perm assigns strata to
    slots (IS the shuffle), xi jitters within the assigned stratum. Exposed so a caller can hold one
    grid fixed across several draws (see sample_stratified's `u`)."""
    perm = torch.randperm(B, device=device).double()
    xi = torch.rand(B, device=device, dtype=torch.float64)
    return (perm + xi) / B


@torch.no_grad()
def sample_stratified(particle, nsamples, *, u=None, tol=DEFAULT_TOL):
    """Stratified analogue of particle.sample_outer(nsamples), in the particle's own tilted measure
    -> y of shape (Ns, nsamples); mechanism in the module docstring. A particle declaring no law
    falls back to an iid draw.

    `u` reuses a caller-held (Ns*nsamples,) grid from stratified_uniforms instead of drawing a fresh
    one, so repeated calls differ only through the particle's state -- one grid per particle, never
    shared between species (a shared grid would pair their slots comonotonically)."""
    law = particle.stratified_law()
    if law is None:
        return particle.sample_outer(nsamples)[0]

    Ns = law.n_rows or law.log_weights.shape[0]
    B = Ns * nsamples
    dev = law.log_weights.device

    u = stratified_uniforms(B, dev) if u is None else u.reshape(B).double()

    if law.weight_fn is None:
        # .expand(Ns, -1) is a no-op once the law carries Ns rows; it broadcasts a pooled (R=1)
        # law out to Ns before repeat_interleave.
        log_weights = law.log_weights.expand(Ns, -1).repeat_interleave(nsamples, dim=0)  # (B, C)
        conc = law.conc.expand(Ns, -1).repeat_interleave(nsamples, dim=0)
        rate = law.rate.expand(Ns, -1).repeat_interleave(nsamples, dim=0)
        z_init = _twostage_init(log_weights, conc, rate, u)
        z = mixture_icdf(log_weights, conc, rate, u, init=z_init, tol=tol)
    else:
        # Table rows: R=1 iff the particle emitted a pooled law (see law.n_rows above), else R=Ns
        # (one law per row, correct either way). Pooled solves the whole (B,) batch as one row;
        # per-row keeps the (Ns, nsamples) row-major shape _law_y_from_z already expects.
        R = law.log_weights.shape[0]
        u_w = u.reshape(1, B) if R == 1 else u.reshape(Ns, nsamples)
        z = _sample_weighted(law, u_w, N_tab=_WEIGHTED_N_TAB, tol=tol)

    y = _law_y_from_z(law, z.reshape(Ns, nsamples))
    return y.detach().to(law.log_weights.dtype)
