"""Stratified outer y-sampling for the natgrad Boltzmann solve.

Replaces B iid outer-momentum draws with an equal-mass stratified draw (one jittered point
per 1/B-quantile stratum), which keeps every weighted sum S[h] = sum_i h(y_i)/(B q(y_i))
unbiased while cutting its variance toward O(1/B^3) for smooth integrands. sample_stratified
draws each row's law by inverse CDF (safeguarded Newton to CDF residual <= tol) and returns
(y, log_q) with log_q == get_log_prob(y); the O(tol) inversion residual is the only bias.

Every outer-draw law is, in z = kin/T space, q(z) = M(z)*w(z)/Z: a Gamma mixture M times an
optional bounded acceptance weight w in (0,1] (w=None means an exact closed-form CDF; w!=None
needs anchored Gauss-Legendre quadrature, see _weighted_cdf_table/_sample_weighted). Each
particle class declares its law via stratified_law() (see StratifiedLaw); None means "not
stratifiable", an iid fallback. Rows sharing one law are pooled into a single stratified draw
of B = Ns*nsamples points; heterogeneous rows each get their own one of B equal strata via a
random permutation (a 1-D Latin hypercube) and invert their own row's law -- unbiased per row
regardless of heterogeneity.
"""

import warnings
from dataclasses import dataclass

import torch

# Fixed 16-point Gauss-Legendre rule on [-1, 1] (standard tabulated abscissas/weights),
# used to integrate the WEIGHTED laws (fermion Pauli acceptance, equilibrium envelope
# acceptance A(z)) whose CDF has no closed form -- see _gl16_panel_integrate.
_GL16_NODES = torch.tensor(
    [
        -0.9894009349916499,
        -0.9445750230732326,
        -0.8656312023878318,
        -0.7554044083550030,
        -0.6178762444026438,
        -0.4580167776572274,
        -0.2816035507792589,
        -0.0950125098376374,
        0.0950125098376374,
        0.2816035507792589,
        0.4580167776572274,
        0.6178762444026438,
        0.7554044083550030,
        0.8656312023878318,
        0.9445750230732326,
        0.9894009349916499,
    ],
    dtype=torch.float64,
)
_GL16_WEIGHTS = torch.tensor(
    [
        0.0271524594117541,
        0.0622535239386479,
        0.0951585116824928,
        0.1246289712555339,
        0.1495959888165767,
        0.1691565193950025,
        0.1826034150449236,
        0.1894506104550685,
        0.1894506104550685,
        0.1826034150449236,
        0.1691565193950025,
        0.1495959888165767,
        0.1246289712555339,
        0.0951585116824928,
        0.0622535239386479,
        0.0271524594117541,
    ],
    dtype=torch.float64,
)

# CDF-residual accuracy of the inverse-CDF solve. Inversion error shifts the actual sampling
# density away from the reported log_q by O(tol) -- a BIAS knob, not a variance knob (measured
# rel. bias ~4e-4 at tol=1e-2, ~1e-7 at 1e-6). 1e-6 stays well below the solve's MC accuracy
# floor (~1e-4); convergence is quadratic so tightening costs ~1 Newton iteration per 2 digits.
DEFAULT_TOL = 1e-6


def stratified_uniforms(B, *, generator=None, device=None, dtype=torch.float64):
    """(B,) sorted jittered grid u_j = (j + xi_j)/B, xi_j ~ U(0,1) iid. One point per stratum."""
    j = torch.arange(B, device=device, dtype=dtype)
    xi = torch.rand(B, generator=generator, device=device, dtype=dtype)
    return (j + xi) / B


def systematic_counts(weights, B, *, generator=None):
    """Systematic sampling of a categorical: (n_dist,) int counts, sum B, with E[n_d] = B*w_d.

    One shared uniform xi places B evenly-spaced probes (k+xi)/B against cumsum(w); n_d is the
    number of probes landing in component d's interval, so n_d in {floor(B w_d), ceil(B w_d)}.
    """
    weights = weights / weights.sum()
    cw = torch.cumsum(weights, dim=-1)
    xi = torch.rand((), generator=generator, device=weights.device, dtype=weights.dtype)
    probes = (torch.arange(B, device=weights.device, dtype=weights.dtype) + xi) / B
    idx = torch.searchsorted(cw, probes, right=True).clamp(max=weights.shape[-1] - 1)
    return torch.bincount(idx, minlength=weights.shape[-1])


def _gamma_log_pdf(z, conc, rate):
    # rate-parameterized Gamma log-density (matches GammaMixture._gamma_log_prob)
    return conc * rate.log() - torch.lgamma(conc) + (conc - 1) * z.log() - rate * z


def _safeguarded_newton(z, cdf_fn, pdf_fn, u, iters, tol=1e-13, lo=None, hi=None):
    """Bracketing Newton for a monotone CDF: solves cdf_fn(z)=u, pdf_fn=cdf_fn'. Globally convergent.

    Maintains a bracket [lo, hi] from the residual sign; takes a Newton step only when it stays
    inside the bracket, else bisects. While hi is still infinite the upward step is capped at 4x
    so a near-zero pdf cannot fling z past the root. Stops once every element's CDF residual is
    within tol (iters is the safety cap). lo/hi optionally seed a tighter starting bracket than
    the default [0, inf]; this only changes the iteration path, never the root, so it is bias-free.
    """
    tiny = torch.finfo(torch.float64).tiny
    lo = torch.zeros_like(z) if lo is None else lo
    hi = torch.full_like(z, float("inf")) if hi is None else hi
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
    else:  # cap hit without convergence: O(tol) bias guarantee no longer holds silently -> warn
        worst = (
            float((cdf_fn(z) - u).abs().max()) if iters > 0 else 0.0
        )  # iters=0 = init-only, no claim
        if worst > tol:
            warnings.warn(
                f"_safeguarded_newton: iteration cap {iters} reached at CDF residual "
                f"{worst:.1e} > tol {tol:.1e}; sampling bias may exceed O(tol)",
                stacklevel=2,
            )
    return z


def gamma_icdf(conc, rate, u, *, iters=40, tol=1e-13):
    """Single-Gamma quantile z with P(conc, rate*z) = u, elementwise over broadcast shapes.

    Wilson-Hilferty initializer + safeguarded Newton on the regularized lower incomplete gamma.
    fp64; robust across the full conc/rate clamp range and u in (0, 1).
    """
    conc, rate, u = torch.broadcast_tensors(conc, rate, u)
    conc, rate = conc.double(), rate.double()
    u = u.double().clamp(1e-12, 1 - 1e-12)
    # Wilson-Hilferty: standard-normal quantile through the cube-root variance-stabilizer.
    t = 2.0 / (9.0 * conc)
    z = (conc / rate) * (1.0 - t + torch.special.ndtri(u) * t.sqrt()).clamp(min=1e-4) ** 3
    return _safeguarded_newton(
        z,
        lambda z: torch.special.gammainc(conc, rate * z),
        lambda z: _gamma_log_pdf(z, conc, rate).exp(),
        u,
        iters,
        tol,
    )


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
    half = 0.5 * (z_hi - z_lo)
    mid = 0.5 * (z_hi + z_lo)
    nodes = _GL16_NODES.to(device=z_lo.device)
    weights = _GL16_WEIGHTS.to(device=z_lo.device)
    z = mid.unsqueeze(-1) + half.unsqueeze(-1) * nodes
    return (half.unsqueeze(-1) * weights * integrand_fn(z)).sum(-1)


def _solve_half(mask, target, complementary, z, log_weights, pi, conc, rate, per_row, iters, tol):
    """Invert one tail of the mixture over the masked elements (see mixture_icdf).

    complementary=False solves F(z)=u via gammainc; True solves the increasing -Fc(z)=-(1-u)
    via gammaincc, so the deep upper tail keeps full precision. per_row selects each masked
    element's own param row, so the cdf/pdf closures never mix different rows' mixtures.
    """
    if per_row:
        log_weights, pi, conc, rate = log_weights[mask], pi[mask], conc[mask], rate[mask]
    pdf = lambda zz: _mixture_log_pdf(log_weights, conc, rate, zz).exp()  # noqa: E731
    if complementary:
        cdf = lambda zz: -(pi * torch.special.gammaincc(conc, rate * zz.unsqueeze(-1))).sum(-1)  # noqa: E731
    else:
        cdf = lambda zz: (pi * torch.special.gammainc(conc, rate * zz.unsqueeze(-1))).sum(-1)  # noqa: E731
    return _safeguarded_newton(z[mask], cdf, pdf, target, iters, tol)


def mixture_icdf(log_weights, conc, rate, u, *, one_minus_u=None, init=None, iters=40, tol=1e-13):
    """Mixture quantile z with F(z) = u (safeguarded Newton).

    params are (n_dist,), shared by every element of u, OR (B, n_dist), one row per element of
    u (u must then be (B,)), inverting a different mixture per batch element.

    The batch is split at u = 1/2: the lower part solves F(z)=u via gammainc, the upper part
    solves the complementary Fc(z)=1-u via gammaincc, so neither tail loses precision to
    cancellation. Pass one_minus_u when the caller knows 1-u exactly (stratified grids do) to
    keep full precision in the deep upper tail. tol is the CDF-residual convergence target.
    """
    log_weights, conc, rate = log_weights.double(), conc.double(), rate.double()
    pi = log_weights.exp()
    u = u.double().clamp(1e-12, 1 - 1e-12)
    omu = (1.0 - u) if one_minus_u is None else one_minus_u.double().clamp(1e-12, 1 - 1e-12)
    per_row = pi.dim() == u.dim() + 1  # (B, n_dist) params, one row per u-element

    if init is None:
        mean = (pi * conc / rate).sum(-1)  # E[z]; refined by the solve
        z = mean.expand_as(u).clone().clamp(min=torch.finfo(torch.float64).tiny)
    else:
        z = init.double().clamp(min=torch.finfo(torch.float64).tiny)

    # Both branches always run (empty masks are cheap no-ops) so no .any() sync is needed to
    # gate them; the lower/upper split is precision, not a control-flow decision.
    out = z.clone()
    lower = u <= 0.5
    out[lower] = _solve_half(
        lower, u[lower], False, z, log_weights, pi, conc, rate, per_row, iters, tol
    )
    upper = ~lower
    out[upper] = _solve_half(
        upper, -omu[upper], True, z, log_weights, pi, conc, rate, per_row, iters, tol
    )
    return out


def _rows_identical(gen_params):
    """True iff every row of gen_params is the same. stride(0)==0 (an expand()-view of one shared
    row -- the direct-params march case) proves it from tensor metadata with no GPU sync; only a
    genuinely materialized multi-row tensor falls through to the syncing torch.equal check."""
    if gen_params.shape[0] == 1 or gen_params.stride(0) == 0:
        return True
    return bool(torch.equal(gen_params, gen_params[:1].expand_as(gen_params)))


def _interp_inverse(z_pts, F_pts, u):
    """Piecewise-linear inverse of a tabulated monotone CDF (both ascending): z with F(z) ~ u.

    u need not be sorted -- searchsorted queries independently per element.
    """
    idx = torch.searchsorted(F_pts, u).clamp(1, z_pts.shape[0] - 1)
    frac = (u - F_pts[idx - 1]) / (F_pts[idx] - F_pts[idx - 1]).clamp(
        min=torch.finfo(torch.float64).tiny
    )
    return z_pts[idx - 1] + frac.clamp(0.0, 1.0) * (z_pts[idx] - z_pts[idx - 1])


def _wh_nodes(log_weights, conc, rate, B, dev):
    """B CDF-tabulation nodes: systematic component allocation + raw Wilson-Hilferty quantiles.

    ~Equidistributed in mixture-quantile space, which is all the tabulation needs -- the CDF is
    evaluated exactly (gammainc) at whatever nodes this returns, so node placement only affects
    init quality, never correctness.
    """
    counts = systematic_counts(log_weights.exp(), B)
    conc_rep = torch.repeat_interleave(conc, counts)
    rate_rep = torch.repeat_interleave(rate, counts)
    n_rep = torch.repeat_interleave(counts, counts)  # component size for each slot
    offset = torch.repeat_interleave(counts.cumsum(0) - counts, counts)  # component start index
    local = torch.arange(B, device=dev) - offset  # 0..n_d-1 within component
    xi = torch.rand(B, device=dev, dtype=conc.dtype)
    u_within = (local + xi) / n_rep  # one jittered point per within-component stratum
    return gamma_icdf(conc_rep, rate_rep, u_within, iters=0)


def _twostage_init(log_weights, conc, rate, u):
    """Per-row init for mixture_icdf: (B, n_dist) params, (B,) u -> (B,) z0.

    Batched two-stage point: searchsorted each row's own cumulative component weight at u to
    pick a component, then a raw within-component Wilson-Hilferty quantile (gamma_icdf iters=0).
    Unlike _wh_nodes (which tabulates one SHARED cdf for the self-grid), this is elementwise --
    no B^2 blowup when every row differs. Init err ~1e-3 in CDF units -> ~3-6 Newton polish iters.
    """
    pi = log_weights.exp()
    cw = pi.cumsum(-1)
    cw = cw / cw[..., -1:]  # renormalize: unpack's softmax clamp can leave sum slightly off 1
    d = torch.searchsorted(cw, u.unsqueeze(-1)).clamp(max=pi.shape[-1] - 1)  # (B, 1)
    lo = torch.cat([torch.zeros_like(cw[..., :1]), cw[..., :-1]], dim=-1)
    lo_d = lo.gather(-1, d).squeeze(-1)
    pi_d = pi.gather(-1, d).squeeze(-1)
    conc_d = conc.gather(-1, d).squeeze(-1)
    rate_d = rate.gather(-1, d).squeeze(-1)
    u_within = ((u - lo_d) / pi_d.clamp(min=torch.finfo(torch.float64).tiny)).clamp(
        1e-12, 1 - 1e-12
    )
    return gamma_icdf(conc_d, rate_d, u_within, iters=0)


def pad_row(x, ref):
    """Reshape a (R,) per-row tensor to broadcast against ref: any rank, leading axis R."""
    return x.reshape(x.shape[0], *([1] * (ref.ndim - 1)))


@dataclass
class StratifiedLaw:
    """Declares an outer-draw law q(z) = M(z)*w(z)/Z in kin/T space (see sample_stratified).

    log_weights/conc/rate: (R, C) Gamma-mixture M, R = 1 (pooled, every batch row shares this
    law) or R = Ns (one law per control point). temperature/mass_T: (R,), the z->y kinematic
    map y = T*sqrt(z*(z+2*mass_T)). weight_fn(z) -> Tensor broadcasting against z (leading axis
    R): the acceptance weight w in (0,1]; None means w==1 (closed-form path). extra_row_tensors:
    additional (R,...) tensors weight_fn depends on, included so the rows-identical check also
    sees any row split the mixture tables alone don't show. n_rows: the true batch-row count
    (0 -> log_weights.shape[0]); a particle sets this to Ns while slicing its own state to R=1
    tables when every row provably shares one law, so the sampler can tabulate once and reshape
    the draw back to (Ns, nsamples).
    """

    log_weights: torch.Tensor
    conc: torch.Tensor
    rate: torch.Tensor
    temperature: torch.Tensor
    mass_T: torch.Tensor
    weight_fn: object = None
    y_min: float = 0.0
    extra_row_tensors: tuple = ()
    n_rows: int = 0


def _law_rows_identical(law):
    return all(
        _rows_identical(t)
        for t in (
            law.log_weights,
            law.conc,
            law.rate,
            law.temperature,
            law.mass_T,
            *law.extra_row_tensors,
        )
    )


def _law_y_from_z(law, z):
    T, a = pad_row(law.temperature, z), pad_row(law.mass_T, z)
    return (T * (z * (z + 2 * a)).sqrt()).clamp(min=law.y_min)


def _row_quantile_nodes(log_weights, conc, rate, N_tab):
    """N_tab per-row quantile nodes of the MIXTURE ALONE (ignoring w), spanning CDF levels
    [1e-9, 1-1e-9] (endpoints double as _weighted_cdf_table's tail anchors). (R, n_dist) params
    -> (R, N_tab) nodes, ascending per row.

    Uses the cheap approximate _twostage_init rather than an exact mixture_icdf solve -- node
    placement only affects panel resolution, never correctness, since _weighted_cdf_table
    evaluates the CDF exactly at whatever nodes come out. Endpoints still get an exact solve
    (2*R inversions, negligible) so the tail-anchor levels are hit precisely.
    """
    R = log_weights.shape[0]
    v = torch.linspace(1e-9, 1 - 1e-9, N_tab, dtype=torch.float64, device=log_weights.device)
    v_flat = v.unsqueeze(0).expand(R, N_tab).reshape(-1)
    lw_flat = log_weights.repeat_interleave(N_tab, dim=0)
    conc_flat = conc.repeat_interleave(N_tab, dim=0)
    rate_flat = rate.repeat_interleave(N_tab, dim=0)
    z_flat = _twostage_init(lw_flat, conc_flat, rate_flat, v_flat)
    z = z_flat.reshape(R, N_tab).sort(dim=-1).values
    lo = mixture_icdf(log_weights, conc, rate, v[0].expand(R), tol=1e-10).unsqueeze(-1)
    hi = mixture_icdf(log_weights, conc, rate, v[-1].expand(R), tol=1e-10).unsqueeze(-1)
    z = torch.cat([lo, z[:, 1:-1].clamp(min=lo, max=hi), hi], dim=-1)
    return z


def _interp_inverse_rows(z_pts, F_pts, u):
    """Per-row analogue of _interp_inverse: z_pts, F_pts (R, M) ascending per row, u (R, K) -> z."""
    idx = torch.searchsorted(F_pts, u).clamp(1, z_pts.shape[-1] - 1)
    F_lo, F_hi = F_pts.gather(-1, idx - 1), F_pts.gather(-1, idx)
    z_lo, z_hi = z_pts.gather(-1, idx - 1), z_pts.gather(-1, idx)
    frac = ((u - F_lo) / (F_hi - F_lo).clamp(min=torch.finfo(torch.float64).tiny)).clamp(0.0, 1.0)
    return z_lo + frac * (z_hi - z_lo)


def _weighted_cdf_table(law, N_tab):
    """Anchored panel-quadrature CDF table for q(z) = M(z)*w(z)/Z: (R, N_tab) nodes/cumulative-F
    (unnormalized) and (R,) the normalizer Z. Nodes are exact mixture quantiles
    (_row_quantile_nodes); panels between them integrate M*w via 16-pt Gauss-Legendre. The two
    tail masses beyond the outermost nodes are folded in via a closed-form mixture-CDF anchor
    times w at that endpoint (w varies negligibly over a <1e-9 mass tail)."""
    z_pts = _row_quantile_nodes(law.log_weights, law.conc, law.rate, N_tab).contiguous()

    def pdf_w(zz):
        lp = _mixture_log_pdf(law.log_weights, law.conc, law.rate, zz)
        return lp.exp() * law.weight_fn(zz)

    panel = _gl16_panel_integrate(z_pts[:, :-1], z_pts[:, 1:], pdf_w)
    F_tab = torch.cat([torch.zeros_like(z_pts[:, :1]), panel.cumsum(-1)], dim=-1)
    F_M_lo = mixture_cdf(law.log_weights, law.conc, law.rate, z_pts[:, 0])
    F_M_hi = mixture_cdf(law.log_weights, law.conc, law.rate, z_pts[:, -1])
    w_lo, w_hi = law.weight_fn(z_pts[:, 0]), law.weight_fn(z_pts[:, -1])
    F_tab = (F_tab + (w_lo * F_M_lo).unsqueeze(-1)).contiguous()
    Z_tab = F_tab[:, -1] + w_hi * (1 - F_M_hi)
    return z_pts, F_tab, Z_tab


def _sample_weighted(law, u, *, N_tab, iters=40, tol=DEFAULT_TOL):
    """Solve q(z)=u row-wise for a weighted law (w != 1), via anchored GL-quadrature CDF tables +
    safeguarded Newton. u: (R, K), one row per law row (R=1 pooled, R=Ns heterogeneous -- see
    sample_stratified). No closed-form complementary tail here (unlike mixture_icdf's gammainc/
    gammaincc split), so this solves F(z)=u directly for every u.

    The Newton polish is warm-started from an EXACT panel bracket [z_pts[k-1], z_pts[k]] of the
    same monotone cdf_fn, so this changes only the iteration path, never the fixed point --
    bias-free. It also replaces the default hi=inf bracket, so the unbounded-growth branch of
    _safeguarded_newton never fires here.
    """
    u = u.clamp(1e-12, 1 - 1e-12)
    z_pts, F_tab, Z_tab = _weighted_cdf_table(law, N_tab)
    Z_col = Z_tab.unsqueeze(-1)
    Fn = F_tab / Z_col
    z_init = _interp_inverse_rows(z_pts, Fn, u)

    n_pts = z_pts.shape[-1]
    k = torch.searchsorted(Fn, u)
    lo = torch.where(k > 0, z_pts.gather(-1, (k - 1).clamp(min=0)), z_pts.new_zeros(()))
    hi = torch.where(
        k < n_pts, z_pts.gather(-1, k.clamp(max=n_pts - 1)), z_pts.new_full((), float("inf"))
    )

    def pdf_w(zz):
        lp = _mixture_log_pdf(law.log_weights, law.conc, law.rate, zz)
        return lp.exp() * law.weight_fn(zz)

    def cdf_fn(zz):
        idx = torch.searchsorted(z_pts, zz).clamp(1, z_pts.shape[-1] - 1)
        lo_p, F_lo = z_pts.gather(-1, idx - 1), F_tab.gather(-1, idx - 1)
        return (F_lo + _gl16_panel_integrate(lo_p, zz, pdf_w)) / Z_col

    def pdf_fn(zz):
        return pdf_w(zz) / Z_col

    return _safeguarded_newton(z_init, cdf_fn, pdf_fn, u, iters, tol, lo=lo, hi=hi)


# Weighted-law tabulation node count: fixed, NOT scaled down for large Ns. cdf_fn evaluates an
# exact panel integral from the nearest node at every Newton iterate, so N_tab governs only init
# quality and iteration count, not final accuracy (bounded by tol regardless of N_tab; measured
# table CDF error ~1e-6 at N_tab=16, ~1e-8 at 64). Cost is O(Ns*N_tab*16*n_dist), dominating the
# whole weighted path, so this is kept no higher than a good init needs (a 256-node table can OOM
# a memory-constrained GPU at Ns~1000, n_dist~10).
_WEIGHTED_N_TAB = 64

# measure -> tilt power p (g_p = y^2*E^(p-1)*f); mirrors beans.particle.G_MEASURE_POWERS. Duplicated
# (not imported) to avoid a particle.py <-> stratified.py circular import -- particle.py already
# imports StratifiedLaw/_rows_identical from this module; test_stratified asserts the two stay
# in sync.
_MEASURE_POWERS = {"eta": 0, "number": 1, "energy": 2}


@torch.no_grad()
def sample_stratified(particle, nsamples, *, measure="eta", tol=DEFAULT_TOL):
    """Stratified analogue of particle.sample(nsamples) / sample_outer(nsamples, power=p) (measure
    "eta"/"number"/"energy" -> p=0/1/2) -> (y, log_q), shape (Ns, nsamples).

    particle.stratified_law(measure) declares q(z) = M(z)*w(z)/Z in kin/T space (None -> not
    stratifiable, iid fallback; see StratifiedLaw). A random permutation assigns each of the
    B = Ns*nsamples batch slots its own one of B equal strata (also serves as the shuffle),
    jittered within the stratum, then inverted through the law's CDF:
      - w==None (exact closed form): rows-identical pools into one shared CDF table; heterogeneous
        rows each invert their own row's exact CDF -- a 1-D Latin hypercube, unbiased per row.
      - w!=None (no closed form, e.g. fermion/equilibrium acceptance): solved via an anchored
        panel Gauss-Legendre CDF table + Newton polish (_sample_weighted). Table rows are R=1
        (pooled) iff the particle sliced its own state to row 0 before building weight_fn (see
        law.n_rows), else R=Ns (one law per row). No iid fallback for this case.
    log_q is the law's density at the actual drawn points (== get_log_prob/outer_log_prob), so
    downstream Fisher weights stay unbiased up to the O(tol) inversion residual.
    """
    assert measure in _MEASURE_POWERS, f"unknown stratified measure {measure!r}"
    law = particle.stratified_law(measure)
    if law is None:
        particle._warn_once(
            f"sample_stratified: {type(particle).__name__} has no stratified_law "
            f"(measure={measure!r}) -> iid fallback"
        )
        if measure == "eta":
            return particle.sample(nsamples)
        return particle.sample_outer(nsamples, power=_MEASURE_POWERS[measure])

    Ns = law.n_rows or law.log_weights.shape[0]
    B = Ns * nsamples
    dev = law.log_weights.device

    # perm assigns strata to slots (IS the shuffle); xi jitters within the assigned stratum.
    perm = torch.randperm(B, device=dev).double()
    xi = torch.rand(B, device=dev, dtype=torch.float64)
    u = (perm + xi) / B
    omu = (B - perm - xi) / B  # exact 1-u, avoids tail cancellation in the gammaincc branch

    rows_identical = _law_rows_identical(law)
    if law.weight_fn is None:
        if rows_identical:
            # Tabulate the mixture CDF at B Wilson-Hilferty nodes (self-scaling grid, ~equidistributed
            # in quantile space), interp-invert for the init, Newton-polish (~1-2 iters).
            log_weights, conc, rate = (
                law.log_weights[0],
                law.conc[0],
                law.rate[0],
            )  # (C,) shared row
            z_pts = _wh_nodes(log_weights, conc, rate, B, dev).sort().values
            F_pts = mixture_cdf(log_weights, conc, rate, z_pts)
            z_init = _interp_inverse(z_pts, F_pts, u)
            z = mixture_icdf(log_weights, conc, rate, u, one_minus_u=omu, init=z_init, tol=tol)
        else:
            # .expand(Ns, -1) is a no-op when the law already carries Ns rows; it only matters
            # for a pooled (R=1) law forced down this branch (e.g. by an _rows_identical mock in
            # tests) -- broadcasts the one shared row out to Ns before repeat_interleave.
            log_weights = law.log_weights.expand(Ns, -1).repeat_interleave(
                nsamples, dim=0
            )  # -> (B, C)
            conc = law.conc.expand(Ns, -1).repeat_interleave(nsamples, dim=0)
            rate = law.rate.expand(Ns, -1).repeat_interleave(nsamples, dim=0)
            z_init = _twostage_init(log_weights, conc, rate, u)
            z = mixture_icdf(log_weights, conc, rate, u, one_minus_u=omu, init=z_init, tol=tol)
        z = z.reshape(Ns, nsamples)
    else:
        # Weighted-law table rows: R=1 iff the particle emitted a pooled law (see law.n_rows
        # above), else R=Ns (one law per row, correct either way -- see the docstring). Pooled
        # solves the whole (B,) batch as one row; per-row keeps the (Ns, nsamples) row-major shape
        # both _sample_weighted and _law_y_from_z already expect.
        R = law.log_weights.shape[0]
        u_w = u.reshape(1, B) if R == 1 else u.reshape(Ns, nsamples)
        z = _sample_weighted(law, u_w, N_tab=_WEIGHTED_N_TAB, tol=tol).reshape(Ns, nsamples)

    y = _law_y_from_z(law, z).detach().to(law.log_weights.dtype)
    log_q = (
        particle.get_log_prob(y)
        if measure == "eta"
        else particle.outer_log_prob(y, power=_MEASURE_POWERS[measure])
    )
    return y, log_q.detach()
