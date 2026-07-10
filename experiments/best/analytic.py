"""BEST paper Sec. IV semi-analytical 2->2 collision-rate benchmark (constant |M|^2, equal masses
m1=m2=m3=m4), following Ala-Mattinen et al., Phys. Rev. D 105, 123005 (2022), Appendix A -- the same
reduction BEST's own reference implementation of this benchmark uses. The angle-integrated kinematic
function is evaluated on a dense fixed cos(theta) grid + trapezoidal rule rather than the reference's
adaptive scipy.quad: -a(cos theta) is linear in cos theta and only touches zero at the p1==p_a edge (see
_kinematic_F), so there is no interior singularity an adaptive scheme is needed to resolve there.

The outer 2D momentum-magnitude integral has one axis (p_a, called p3 in both branches below) that IS
singular: as p_a -> p1, the cos(theta)-integral's endpoint (cos->1, where a->0) develops an
ever-sharper spike, giving F(p1, p_a, ...) an integrable ~sqrt(|p_a - p1|)-type kink at p_a = p1. A
plain fixed log-grid + trapezoidal rule (the paper's own prescription, and what BEST's reference
implementation uses) only converges to this at O(sqrt(h)) -- slow and non-monotonic in the grid size.
Fixed here by substituting t = sign(p_a - p1) * sqrt(|p_a - p1|) (so p_a = p1 + sign(t)*t^2, Jacobian
dp_a = 2|t| dt) for that one axis: the sqrt-kink becomes an analytic (in fact polynomial, once
combined with the Jacobian) function of t, so plain trapezoidal in t recovers the normal O(h^2) rate.
The other outer axis (p_b: p4 for the backward branch, p2 for the forward branch) has no such
singularity and stays on the paper's plain log-grid + trapezoidal."""

import math

import torch


def _kinematic_F(p1, p_a, p_b, gamma, Q, cos_grid, coupling2, tiny):
    """cos(theta)-integrated kinematic function (paper Eq. 23) for the angle between p1 and p_a; p_b is
    the third grid variable (enters only through the prefactor). p1, p_a, p_b, gamma must already
    broadcast to a common shape; cos_grid is 1D (n_cos,) and is appended as a trailing axis, integrated
    out before return. The kinematic `b` (unrelated to p_b) only enters squared via the discriminant, so
    its overall sign is immaterial -- an implicit sign flip between the backward/forward callers here
    (relative to the reference formulas) is therefore safe."""
    p1_, pa_, pb_, g_ = (t.unsqueeze(-1) for t in (p1, p_a, p_b, gamma))
    cos = cos_grid.reshape(1, 1, 1, -1)
    kappa = p1_**2 + pa_**2
    eps = p1_ * pa_ * cos
    a = pb_**2 * (-4 * kappa + 8 * eps)
    b = pb_ * (eps / p1_ - p1_) * (8 * g_ + 4 * Q + 8 * eps)
    sin2 = (1 - cos**2).clamp(min=0.0)
    c = 4 * pa_**2 * pb_**2 * sin2 - (2 * (g_ + eps) + Q) ** 2
    disc = b**2 - 4 * a * c
    valid = (a < 0) & (disc >= 0)
    integrand = torch.where(
        valid, coupling2 * math.pi / (-a).clamp(min=tiny).sqrt(), torch.zeros_like(a)
    )
    return torch.trapezoid(integrand, cos_grid, dim=-1)


def _substitution_grid(p1_c, p_min, p_max, n_sub):
    """t = sign(p_a - p1) * sqrt(|p_a - p1|) grid for the singular p_a=p3 axis, per target p1 (c,).
    Uniform in t over [-sqrt(p1-p_min), sqrt(p_max-p1)] -- covers p_a in [p_min, p_max] exactly at the
    endpoints and passes through p_a=p1 at t=0, with density automatically concentrating near p_a=p1
    since dp_a/dt = 2|t| -> 0 there. Returns (p_a, t, jacobian=dp_a/dt), each (c, n_sub)."""
    t_min = -(p1_c - p_min).clamp(min=0.0).sqrt()
    t_max = (p_max - p1_c).clamp(min=0.0).sqrt()
    frac = torch.linspace(0.0, 1.0, n_sub, device=p1_c.device, dtype=p1_c.dtype)
    t = t_min.unsqueeze(-1) + (t_max - t_min).unsqueeze(-1) * frac.unsqueeze(0)
    p_a = p1_c.unsqueeze(-1) + torch.sign(t) * t**2
    jac = 2.0 * t.abs()
    return p_a, t, jac


def _trapz(y, x, dim):
    """Trapezoidal rule integrating `y` against `x` along `dim`, where `x` may vary along other dims
    too (broadcast) -- unlike torch.trapezoid, which requires x to be 1-D or exactly y's shape. Used
    for the substitution axis, where each row (target p1) has its own t-grid."""
    n = y.shape[dim]
    y_lo, y_hi = y.narrow(dim, 0, n - 1), y.narrow(dim, 1, n - 1)
    x_lo, x_hi = x.narrow(dim, 0, n - 1), x.narrow(dim, 1, n - 1)
    return (0.5 * (y_lo + y_hi) * (x_hi - x_lo)).sum(dim=dim)


@torch.no_grad()
def analytic_collision_2to2(
    p1_grid,
    particle,
    rho0,
    mass,
    coupling,
    multiplicity,
    p_min,
    p_max,
    n_F=200,
    n_sub=200,
    n_cos=400,
    p1_chunk=2,
):
    """BEST Fig 2 semi-analytical net rate C(p1) = multiplicity*(gain-loss) for the constant
    |M|^2=coupling^2, equal-mass (m1=m2=m3=m4=mass) 2->2 process -- same sign convention as
    beans.bath.CollisionBreakdown.net, so directly comparable to the MC estimate.

    `particle` is re-`prepare`d internally per p1-chunk at batch size len(chunk) (any prior prepared
    state, e.g. from an MC sweep on the same particle, is overwritten and NOT restored -- callers that
    need a specific batch size afterward must re-prepare). `rho0` is the (1, num_rho) control point.

    Chunks the p1 dimension (p1_chunk) to bound memory: the raw angular-integral tensor per chunk is
    (chunk, n_sub, n_F, n_cos), so with the defaults a chunk of 2 is ~64M elements (~256MB), independent
    of how large p1_grid gets.

    n_F=200 matches BEST's own Fig 2-generating script (`scripts/compare_rates.py`, n_grid=200) for the
    non-singular outer axis (p4 backward / p2 forward). n_sub is the resolution of the OTHER outer axis
    (p3, shared by both branches), which uses the t-substitution described in the module docstring
    instead of a plain log grid.
    """
    device, dtype = p1_grid.device, p1_grid.dtype
    tiny = particle.tiny
    mass2 = mass**2
    Q = 2.0 * mass2
    coupling2 = coupling**2

    p_F = torch.logspace(math.log10(p_min), math.log10(p_max), n_F, device=device, dtype=dtype)
    cos_grid = torch.linspace(-1.0, 1.0, n_cos, device=device, dtype=dtype)

    nets = []
    for start in range(0, p1_grid.shape[0], p1_chunk):
        p1_c = p1_grid[start : start + p1_chunk]
        c = p1_c.shape[0]
        particle.prepare(rho0.expand(c, -1))

        p1v = p1_c.reshape(c, 1, 1)
        E1 = (p1_c**2 + mass2).sqrt()  # (c,)
        E1v = E1.reshape(c, 1, 1)
        f1 = particle.get_f(p1_c.reshape(c, 1)).reshape(c, 1, 1)
        f_pF = particle.get_f(p_F.reshape(1, n_F).expand(c, n_F))  # (c, n_F), shared by BW and FW

        # p3 (the singular axis for both branches): t-substitution grid, shared between BW and FW.
        p3, t3, jac3 = _substitution_grid(p1_c, p_min, p_max, n_sub)  # each (c, n_sub)
        f3 = particle.get_f(p3)  # (c, n_sub), shared by BW and FW

        # --- backward/gain: outer axes p3 (substitution, dim=1) x p4 (log grid, dim=2) -------------
        # E2 = E3+E4-E1 (derived), p2 = sqrt(E2^2-m^2)
        p3_b = p3.reshape(c, n_sub, 1)
        p4 = p_F.reshape(1, 1, n_F)
        E3 = (p3_b**2 + mass2).sqrt()
        E4 = (p4**2 + mass2).sqrt()
        E2 = E3 + E4 - E1v
        valid_E2 = E2 > mass
        p2 = (E2**2 - mass2).clamp(min=0.0).sqrt()
        gamma_bw = E3 * E4 - E1v * E3 - E1v * E4

        F_bw = _kinematic_F(
            p1v, p3_b, p4, gamma_bw, Q, cos_grid, coupling2, tiny
        )  # (c, n_sub, n_F)
        F_bw = torch.where(valid_E2, F_bw, torch.zeros_like(F_bw))

        f3_bw = f3.reshape(c, n_sub, 1)
        f4 = f_pF.unsqueeze(1)  # (c, 1, n_F)
        # get_f only supports (B, N) inputs (its mass_T is a rigid (B,1)); flatten the 2D (n_sub,n_F)
        # grid into a single trailing axis for the call, then restore.
        f2 = particle.get_f(p2.reshape(c, n_sub * n_F)).reshape(c, n_sub, n_F)
        integrand_bw = (
            (p3_b**2 / (2 * E3)) * (p4**2 / (2 * E4)) * F_bw * f3_bw * f4 * (1 + f1) * (1 + f2)
        )
        inner_bw = torch.trapezoid(
            integrand_bw, p_F, dim=2
        )  # (c, n_sub): plain log-grid axis first
        result_bw = _trapz(inner_bw * jac3, t3, dim=1)  # (c,): substitution axis, Jacobian applied
        C_BW = (2.0 / (2 * math.pi) ** 4) / (2 * E1) * result_bw

        # --- forward/loss: outer axes p2 (log grid, dim=1) x p3 (substitution, dim=2) ---------------
        # E4 = E1+E2-E3 (derived), p4 = sqrt(E4^2-m^2)
        p2f = p_F.reshape(1, n_F, 1)
        p3f_b = p3.reshape(c, 1, n_sub)
        E2f = (p2f**2 + mass2).sqrt()
        E3f = (p3f_b**2 + mass2).sqrt()
        E4f = E1v + E2f - E3f
        valid_E4 = E4f > mass
        p4f = (E4f**2 - mass2).clamp(min=0.0).sqrt()
        gamma_fw = E1v * E2f - E1v * E3f - E2f * E3f

        F_fw = _kinematic_F(
            p1v, p3f_b, p2f, gamma_fw, Q, cos_grid, coupling2, tiny
        )  # (c, n_F, n_sub)
        F_fw = torch.where(valid_E4, F_fw, torch.zeros_like(F_fw))

        f2b = f_pF.unsqueeze(2)  # (c, n_F, 1)
        f3b = f3.reshape(c, 1, n_sub)
        f4b = particle.get_f(p4f.reshape(c, n_F * n_sub)).reshape(c, n_F, n_sub)
        integrand_fw = (
            (p2f**2 / (2 * E2f)) * (p3f_b**2 / (2 * E3f)) * F_fw * f1 * f2b * (1 + f3b) * (1 + f4b)
        )
        jac3f_b = jac3.reshape(c, 1, n_sub)
        t3f_b = t3.reshape(c, 1, n_sub)
        inner_fw = _trapz(integrand_fw * jac3f_b, t3f_b, dim=2)  # (c, n_F): substitution axis first
        result_fw = torch.trapezoid(inner_fw, p_F, dim=1)  # (c,): plain log-grid axis
        C_FW = (2.0 / (2 * math.pi) ** 4) / (2 * E1) * result_fw

        nets.append(multiplicity * (C_BW - C_FW))

    return torch.cat(nets, dim=0)
