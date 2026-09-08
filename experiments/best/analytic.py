"""Semi-analytical 2->2 collision rate C(p1) for a constant |M|^2 and equal masses m1=m2=m3=m4 --
the benchmark the BEST Fig 2 Monte-Carlo curves are read against.

Each of the three axes is handled according to its own singularity, so C(p1) comes out smooth in
p1: the angle between p1 and p3 is integrated in closed form, the p3 axis absorbs its sqrt kink at
p3=p1 into t = sign(p3-p1)*sqrt(|p3-p1|), and the partner axis (p4 backward, p2 forward) starts at
its moving kinematic threshold and clusters as (p - threshold) ~ u^2. Both grid axes put that
moving boundary on an endpoint; masked on a fixed grid it would snap to whichever cell it lands
in, costing O(1/n) with an erratic sign in p1."""

import math

import torch


def _kinematic_F(p1, p_a, p_b, gamma, Q, tiny):
    """cos(theta)-integrated kinematic function for the angle between p1 and p_a, at |M|^2 = 1;
    p_b is the third grid variable, and all arguments must broadcast to a common shape.

    In u = 2*p1*p_a*cos(theta) the allowed region is the one interval with u^2 + 2*B*u + Cq <= 0,
    where the integrand pi/sqrt(4*p_b^2*(kappa - u)) is elementary. Roots and antiderivative are
    formed cancellation-free -- Vieta for the root nearer zero, a rationalized sqrt difference --
    which is what the smallest p_a needs."""
    kappa = p1**2 + p_a**2
    K = 2.0 * gamma + Q
    pb2 = p_b**2
    B = K + 2.0 * pb2
    Cq = K * K - 4.0 * pb2 * kappa
    root_disc = 2.0 * p_b * (K + pb2 + kappa).clamp(min=0.0).sqrt()
    # the root of larger magnitude, formed by addition; the other follows from u_minus*u_plus = Cq.
    # far vanishes only when both roots do, and Cq vanishes with it, so the tiny guard never bites.
    far = -(B + torch.where(B >= 0.0, root_disc, -root_disc))
    near = Cq / torch.where(far.abs() > tiny, far, tiny)
    u_edge = 2.0 * p1 * p_a  # x in [-1, 1]
    u_lo = torch.maximum(torch.minimum(far, near), -u_edge)
    u_hi = torch.minimum(torch.maximum(far, near), u_edge)
    # int du / sqrt(kappa - u) = -2*sqrt(kappa - u), with dx = du/(2*p1*p_a)
    root_lo = (kappa - u_lo).clamp(min=0.0).sqrt()
    root_hi = (kappa - u_hi).clamp(min=0.0).sqrt()
    F = (
        math.pi
        * (u_hi - u_lo)
        / (root_lo + root_hi).clamp(min=tiny)
        / (2.0 * p_b * p1 * p_a).clamp(min=tiny)
    )
    empty = (u_hi <= u_lo) | (K + pb2 + kappa < 0)  # no kinematically allowed angle
    return torch.where(empty, 0.0, F)


def _substitution_grid(p1_c, p_min, p_max, n_sub):
    """t = sign(p_a - p1)*sqrt(|p_a - p1|) grid for the singular p_a=p3 axis, per target p1 (c,).
    Returns (p_a, t, dp_a/dt), each (c, n_sub).

    Uniform in t over [-sqrt(p1-p_min), sqrt(p_max-p1)]: it covers [p_min, p_max] exactly at the
    endpoints and concentrates at p_a=p1, where the integrand is analytic (in fact even) in t -- the
    substitution removes the kink outright rather than weakening it, so no node lands on t=0."""
    t_min = -(p1_c - p_min).clamp(min=0.0).sqrt()
    t_max = (p_max - p1_c).clamp(min=0.0).sqrt()
    frac = torch.linspace(0.0, 1.0, n_sub, device=p1_c.device, dtype=p1_c.dtype)
    t = t_min.unsqueeze(-1) + (t_max - t_min).unsqueeze(-1) * frac.unsqueeze(0)
    p_a = p1_c.unsqueeze(-1) + torch.sign(t) * t**2
    jac = 2.0 * t.abs()
    return p_a, t, jac


def _partner_grid(E_needed, mass, p_min, p_max, n):
    """Partner-momentum grid, from the threshold that E_needed puts on it up to p_max, as (..., n).

    Starting at the threshold puts the integrand's jump on an endpoint, where the trapezoidal rule
    is exact, and clustering as (p - lo) ~ u^2 matches the square-root opening of phase space above
    it. Both are needed. Rows with no allowed region collapse to lo == p_max, a zero-width grid
    integrating to 0, which is the right answer for them."""
    lo = (E_needed.clamp(min=mass) ** 2 - mass**2).clamp(min=0.0).sqrt()
    lo = lo.clamp(min=p_min).clamp(max=p_max).unsqueeze(-1)
    frac = torch.linspace(0.0, 1.0, n, device=lo.device, dtype=lo.dtype)
    return lo + (p_max - lo) * frac**2


@torch.no_grad()
def analytic_collision_2to2(
    p1_grid,
    particle,
    condition0,
    mass,
    coupling,
    multiplicity,
    p_min,
    p_max,
    n_F,
    n_sub,
    p1_chunk,
    f_fn,
):
    """BEST Fig 2 semi-analytical net rate C(p1) = multiplicity*(gain - loss) for the constant
    |M|^2 = coupling^2, equal-mass (m1=m2=m3=m4=mass) 2->2 process, in the sign convention of
    beans.bath.CollisionBreakdown.net so it is directly comparable to the MC estimate.

    f_fn(p) -> f(p) supplies the occupancy elementwise for any shape; pass the closed-form boundary
    condition (initial.f0) for a reference curve free of the pretrain fit error, or None to use the
    particle's own get_f. With f_fn None the particle is re-prepared per p1-chunk at batch size
    len(chunk) from condition0, the (1, condition_dim) control point, and any prior prepared state
    is overwritten and not restored.

    p1_chunk bounds memory (largest tensor per chunk is (chunk, n_sub, n_F)). n_F resolves the
    partner axis (p4 backward, p2 forward) and n_sub the t-substitution axis (p3); the angular
    integral is closed-form and has no resolution parameter."""
    tiny = particle.tiny
    mass2 = mass**2
    Q = 2.0 * mass2

    nets = []
    for start in range(0, p1_grid.shape[0], p1_chunk):
        p1_c = p1_grid[start : start + p1_chunk]
        c = p1_c.shape[0]
        if f_fn is None:
            particle.prepare(condition0.expand(c, -1))
        get_f = particle.get_f if f_fn is None else f_fn

        p1v = p1_c.reshape(c, 1, 1)
        E1 = (p1_c**2 + mass2).sqrt()  # (c,)
        E1v = E1.reshape(c, 1, 1)
        f1 = get_f(p1_c.reshape(c, 1)).reshape(c, 1, 1)

        # p3, the singular axis of both branches: one t-substitution grid shared between them
        p3, t3, jac3 = _substitution_grid(p1_c, p_min, p_max, n_sub)  # each (c, n_sub)
        f3 = get_f(p3)  # (c, n_sub)

        # --- backward/gain: outer axes p3 (substitution, dim=1) x p4 (threshold, dim=2) ---------
        # E2 = E3+E4-E1 (derived), p2 = sqrt(E2^2-m^2). E2 >= m bounds p4 from below, per (p1,p3).
        p3_bw = p3.reshape(c, n_sub, 1)
        E3_bw = (p3_bw**2 + mass2).sqrt()
        p4_bw = _partner_grid((mass + E1v - E3_bw).squeeze(-1), mass, p_min, p_max, n_F)
        E4_bw = (p4_bw**2 + mass2).sqrt()
        E2_bw = E3_bw + E4_bw - E1v
        p2_bw = (E2_bw**2 - mass2).clamp(min=0.0).sqrt()
        gamma_bw = E3_bw * E4_bw - E1v * E3_bw - E1v * E4_bw

        F_bw = _kinematic_F(p1v, p3_bw, p4_bw, gamma_bw, Q, tiny)  # (c, n_sub, n_F)

        f3_bw = f3.reshape(c, n_sub, 1)
        # get_f only takes (B, N), its mass_T being a rigid (B, 1): flatten the grid, then restore
        f4_bw = get_f(p4_bw.reshape(c, n_sub * n_F)).reshape(c, n_sub, n_F)
        f2_bw = get_f(p2_bw.reshape(c, n_sub * n_F)).reshape(c, n_sub, n_F)
        integrand_bw = (
            (p3_bw**2 / (2 * E3_bw))
            * (p4_bw**2 / (2 * E4_bw))
            * F_bw
            * f3_bw
            * f4_bw
            * (1 + f1)
            * (1 + f2_bw)
        )
        inner_bw = torch.trapezoid(integrand_bw, p4_bw, dim=2)  # (c, n_sub): partner axis first
        result_bw = torch.trapezoid(inner_bw * jac3, t3, dim=1)  # (c,): substitution axis
        C_BW = (2.0 / (2 * math.pi) ** 4) / (2 * E1) * result_bw

        # --- forward/loss: outer axes p2 (threshold, dim=1) x p3 (substitution, dim=2) ----------
        # the backward integral with (1,2) <-> (3,4) swapped: the incoming pair is now (1,2), so p3
        # is an outgoing leg and it is p2 that carries the threshold.
        # E4 = E1+E2-E3 (derived), p4 = sqrt(E4^2-m^2). E4 >= m bounds p2 from below, per (p1,p3).
        p3_fw = p3.reshape(c, 1, n_sub)
        E3_fw = (p3_fw**2 + mass2).sqrt()
        p2_thresh = _partner_grid((mass + E3_fw - E1v).squeeze(1), mass, p_min, p_max, n_F)
        p2_fw = p2_thresh.transpose(1, 2)  # (c, n_F, n_sub)
        E2_fw = (p2_fw**2 + mass2).sqrt()
        E4_fw = E1v + E2_fw - E3_fw
        p4_fw = (E4_fw**2 - mass2).clamp(min=0.0).sqrt()
        gamma_fw = E1v * E2_fw - E1v * E3_fw - E2_fw * E3_fw

        F_fw = _kinematic_F(p1v, p3_fw, p2_fw, gamma_fw, Q, tiny)  # (c, n_F, n_sub)

        f3_fw = f3.reshape(c, 1, n_sub)
        f2_fw = get_f(p2_fw.reshape(c, n_F * n_sub)).reshape(c, n_F, n_sub)
        f4_fw = get_f(p4_fw.reshape(c, n_F * n_sub)).reshape(c, n_F, n_sub)
        integrand_fw = (
            (p2_fw**2 / (2 * E2_fw))
            * (p3_fw**2 / (2 * E3_fw))
            * F_fw
            * f1
            * f2_fw
            * (1 + f3_fw)
            * (1 + f4_fw)
        )
        inner_fw = torch.trapezoid(integrand_fw, p2_fw, dim=1)  # (c, n_sub): partner axis first
        result_fw = torch.trapezoid(inner_fw * jac3, t3, dim=1)  # (c,): substitution axis
        C_FW = (2.0 / (2 * math.pi) ** 4) / (2 * E1) * result_fw

        nets.append(multiplicity * coupling**2 * (C_BW - C_FW))

    return torch.cat(nets, dim=0)
