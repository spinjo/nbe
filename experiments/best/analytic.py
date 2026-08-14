"""Semi-analytical 2->2 collision-rate benchmark for a constant |M|^2 and equal masses
m1=m2=m3=m4: the net rate C(p1) on a p1 grid, with the angular integral in closed form and the two
remaining momentum axes on singularity-adapted grids.

Each axis is treated according to its own singularity, so C(p1) comes out smooth in p1:

  cos(theta)  closed form, not a grid -- see `_kinematic_F`; contributes no discretization error.
  p_a = p3    integrable ~sqrt(|p_a - p1|) kink at p_a = p1, removed by the substitution
              t = sign(p_a-p1)*sqrt(|p_a-p1|) -- see `_substitution_grid`.
  partner     p4 (backward) / p2 (forward): energy conservation puts a threshold on it that moves
              with (p1, p3), and phase space opens as a square root above it. The grid starts at
              that threshold and clusters as (p - p_threshold) ~ u^2 -- see `_threshold_grid`.

Both grid axes put their moving boundary on a grid endpoint; masked on a fixed grid it would snap
to whichever cell it lands in, costing O(1/n) with an erratic sign in p1."""

import math

import torch


def _kinematic_F(p1, p_a, p_b, gamma, Q, coupling2, tiny):
    """cos(theta)-integrated kinematic function for the angle between p1 and p_a, in closed form.
    p_b is the third grid variable; p1, p_a, p_b, gamma must already broadcast to a common shape.

    With u = 2*p1*p_a*cos(theta), kappa = p1^2 + p_a^2 and K = 2*gamma + Q, the angular quadratic's
    discriminant factorizes as 16*p_b^2*p_a^2*(1-x^2)*(A - S^2) with A = 4*p_b^2*(kappa - u) and
    S = K + u, so its support on x in [-1, 1] is the single interval where u^2 + 2*B*u + Cq <= 0,
    B = K + 2*p_b^2, Cq = K^2 - 4*p_b^2*kappa. The integrand pi*g^2/sqrt(A) is then elementary in u.
    Both the roots and the antiderivative are evaluated cancellation-free (Vieta for the root nearer
    zero, (u_hi - u_lo)/(sqrt + sqrt) for the difference), which is what the smallest p_a needs."""
    kappa = p1**2 + p_a**2
    K = 2.0 * gamma + Q
    pb2 = p_b**2
    B = K + 2.0 * pb2
    Cq = K * K - 4.0 * pb2 * kappa
    root_disc = 2.0 * p_b * (K + pb2 + kappa).clamp(min=0.0).sqrt()
    # the root of LARGER magnitude, formed by addition (never a cancellation); its partner follows
    # from u_minus*u_plus = Cq. Only both-roots-at-zero makes `far` vanish, and then Cq does too.
    far = -(B + torch.where(B >= 0.0, root_disc, -root_disc))
    near = Cq / torch.where(far.abs() > tiny, far, torch.full_like(far, tiny))
    u_edge = 2.0 * p1 * p_a  # x in [-1, 1]
    u_lo = torch.maximum(torch.minimum(far, near), -u_edge)
    u_hi = torch.minimum(torch.maximum(far, near), u_edge)
    # int du / sqrt(kappa - u) = -2*sqrt(kappa - u), with dx = du/(2*p1*p_a) and
    # sqrt(A) = 2*p_b*sqrt(kappa - u); the sqrt difference is rationalized, see above.
    root_lo = (kappa - u_lo).clamp(min=0.0).sqrt()
    root_hi = (kappa - u_hi).clamp(min=0.0).sqrt()
    F = (
        coupling2
        * math.pi
        * (u_hi - u_lo)
        / (root_lo + root_hi).clamp(min=tiny)
        / (2.0 * p_b * p1 * p_a).clamp(min=tiny)
    )
    empty = (u_hi <= u_lo) | (K + pb2 + kappa < 0)  # no kinematically allowed angle
    return torch.where(empty, torch.zeros_like(F), F)


def _substitution_grid(p1_c, p_min, p_max, n_sub):
    """t = sign(p_a - p1) * sqrt(|p_a - p1|) grid for the singular p_a=p3 axis, per target p1 (c,).
    Uniform in t over [-sqrt(p1-p_min), sqrt(p_max-p1)] -- covers p_a in [p_min, p_max] exactly at the
    endpoints and passes through p_a=p1 at t=0, with density automatically concentrating near p_a=p1
    since dp_a/dt = 2|t| -> 0 there. Returns (p_a, t, jacobian=dp_a/dt), each (c, n_sub).

    No node has to land on t=0: near p_a=p1 the u-interval is edge-limited, so
    sqrt(kappa - u_hi) = |p1 - p_a| = t^2 exactly and the integrand is analytic (in fact even) in
    t -- the substitution removes the kink outright rather than weakening it."""
    t_min = -(p1_c - p_min).clamp(min=0.0).sqrt()
    t_max = (p_max - p1_c).clamp(min=0.0).sqrt()
    frac = torch.linspace(0.0, 1.0, n_sub, device=p1_c.device, dtype=p1_c.dtype)
    t = t_min.unsqueeze(-1) + (t_max - t_min).unsqueeze(-1) * frac.unsqueeze(0)
    p_a = p1_c.unsqueeze(-1) + torch.sign(t) * t**2
    jac = 2.0 * t.abs()
    return p_a, t, jac


def _threshold_grid(lo, p_max, n):
    """Partner-momentum grid from a PER-ROW kinematic threshold `lo` (...,) to p_max, as (..., n).

    It starts AT the threshold, so the integrand's jump sits on an endpoint where the trapezoidal
    rule is exact, and clusters as (p - lo) ~ u^2 with u uniform, matching the square-root opening
    of phase space above it. Both are needed.

    Rows with no kinematically allowed region collapse to lo == p_max, a zero-width grid whose
    trapezoid is 0 -- the right answer for them."""
    lo = lo.clamp(min=0.0).clamp(max=p_max).unsqueeze(-1)
    frac = torch.linspace(0.0, 1.0, n, device=lo.device, dtype=lo.dtype)
    return lo + (p_max - lo) * frac**2


def _partner_floor(E_needed, mass2, p_min):
    """Smallest partner momentum with energy >= E_needed, floored at the domain's own p_min."""
    return ((E_needed**2 - mass2).clamp(min=0.0)).sqrt().clamp(min=p_min)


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
    condition0,
    mass,
    coupling,
    multiplicity,
    p_min,
    p_max,
    n_F,
    n_sub,
    p1_chunk=2,
    f_fn=None,
):
    """BEST Fig 2 semi-analytical net rate C(p1) = multiplicity*(gain-loss) for the constant
    |M|^2=coupling^2, equal-mass (m1=m2=m3=m4=mass) 2->2 process -- same sign convention as
    beans.bath.CollisionBreakdown.net, so directly comparable to the MC estimate.

    `f_fn(p) -> f(p)` supplies the occupancy and must accept any shape, returning f elementwise.
    Pass the closed-form boundary condition (initial.f0) for a reference curve independent of the
    learned fit; None uses the particle's own get_f, which carries the pretrain fit error.

    `particle` is re-`prepare`d internally per p1-chunk at batch size len(chunk) when f_fn is None;
    any prior prepared state is then overwritten and NOT restored. `condition0` is the
    (1, condition_dim) control point. p1_chunk bounds memory (largest tensor per chunk is
    (chunk, n_sub, n_F)). n_F is
    the partner-axis resolution (p4 backward / p2 forward); n_sub is the t-substitution axis
    resolution (p3). The angular integral is closed-form, so it has no resolution parameter.
    """
    tiny = particle.tiny
    mass2 = mass**2
    Q = 2.0 * mass2
    coupling2 = coupling**2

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

        # p3 (the singular axis for both branches): t-substitution grid, shared between BW and FW.
        p3, t3, jac3 = _substitution_grid(p1_c, p_min, p_max, n_sub)  # each (c, n_sub)
        f3 = get_f(p3)  # (c, n_sub), shared by BW and FW

        # --- backward/gain: outer axes p3 (substitution, dim=1) x p4 (threshold grid, dim=2) --------
        # E2 = E3+E4-E1 (derived), p2 = sqrt(E2^2-m^2). E2 >= m bounds p4 from below, per (p1,p3).
        p3_bw = p3.reshape(c, n_sub, 1)
        E3_bw = (p3_bw**2 + mass2).sqrt()
        p4_bw = _threshold_grid(
            _partner_floor((mass + E1v - E3_bw).clamp(min=mass).squeeze(-1), mass2, p_min),
            p_max,
            n_F,
        )  # (c, n_sub, n_F)
        E4_bw = (p4_bw**2 + mass2).sqrt()
        E2_bw = E3_bw + E4_bw - E1v
        p2_bw = (E2_bw**2 - mass2).clamp(min=0.0).sqrt()
        gamma_bw = E3_bw * E4_bw - E1v * E3_bw - E1v * E4_bw

        F_bw = _kinematic_F(p1v, p3_bw, p4_bw, gamma_bw, Q, coupling2, tiny)  # (c, n_sub, n_F)

        f3_bw = f3.reshape(c, n_sub, 1)
        # particle.get_f only supports (B, N) inputs (its mass_T is a rigid (B,1)); flatten the 2D
        # (n_sub,n_F) grid into a single trailing axis for the call, then restore.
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
        inner_bw = _trapz(integrand_bw, p4_bw, dim=2)  # (c, n_sub): the partner axis first
        result_bw = _trapz(inner_bw * jac3, t3, dim=1)  # (c,): substitution axis, Jacobian applied
        C_BW = (2.0 / (2 * math.pi) ** 4) / (2 * E1) * result_bw

        # --- forward/loss: outer axes p2 (threshold grid, dim=1) x p3 (substitution, dim=2) ---------
        # E4 = E1+E2-E3 (derived), p4 = sqrt(E4^2-m^2). E4 >= m bounds p2 from below, per (p1,p3).
        p3_fw = p3.reshape(c, 1, n_sub)
        E3_fw = (p3_fw**2 + mass2).sqrt()
        p2_fw = _threshold_grid(
            _partner_floor((mass + E3_fw - E1v).clamp(min=mass).reshape(c, n_sub), mass2, p_min),
            p_max,
            n_F,
        ).transpose(1, 2)  # (c, n_F, n_sub)
        E2_fw = (p2_fw**2 + mass2).sqrt()
        E4_fw = E1v + E2_fw - E3_fw
        p4_fw = (E4_fw**2 - mass2).clamp(min=0.0).sqrt()
        gamma_fw = E1v * E2_fw - E1v * E3_fw - E2_fw * E3_fw

        F_fw = _kinematic_F(p1v, p3_fw, p2_fw, gamma_fw, Q, coupling2, tiny)  # (c, n_F, n_sub)

        f3_fw = f3.reshape(c, 1, n_sub)
        # same flatten-then-restore as the backward branch (get_f only takes (B, N))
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
        inner_fw = _trapz(integrand_fw, p2_fw, dim=1)  # (c, n_sub): the partner axis first
        result_fw = _trapz(inner_fw * jac3, t3, dim=1)  # (c,): substitution axis, Jacobian applied
        C_FW = (2.0 / (2 * math.pi) ** 4) / (2 * E1) * result_fw

        nets.append(multiplicity * (C_BW - C_FW))

    return torch.cat(nets, dim=0)
