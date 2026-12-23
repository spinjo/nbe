"""Semi-analytical 2->2 C(p1) for constant |M|^2 and four equal masses: BEST Fig 2's reference.
Each axis is discretized against its own singularity, so C(p1) comes out smooth in p1."""

import math

import torch

# the partner domain: twice the widest collision grid (y 100); at fixed n wider is coarser
P_MIN = 1e-6
P_MAX = 200.0
N_PARTNER = 800
N_SUB = 800
P1_CHUNK = 2  # the largest tensor per chunk is (P1_CHUNK, N_SUB, N_PARTNER)


def _kinematic_F(p1, p_a, p_b, gamma, Q, tiny):
    """cos(theta)-integrated kinematics of p1 vs p_a at |M|^2 = 1, p_b the third grid variable.

    In u = 2*p1*p_a*cos(theta) the allowed region is u^2 + 2*B*u + Cq <= 0, where the integrand
    pi/sqrt(4*p_b^2*(kappa - u)) is elementary. Roots and antiderivative are cancellation-free
    (Vieta for the near root, a rationalized sqrt difference): the smallest p_a needs that."""
    kappa = p1**2 + p_a**2
    K = 2.0 * gamma + Q
    pb2 = p_b**2
    B = K + 2.0 * pb2
    Cq = K * K - 4.0 * pb2 * kappa
    root_disc = 2.0 * p_b * (K + pb2 + kappa).clamp(min=0.0).sqrt()
    # far vanishes only when both roots do, and Cq with it, so the tiny guard never bites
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
    """(p_a, t, dp_a/dt), each (c, n_sub): uniform in t = sign(p_a - p1)*sqrt(|p_a - p1|), where
    the p_a=p1 kink becomes analytic in t."""
    t_min = -(p1_c - p_min).clamp(min=0.0).sqrt()
    t_max = (p_max - p1_c).clamp(min=0.0).sqrt()
    frac = torch.linspace(0.0, 1.0, n_sub, device=p1_c.device, dtype=p1_c.dtype)
    t = t_min.unsqueeze(-1) + (t_max - t_min).unsqueeze(-1) * frac.unsqueeze(0)
    p_a = p1_c.unsqueeze(-1) + torch.sign(t) * t**2
    jac = 2.0 * t.abs()
    return p_a, t, jac


def _partner_grid(E_needed, mass, p_min, p_max, n):
    """Partner grid (..., n) from the threshold E_needed (..., 1) to p_max, clustered as u^2.

    The jump sits on an endpoint: masked on a fixed grid it would cost O(1/n) with an erratic sign
    in p1. Rows with no allowed region collapse to a zero-width grid at p_max, integrating to 0."""
    lo = (E_needed.clamp(min=mass) ** 2 - mass**2).sqrt()
    lo = lo.clamp(min=p_min).clamp(max=p_max)
    frac = torch.linspace(0.0, 1.0, n, device=lo.device, dtype=lo.dtype)
    return lo + (p_max - lo) * frac**2


def analytic_collision_2to2(p1_grid, f_fn, mass, coupling, multiplicity, tiny):
    """C(p1) = multiplicity*(gain - loss) at |M|^2 = coupling^2, signed like CollisionBreakdown.net;
    f_fn is elementwise f(p)."""
    p_min, p_max, n_F, n_sub = P_MIN, P_MAX, N_PARTNER, N_SUB
    mass2 = mass**2
    Q = 2.0 * mass2
    nets = []
    for start in range(0, p1_grid.shape[0], P1_CHUNK):
        p1_c = p1_grid[start : start + P1_CHUNK]
        c = p1_c.shape[0]

        p1v = p1_c.reshape(c, 1, 1)
        E1 = (p1_c**2 + mass2).sqrt()  # (c,)
        E1v = E1.reshape(c, 1, 1)
        prefactor = (2.0 / (2 * math.pi) ** 4) / (2 * E1)
        f1 = f_fn(p1v)

        # p3, the singular axis of both branches, on dim=1; the partner leg on dim=2
        p3, t3, jac3 = _substitution_grid(p1_c, p_min, p_max, n_sub)  # each (c, n_sub)
        p3v = p3.reshape(c, n_sub, 1)
        E3v = (p3v**2 + mass2).sqrt()
        f3v = f_fn(p3v)
        weight3 = p3v**2 / (2 * E3v)

        # gain: p3 x p4, E2 = E3+E4-E1 >= m bounds p4 from below
        p4_bw = _partner_grid(mass + E1v - E3v, mass, p_min, p_max, n_F)
        E4_bw = (p4_bw**2 + mass2).sqrt()
        E2_bw = E3v + E4_bw - E1v
        p2_bw = (E2_bw**2 - mass2).clamp(min=0.0).sqrt()
        gamma_bw = E3v * E4_bw - E1v * E3v - E1v * E4_bw

        F_bw = _kinematic_F(p1v, p3v, p4_bw, gamma_bw, Q, tiny)

        f4_bw = f_fn(p4_bw)
        f2_bw = f_fn(p2_bw)
        integrand_bw = (
            weight3 * (p4_bw**2 / (2 * E4_bw)) * F_bw * f3v * f4_bw * (1 + f1) * (1 + f2_bw)
        )
        inner_bw = torch.trapezoid(integrand_bw, p4_bw, dim=2)
        C_BW = prefactor * torch.trapezoid(inner_bw * jac3, t3, dim=1)

        # loss: the gain with (1,2) <-> (3,4), so p3 is outgoing; E4 = E1+E2-E3 >= m bounds p2
        p2_fw = _partner_grid(mass + E3v - E1v, mass, p_min, p_max, n_F)
        E2_fw = (p2_fw**2 + mass2).sqrt()
        E4_fw = E1v + E2_fw - E3v
        p4_fw = (E4_fw**2 - mass2).clamp(min=0.0).sqrt()
        gamma_fw = E1v * E2_fw - E1v * E3v - E2_fw * E3v

        F_fw = _kinematic_F(p1v, p3v, p2_fw, gamma_fw, Q, tiny)

        f2_fw = f_fn(p2_fw)
        f4_fw = f_fn(p4_fw)
        integrand_fw = (
            (p2_fw**2 / (2 * E2_fw)) * weight3 * F_fw * f1 * f2_fw * (1 + f3v) * (1 + f4_fw)
        )
        inner_fw = torch.trapezoid(integrand_fw, p2_fw, dim=2)
        C_FW = prefactor * torch.trapezoid(inner_fw * jac3, t3, dim=1)

        nets.append(multiplicity * coupling**2 * (C_BW - C_FW))

    return torch.cat(nets, dim=0)
