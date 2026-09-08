import math

import torch
from omegaconf import OmegaConf

GUARD = 1e-6
EPS = 1e-50


def get_amp_NLO(p, process_type, couplings, particles, idxa, idxb, mu2, cfg_NLO=None):
    p1, p2, p3, p4 = p.unbind(dim=-2)
    P_s, P_t, P_u = p1 + p2, p1 - p3, p1 - p4
    coupling = couplings[(idxa, idxb)]
    pa, pb = particles[idxa], particles[idxb]

    def bubble(particle_a, particle_b, P):
        return master_NLO(particle_a, particle_b, P, mu2, cfg_NLO)[0]

    def bath_bubble(P):  # the same channel summed over every species that can run in the loop
        return sum(
            couplings[(idxa, idx)] * couplings[(idxb, idx)] / 2 * bubble(pt, pt, P)
            for idx, pt in enumerate(particles)
        )

    if process_type == "self":
        channels = bubble(pa, pa, P_s) + bubble(pa, pa, P_t) + bubble(pa, pa, P_u)
        me_NLO_real = coupling**2 / 2 * channels
    elif process_type == "annihilation":
        me_NLO_real = coupling**2 * (bubble(pa, pb, P_t) + bubble(pa, pb, P_u)) + bath_bubble(P_s)
    elif process_type == "scattering":
        me_NLO_real = coupling**2 * (bubble(pa, pb, P_s) + bubble(pa, pb, P_u)) + bath_bubble(P_t)
    else:
        raise ValueError(f"Unknown process type: {process_type}")

    me_LO = -coupling
    return 2 * me_LO * me_NLO_real


def master_NLO(particle_a, particle_b, P, mu2, cfg_NLO=None):
    ma = particle_a.get_mass().reshape(-1, *([1] * (P.ndim - 2)))
    mb = particle_b.get_mass().reshape(-1, *([1] * (P.ndim - 2)))
    P0 = P[..., 0]
    Pabs = P[..., 1:].norm(dim=-1)
    P2 = P0**2 - Pabs**2
    B0_real, B0_imaginary = B0_onshell(P2, ma, mb, mu2)
    cut1_real, cut1_imaginary = master_cut1(particle_a, particle_b, Pabs, P0, cfg_NLO=cfg_NLO)
    real = 1 / (16 * torch.pi**2) * B0_real + cut1_real
    imaginary = 1 / (16 * torch.pi**2) * B0_imaginary + cut1_imaginary
    return real, imaginary


def B0_onshell(P2, ma, mb, mu2):
    massless = (ma**2 + mb**2) < EPS

    m_scale2 = (ma**2 + mb**2).clamp(min=EPS)
    small_P2 = P2.abs() < GUARD * m_scale2
    real_bare, imaginary = B0_MSbar(P2, ma, mb, mu2)
    real = real_bare - B0_MSbar_zeroP2(ma, mb, mu2)
    real = torch.where(small_P2, torch.zeros_like(real), real)
    imaginary = torch.where(small_P2, torch.zeros_like(imaginary), imaginary)

    real = torch.where(massless, real_bare, real)  # MSbar for the massless case
    return real, imaginary


def B0_MSbar_zeroP2(ma, mb, mu2):
    equal_mask = (ma - mb).abs() / (ma + mb).clamp(min=EPS) < GUARD
    numerator = torch.xlogy(mb**2, mb**2 / mu2) - torch.xlogy(ma**2, ma**2 / mu2)
    denom = torch.where(equal_mask, torch.ones_like(numerator), mb**2 - ma**2)
    real = 1 - numerator / denom
    real = torch.where(equal_mask, -torch.log(ma.clamp(min=EPS) ** 2 / mu2), real)
    return real


def B0_MSbar(P2, ma, mb, mu2):
    lmbda = (P2 - (ma + mb) ** 2) * (P2 - (ma - mb) ** 2)
    P2_safe = torch.where(P2.abs() > EPS, P2, torch.ones_like(P2))
    # torch.where carries a NaN gradient over from its discarded arm, so each arm below keeps
    # the other's domain out of its own logs, sqrts and divisions
    sqrt_lmbda = lmbda.clamp(min=0).sqrt()
    sqrt_minus_lmbda = (-lmbda).clamp(min=0).sqrt()

    def real_lmbda_ge0():
        term1 = 2 - torch.log(P2.abs().clamp(min=EPS) / mu2)
        xpls = (P2 + ma**2 - mb**2 + sqrt_lmbda) / (2 * P2_safe)
        xmns = (P2 + ma**2 - mb**2 - sqrt_lmbda) / (2 * P2_safe)

        def term(x):
            return torch.xlogy(1 - x, (1 - x).abs()) + torch.xlogy(x, x.abs())

        return term1 - term(xpls) - term(xmns)

    def real_lmbda_le0():
        alpha = (P2 + ma**2 - mb**2) / (2 * P2_safe)
        log_ma2 = torch.log((ma**2).clamp(min=EPS) / mu2)
        log_mb2 = torch.log((mb**2).clamp(min=EPS) / mu2)
        term1 = 2 - (1 - alpha) * log_mb2 - alpha * log_ma2
        term2 = -sqrt_minus_lmbda / P2_safe * torch.atan2(sqrt_minus_lmbda, ma**2 + mb**2 - P2_safe)
        return term1 + term2

    real = torch.where(lmbda >= 0, real_lmbda_ge0(), real_lmbda_le0())
    imaginary = torch.where(
        P2 > (ma + mb) ** 2, torch.pi * sqrt_lmbda / P2_safe, torch.zeros_like(P2)
    )
    return real, imaginary


def master_cut1_signed(particle_a, particle_b, Pabs, P0, cfg_NLO=None):
    # Under the bare generator measure q = dofs*k^2*f/(4 pi^2 omega eta), the matter cut
    # INT dk (k/omega) f_a(k) L(k) / (16 pi^2 |P|) is a normalized expectation E_q[L/k]: the
    # integrand carries L/k and the prefactor eta/(4*dofs*|P|), with eta the particle's own
    # occupation scale (a fermion would additionally need the Pauli reweight q carries).
    eta_a = particle_a.get_eta_density().reshape(-1, *([1] * (Pabs.ndim - 1)))
    prefactor = eta_a / (4 * particle_a.dofs * Pabs.clamp(min=EPS))
    P0, Pabs = P0.unsqueeze(-1), Pabs.unsqueeze(-1)
    P2 = P0**2 - Pabs**2
    # ma/mb shape (Ns, 1, 1) broadcast against (Ns, N, 1) kinematics
    ma = particle_a.get_mass().reshape(-1, *([1] * (P0.ndim - 1)))
    mb = particle_b.get_mass().reshape(-1, *([1] * (P0.ndim - 1)))
    alpha = P2 + ma**2 - mb**2
    small_P = Pabs < GUARD * P0.abs()

    def integrand_real(k):
        omega = particle_a.get_energy(k)
        B = 2 * k * Pabs
        B2 = B**2
        ApAm = alpha**2 - 4 * omega**2 * P0**2
        two_alpha_B = 2 * alpha * B
        N = ApAm + two_alpha_B + B2
        D = ApAm - two_alpha_B + B2

        log_ratio = torch.log(N.abs().clamp(min=EPS)) - torch.log(D.abs().clamp(min=EPS))

        # log1p where |N/D - 1| is small
        D_safe = torch.where(D.abs() > EPS, D, torch.ones_like(D))
        log1p_arg = (4 * alpha * B) / D_safe
        use_log1p = (log1p_arg.abs() < 0.5) & (D.abs() > EPS)
        log_ratio = torch.where(use_log1p, torch.log1p(log1p_arg), log_ratio)

        normal = log_ratio / k.clamp(min=EPS)

        # |P| -> 0 limit: log_ratio -> 4*alpha*B/D with B = 2*k*|P|, D -> ApAm
        ApAm_safe = torch.where(ApAm.abs() > EPS, ApAm, torch.ones_like(ApAm) * EPS)
        limit_inner = 8 * alpha * Pabs.clamp(min=EPS) / ApAm_safe

        return torch.where(small_P, limit_inner, normal)

    def integrand_imaginary(k):
        omega = particle_a.get_energy(k)

        B_sq = 4 * k**2 * Pabs**2
        A_plus = alpha - 2 * omega * P0
        A_minus = alpha + 2 * omega * P0

        theta_plus = (B_sq > A_plus**2).to(k.dtype)
        theta_minus = (B_sq > A_minus**2).to(k.dtype)

        # same change of measure as integrand_real: (k/omega)*g -> g/k
        result = -torch.pi * (theta_plus + theta_minus) / k.clamp(min=EPS)

        return torch.where(small_P, torch.zeros_like(result), result)

    # MC over the loop momentum: log|N/D| branches and the theta steps sit at the two-particle
    # cut, which no fixed quadrature grid resolves. The amplitude enters the collision integrand
    # linearly, so the plain mean is unbiased at any mc_samples.
    cfg_NLO = OmegaConf.create(cfg_NLO or {"mc_samples": 32})
    mc_samples = cfg_NLO.mc_samples
    num_samples = mc_samples * int(math.prod(P0.shape[1:-1]))
    # the bare generator measure, not particle.sample(), whose fermion branch applies a Pauli
    # rejection and so draws from a different density
    state = particle_a._state
    samples = particle_a.generator.sample(state.gen_params, state.mass_T, num_samples)
    samples = samples.reshape(*P0.shape[:-1], mc_samples)

    # the draw already carries q, so do not divide by the proposal density
    integral_real = integrand_real(samples).mean(dim=-1)
    integral_imaginary = integrand_imaginary(samples).mean(dim=-1)

    real = prefactor * integral_real
    imaginary = prefactor * integral_imaginary
    return real, imaginary


def master_cut1(particle_a, particle_b, *args, **kwargs):
    real_1, imaginary_1 = master_cut1_signed(particle_a, particle_b, *args, **kwargs)
    if particle_a is particle_b:  # the two orderings are the same integral (every self-energy leg)
        return 2 * real_1, 2 * imaginary_1
    real_2, imaginary_2 = master_cut1_signed(particle_b, particle_a, *args, **kwargs)
    return real_1 + real_2, imaginary_1 + imaginary_2
