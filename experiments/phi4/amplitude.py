import math

import torch
from omegaconf import OmegaConf


def get_amp_NLO(p, process_type, couplings, particles, idxa, idxb, mu2, cfg_NLO=None):
    p1, p2, p3, p4 = p.unbind(dim=-2)
    kwargs = {"mu2": mu2, "cfg_NLO": cfg_NLO}

    me_LO = -couplings[(idxa, idxb)]
    if process_type == "self":
        particle = particles[idxa]
        s_real, _ = master_NLO(particle, particle, p1 + p2, **kwargs)
        t_real, _ = master_NLO(particle, particle, p1 - p3, **kwargs)
        u_real, _ = master_NLO(particle, particle, p1 - p4, **kwargs)
        prefactor = couplings[(idxa, idxb)] ** 2 / 2
        me_NLO_real = prefactor * (s_real + t_real + u_real)
    elif process_type == "annihilation":
        prefactor1 = couplings[(idxa, idxb)] ** 2
        t_real, _ = master_NLO(particles[idxa], particles[idxb], p1 - p3, **kwargs)
        u_real, _ = master_NLO(particles[idxa], particles[idxb], p1 - p4, **kwargs)
        term1 = prefactor1 * (t_real + u_real)

        term2 = 0.0
        for idx in range(len(particles)):
            prefactor2 = couplings[(idxa, idx)] * couplings[(idxb, idx)] / 2
            s_real, _ = master_NLO(particles[idx], particles[idx], p1 + p2, **kwargs)
            term2 += prefactor2 * s_real

        me_NLO_real = term1 + term2
    elif process_type == "scattering":
        prefactor1 = couplings[(idxa, idxb)] ** 2
        s_real, _ = master_NLO(particles[idxa], particles[idxb], p1 + p2, **kwargs)
        u_real, _ = master_NLO(particles[idxa], particles[idxb], p1 - p4, **kwargs)
        term1 = prefactor1 * (s_real + u_real)

        term2 = 0.0
        for idx in range(len(particles)):
            prefactor2 = couplings[(idxa, idx)] * couplings[(idxb, idx)] / 2
            t_real, _ = master_NLO(particles[idx], particles[idx], p1 - p3, **kwargs)
            term2 += prefactor2 * t_real

        me_NLO_real = term1 + term2
    else:
        raise ValueError(f"Unknown process type: {process_type}")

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


def B0_onshell(P2, ma, mb, mu2, guard=1e-6, eps=1e-50):
    massless = (ma**2 + mb**2) < eps

    m_scale2 = (ma**2 + mb**2).clamp(min=eps)
    small_P2 = P2.abs() < guard * m_scale2
    real_bare, imaginary = B0_MSbar(P2, ma, mb, mu2)
    real = real_bare - B0_MSbar_zeroP2(ma, mb, mu2)
    real = torch.where(small_P2, torch.zeros_like(real), real)
    imaginary = torch.where(small_P2, torch.zeros_like(imaginary), imaginary)

    real = torch.where(massless, real_bare, real)  # MSbar for the massless case
    return real, imaginary


def B0_MSbar_zeroP2(ma, mb, mu2, guard=1e-6, eps=1e-50):
    equal_mask = (ma - mb).abs() / (ma + mb).clamp(min=eps) < guard
    numerator = torch.xlogy(mb**2, mb**2 / mu2) - torch.xlogy(ma**2, ma**2 / mu2)
    denom = torch.where(equal_mask, torch.ones_like(numerator), mb**2 - ma**2)
    real = 1 - numerator / denom
    real = torch.where(equal_mask, -torch.log(ma.clamp(min=eps) ** 2 / mu2), real)
    return real


def B0_MSbar(P2, ma, mb, mu2, eps=1e-50):
    lmbda = (P2 - (ma + mb) ** 2) * (P2 - (ma - mb) ** 2)
    P2_safe = torch.where(P2.abs() > eps, P2, torch.ones_like(P2))

    def real_lmbda_ge0(lmbda):
        term1 = 2 - torch.log(P2.abs().clamp(min=eps) / mu2)
        lmbda = lmbda.clamp(min=0)
        xpls = (P2 + ma**2 - mb**2 + lmbda.sqrt()) / (2 * P2_safe)
        xmns = (P2 + ma**2 - mb**2 - lmbda.sqrt()) / (2 * P2_safe)

        def term(x):
            result = torch.xlogy(1 - x, (1 - x).abs()) + torch.xlogy(x, x.abs())
            return result

        result = term1 - term(xpls) - term(xmns)
        return result

    def real_lmbda_le0(lmbda):
        alpha = (P2 + ma**2 - mb**2) / (2 * P2_safe)
        term1 = 2 - (1 - alpha) * torch.log(mb**2 / mu2) - alpha * torch.log(ma**2 / mu2)
        sqrt_minus_lmbda = (-lmbda).clamp(min=0).sqrt()
        term2 = -sqrt_minus_lmbda / P2_safe * torch.atan2(sqrt_minus_lmbda, ma**2 + mb**2 - P2_safe)
        result = term1 + term2
        return result

    real = torch.where(lmbda >= 0, real_lmbda_ge0(lmbda), real_lmbda_le0(lmbda))
    imaginary = torch.where(
        P2 > (ma + mb) ** 2, torch.pi * lmbda.clamp(min=0).sqrt() / P2, torch.zeros_like(P2)
    )
    return real, imaginary


def master_cut1_signed(particle_a, particle_b, Pabs, P0, guard=1e-6, eps=1e-50, cfg_NLO=None):
    # The matter cut is INT dk (k/omega) f_a(k) L(k) / (16 pi^2 |P|), but the loop integrators below
    # return a NORMALIZED expectation E_q[.] over the bare generator measure
    # q = dofs*k^2*f/(4 pi^2 omega eta). Substituting, INT dk (k/omega) f L = (4 pi^2 eta/dofs) E_q[L/k],
    # so the integrand carries L/k and the prefactor carries eta/(4*dofs*|P|). eta is the particle's
    # own occupation scale: for the bosons phi4 ships get_eta_density() IS the bare eta the measure
    # normalizes to (a fermion would additionally need the Pauli reweight q carries).
    eta_a = particle_a.get_eta_density().reshape(-1, *([1] * (Pabs.ndim - 1)))
    prefactor = eta_a / (4 * particle_a.dofs * Pabs.clamp(min=eps))
    P0, Pabs = P0.unsqueeze(-1), Pabs.unsqueeze(-1)
    P2 = P0**2 - Pabs**2
    # ma/mb shape (Ns, 1, 1) broadcast against (Ns, N, 1) kinematics
    ma = particle_a.get_mass().reshape(-1, *([1] * (P0.ndim - 1)))
    mb = particle_b.get_mass().reshape(-1, *([1] * (P0.ndim - 1)))
    alpha = P2 + ma**2 - mb**2
    small_P = Pabs < guard * P0.abs()

    def integrand_real(k):
        omega = particle_a.get_energy(k)
        B = 2 * k * Pabs
        B2 = B**2
        ApAm = alpha**2 - 4 * omega**2 * P0**2
        two_alpha_B = 2 * alpha * B
        N = ApAm + two_alpha_B + B2
        D = ApAm - two_alpha_B + B2

        log_ratio = torch.log(N.abs().clamp(min=eps)) - torch.log(D.abs().clamp(min=eps))

        # log1p where |N/D - 1| is small
        D_safe = torch.where(D.abs() > eps, D, torch.ones_like(D))
        log1p_arg = (4 * alpha * B) / D_safe
        use_log1p = (log1p_arg.abs() < 0.5) & (D.abs() > eps)
        log_ratio = torch.where(use_log1p, torch.log1p(log1p_arg), log_ratio)

        normal = log_ratio / k.clamp(min=eps)

        # |P| -> 0 limit: log_ratio -> 4*alpha*B/D with B = 2*k*|P|, D -> ApAm
        ApAm_safe = torch.where(ApAm.abs() > eps, ApAm, torch.ones_like(ApAm) * eps)
        limit_inner = 8 * alpha * Pabs.clamp(min=eps) / ApAm_safe

        result = torch.where(small_P, limit_inner, normal)
        return result

    def integrand_imaginary(k):
        omega = particle_a.get_energy(k)

        B_sq = 4 * k**2 * Pabs**2
        A_plus = alpha - 2 * omega * P0
        A_minus = alpha + 2 * omega * P0

        theta_plus = (B_sq > A_plus**2).to(k.dtype)
        theta_minus = (B_sq > A_minus**2).to(k.dtype)

        # same change of measure as integrand_real: (k/omega)*g -> g/k
        result = -torch.pi * (theta_plus + theta_minus) / k.clamp(min=eps)

        result = torch.where(small_P, torch.zeros_like(result), result)
        return result

    def cut_points():
        """|roots| of N(k) = C2 k^2 + C1 k + C0 in k > 0 -- the two-particle cut, where log|N/D| has
        its branch points and the imaginary part steps. D(k) = N(-k), so D contributes no further
        points. Below threshold the discriminant is negative and both collapse to 0 (no split)."""
        C2, C1, C0 = -4 * P2, 4 * alpha * Pabs, alpha**2 - 4 * P0**2 * ma**2
        disc = C1**2 - 4 * C0 * C2
        sqrt_disc = disc.clamp(min=0.0).sqrt()
        quad = torch.where(C2.abs() > eps, 2 * C2, torch.ones_like(C2))
        linear = -C0 / torch.where(C1.abs() > eps, C1, torch.ones_like(C1))  # C2 -> 0: one root
        degenerate = C2.abs() <= guard * C1.abs()
        roots = [
            torch.where(degenerate, linear, (-C1 + sign * sqrt_disc) / quad) for sign in (1, -1)
        ]
        return torch.cat([torch.where(disc > 0, r.abs(), torch.zeros_like(r)) for r in roots], -1)

    cfg_NLO = OmegaConf.create(cfg_NLO or {"strategy": "laggauss", "num_quad": 32, "mc_samples": 1})
    strategy = cfg_NLO.strategy
    if strategy == "laggauss":  # the deterministic branch; Gauss-Legendre panels split at the cut
        breaks = cut_points()
        num_quad = cfg_NLO.num_quad
        integral_real = particle_a.loop_moment_panels(integrand_real, breaks, num_quad)
        integral_imaginary = particle_a.loop_moment_panels(integrand_imaginary, breaks, num_quad)
    elif strategy == "mc":
        mc_samples = cfg_NLO.mc_samples
        num_samples = mc_samples * int(math.prod(P0.shape[1:-1]))
        # the BARE generator measure loop_moment integrates against, not particle.sample(), whose
        # fermion branch applies a Pauli rejection and so draws from a different density
        state = particle_a._state
        samples = particle_a.generator.sample(state.gen_params, state.mass_T, num_samples)
        samples = samples.reshape(*P0.shape[:-1], mc_samples)

        # plain MC estimate of the same E_q[integrand]: the draw already carries q, so do NOT
        # divide by the proposal density
        integral_real = integrand_real(samples).mean(dim=-1)
        integral_imaginary = integrand_imaginary(samples).mean(dim=-1)
    else:
        raise ValueError(f"Unknown loop integration strategy: {strategy}")

    real = prefactor * integral_real
    imaginary = prefactor * integral_imaginary
    return real, imaginary


def master_cut1(particle_a, particle_b, *args, **kwargs):
    real_1, imaginary_1 = master_cut1_signed(particle_a, particle_b, *args, **kwargs)
    if (
        particle_a is particle_b
    ):  # the two orderings are the same quadrature (every self-energy leg)
        return 2 * real_1, 2 * imaginary_1
    real_2, imaginary_2 = master_cut1_signed(particle_b, particle_a, *args, **kwargs)
    return real_1 + real_2, imaginary_1 + imaginary_2
