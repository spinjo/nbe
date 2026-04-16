import math

import torch


def get_amp_NLO(
    p, process_type, couplings, particles, idxa, idxb, mu2, cache: str = "default", cfg_NLO=None
):
    p1, p2, p3, p4 = p.unbind(dim=-2)
    kwargs = {"mu2": mu2, "cache": cache, "cfg_NLO": cfg_NLO}

    me_LO = -couplings[(idxa, idxb)]
    if process_type == "self":
        particle = particles[idxa]
        s_real, _, log_prob_s = master_NLO(particle, particle, p1 + p2, **kwargs)
        t_real, _, log_prob_t = master_NLO(particle, particle, p1 - p3, **kwargs)
        u_real, _, log_prob_u = master_NLO(particle, particle, p1 - p4, **kwargs)
        prefactor = couplings[(idxa, idxb)] ** 2 / 2
        me_NLO_real = prefactor * (s_real + t_real + u_real)
        log_prob = log_prob_s + log_prob_t + log_prob_u
    elif process_type == "annihilation":
        prefactor1 = couplings[(idxa, idxb)] ** 2
        t_real, _, log_prob_t = master_NLO(particles[idxa], particles[idxb], p1 - p3, **kwargs)
        u_real, _, log_prob_u = master_NLO(particles[idxa], particles[idxb], p1 - p4, **kwargs)
        term1 = prefactor1 * (t_real + u_real)
        log_prob = log_prob_t + log_prob_u

        term2 = 0.0
        for idx in range(len(particles)):
            prefactor2 = couplings[(idxa, idx)] * couplings[(idxb, idx)] / 2
            s_real, _, log_prob_s = master_NLO(particles[idx], particles[idx], p1 + p2, **kwargs)
            term2 += prefactor2 * s_real
            log_prob += log_prob_s

        me_NLO_real = term1 + term2
    elif process_type == "scattering":
        prefactor1 = couplings[(idxa, idxb)] ** 2
        s_real, _, log_prob_s = master_NLO(particles[idxa], particles[idxb], p1 + p2, **kwargs)
        u_real, _, log_prob_u = master_NLO(particles[idxa], particles[idxb], p1 - p4, **kwargs)
        term1 = prefactor1 * (s_real + u_real)
        log_prob = log_prob_s + log_prob_u

        term2 = 0.0
        for idx in range(len(particles)):
            prefactor2 = couplings[(idxa, idx)] * couplings[(idxb, idx)] / 2
            t_real, _, log_prob_t = master_NLO(particles[idx], particles[idx], p1 - p3, **kwargs)
            term2 += prefactor2 * t_real
            log_prob += log_prob_t

        me_NLO_real = term1 + term2
    else:
        raise ValueError(f"Unknown process type: {process_type}")

    amp_NLO = 2 * me_LO * me_NLO_real
    assert torch.isfinite(amp_NLO).all()
    return amp_NLO, log_prob


def master_NLO(particle_a, particle_b, P, mu2, cache: str = "default", cfg_NLO=None):
    ma = particle_a.get_mass(cache).reshape(-1, *([1] * (P.ndim - 2)))
    mb = particle_b.get_mass(cache).reshape(-1, *([1] * (P.ndim - 2)))
    P0 = P[..., 0]
    Pabs = P[..., 1:].norm(dim=-1)
    P2 = P0**2 - Pabs**2
    B0_real, B0_imaginary = B0_onshell(P2, ma, mb, mu2)
    cut1_real, cut1_imaginary, log_prob = master_cut1(
        particle_a, particle_b, Pabs, P0, cache, cfg_NLO=cfg_NLO
    )
    # TODO: cut2 imaginary contribution
    real = 1 / (16 * torch.pi**2) * B0_real + cut1_real
    imaginary = 1 / (16 * torch.pi**2) * B0_imaginary + cut1_imaginary
    assert torch.isfinite(real).all()
    assert torch.isfinite(imaginary).all()
    return real, imaginary, log_prob


def B0_onshell(P2, ma, mb, mu2, guard=1e-6, eps=1e-50):
    massless = (ma**2 + mb**2) < eps

    m_scale2 = (ma**2 + mb**2).clamp(min=eps)
    small_P2 = P2.abs() < guard * m_scale2
    real_bare, imaginary = B0_MSbar(P2, ma, mb, mu2)
    real = real_bare - B0_MSbar_zeroP2(ma, mb, mu2)
    real = torch.where(small_P2, torch.zeros_like(real), real)
    imaginary = torch.where(small_P2, torch.zeros_like(imaginary), imaginary)

    real = torch.where(massless, real_bare, real)  # use MSbar for massless case
    assert torch.isfinite(real).all()
    assert torch.isfinite(imaginary).all()
    return real, imaginary


def B0_MSbar_zeroP2(ma, mb, mu2, guard=1e-6, eps=1e-50):
    equal_mask = (ma - mb).abs() / (ma + mb).clamp(min=eps) < guard
    numerator = torch.xlogy(mb**2, mb**2 / mu2) - torch.xlogy(ma**2, ma**2 / mu2)
    denom = torch.where(equal_mask, torch.ones_like(numerator), mb**2 - ma**2)
    real = 1 - numerator / denom
    real = torch.where(equal_mask, -torch.log(ma.clamp(min=eps) ** 2 / mu2), real)
    assert torch.isfinite(real).all()
    return real


def B0_MSbar(P2, ma, mb, mu2, eps=1e-50):
    lmbda = (P2 - (ma + mb) ** 2) * (P2 - (ma - mb) ** 2)
    P2_safe = torch.where(P2.abs() > eps, P2, torch.ones_like(P2))  # avoid garbage propagation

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
    assert torch.isfinite(real).all()
    assert torch.isfinite(imaginary).all()
    return real, imaginary


def master_cut1_signed(
    particle_a, particle_b, Pabs, P0, cache: str = "default", guard=1e-6, eps=1e-50, cfg_NLO=None
):
    prefactor = 1 / (16 * torch.pi**2 * Pabs.clamp(min=eps))
    P0, Pabs = P0.unsqueeze(-1), Pabs.unsqueeze(-1)
    P2 = P0**2 - Pabs**2
    ma = particle_a.get_mass(cache).reshape(-1, *([1] * P0.ndim))
    mb = particle_b.get_mass(cache).reshape(-1, *([1] * P0.ndim))
    alpha = P2 + ma**2 - mb**2
    small_P = Pabs < guard * P0.abs()

    def integrand_real(k):
        omega = particle_a.get_energy(k.flatten(start_dim=1), cache).reshape(k.shape)
        B = 2 * k * Pabs
        B2 = B**2
        ApAm = alpha**2 - 4 * omega**2 * P0**2
        two_alpha_B = 2 * alpha * B
        N = ApAm + two_alpha_B + B2
        D = ApAm - two_alpha_B + B2

        # default: seperate logs (good except for N=D)
        log_ratio = torch.log(N.abs().clamp(min=eps)) - torch.log(D.abs().clamp(min=eps))

        # if |N/D-1| is small, use log1p
        D_safe = torch.where(D.abs() > eps, D, torch.ones_like(D))
        log1p_arg = (4 * alpha * B) / D_safe
        use_log1p = (log1p_arg.abs() < 0.5) & (D.abs() > eps)
        log_ratio = torch.where(use_log1p, torch.log1p(log1p_arg), log_ratio)

        normal = k / omega * log_ratio

        # special treatment for |P| -> 0
        ApAm_safe = torch.where(ApAm.abs() > eps, ApAm, torch.ones_like(ApAm) * eps)
        limit_inner = 8 * alpha * k**2 * Pabs.clamp(min=eps) / (omega * ApAm_safe)

        result = torch.where(small_P, limit_inner, normal)
        assert torch.isfinite(result).all()
        return result

    def integrand_imaginary(k):
        omega = particle_a.get_energy(k.flatten(start_dim=1), cache).reshape(k.shape)

        B_sq = 4 * k**2 * Pabs**2
        A_plus = alpha - 2 * omega * P0
        A_minus = alpha + 2 * omega * P0

        theta_plus = (B_sq > A_plus**2).to(k.dtype)
        theta_minus = (B_sq > A_minus**2).to(k.dtype)

        result = -torch.pi * k / omega * (theta_plus + theta_minus)

        result = torch.where(small_P, torch.zeros_like(result), result)
        assert torch.isfinite(result).all()
        return result

    cfg_NLO = {} if cfg_NLO is None else cfg_NLO
    strategy = cfg_NLO.get("strategy", "mc")
    if strategy == "laggauss":
        num_laggauss = cfg_NLO.get("num_laggauss", 16)
        kwargs = {"cache": cache, "arg_shape": Pabs.shape[1:-1], "num_laggauss": num_laggauss}

        integral_real = particle_a.generator.general_moment(integrand_real, **kwargs)
        integral_imaginary = particle_a.generator.general_moment(integrand_imaginary, **kwargs)
        log_prob = 0.0
    elif strategy == "mc":
        mc_samples = cfg_NLO.get("mc_samples", 1)
        num_samples = mc_samples * int(math.prod(P0.shape[1:-1]))
        samples, log_prob = particle_a.sample(num_samples, cache=cache)
        samples = samples.reshape(*P0.shape[:-1], mc_samples)
        log_prob = log_prob.reshape(*P0.shape[:-1], mc_samples)

        integrand_real = integrand_real(samples) / log_prob.exp()
        integrand_imaginary = integrand_imaginary(samples) / log_prob.exp()
        integral_real = integrand_real.mean(dim=-1)
        integral_imaginary = integrand_imaginary.mean(dim=-1)
        log_prob = log_prob.sum(dim=-1)
    else:
        raise ValueError(f"Unknown loop integration strategy: {strategy}")

    real = prefactor * integral_real
    imaginary = prefactor * integral_imaginary
    assert torch.isfinite(real).all()
    assert torch.isfinite(imaginary).all()
    return real, imaginary, log_prob


def master_cut1(particle_a, particle_b, *args, **kwargs):
    real_1, imaginary_1, log_prob_1 = master_cut1_signed(particle_a, particle_b, *args, **kwargs)
    real_2, imaginary_2, log_prob_2 = master_cut1_signed(particle_b, particle_a, *args, **kwargs)
    real = real_1 + real_2
    imaginary = imaginary_1 + imaginary_2
    log_prob = log_prob_1 + log_prob_2
    return real, imaginary, log_prob
