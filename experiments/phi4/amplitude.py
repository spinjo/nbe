import math

import torch

GUARD = 1e-6
EPS = 1e-50


def get_amp_NLO(p, particle, coupling, mu2, mc_samples):
    p1, p2, p3, p4 = p.unbind(dim=-2)
    channels = sum(bubble(particle, P, mu2, mc_samples)[0] for P in (p1 + p2, p1 - p3, p1 - p4))
    return -(coupling**3) * channels  # 2 M_LO M_NLO, M_LO = -coupling, 1/2 loop symmetry factor


def bubble(particle, P, mu2, mc_samples):
    m = particle.get_mass().reshape(-1, *([1] * (P.ndim - 2)))
    P0 = P[..., 0]
    Pabs = P[..., 1:].norm(dim=-1)
    B0_real, B0_imaginary = B0_onshell(P0**2 - Pabs**2, m, m, mu2)
    cut_real, cut_imaginary = matter_cut(particle, Pabs, P0, mc_samples)
    # both loop lines can go on shell and carry the same cut
    real = 1 / (16 * torch.pi**2) * B0_real + 2 * cut_real
    imaginary = 1 / (16 * torch.pi**2) * B0_imaginary + 2 * cut_imaginary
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


def matter_cut(particle, Pabs, P0, mc_samples):
    # INT dk (k/omega) f L / (16 pi^2 |P|) = eta/(4 dofs |P|) * E_q[L/k] under the bare measure q
    eta = particle.get_eta_density().reshape(-1, *([1] * (Pabs.ndim - 1)))
    prefactor = eta / (4 * particle.dofs * Pabs.clamp(min=EPS))
    P0, Pabs = P0.unsqueeze(-1), Pabs.unsqueeze(-1)
    alpha = P0**2 - Pabs**2  # P^2 + ma^2 - mb^2 at equal loop masses
    small_P = Pabs < GUARD * P0.abs()

    def integrand_real(k):
        omega = particle.get_energy(k)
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
        omega = particle.get_energy(k)

        B_sq = 4 * k**2 * Pabs**2
        A_plus = alpha - 2 * omega * P0
        A_minus = alpha + 2 * omega * P0

        theta_plus = (B_sq > A_plus**2).to(k.dtype)
        theta_minus = (B_sq > A_minus**2).to(k.dtype)

        # same change of measure as integrand_real: (k/omega)*g -> g/k
        result = -torch.pi * (theta_plus + theta_minus) / k.clamp(min=EPS)

        return torch.where(small_P, torch.zeros_like(result), result)

    # MC, not quadrature: the log|N/D| branches and theta steps sit at the unresolvable 2-body cut
    num_samples = mc_samples * int(math.prod(P0.shape[1:-1]))
    # the bare generator, not particle.sample(), which adds a fermion Pauli rejection
    state = particle._state
    samples = particle.generator.sample(state.gen_params, state.mass_T, num_samples)
    samples = samples.reshape(*P0.shape[:-1], mc_samples)

    integral_real = integrand_real(samples).mean(dim=-1)
    integral_imaginary = integrand_imaginary(samples).mean(dim=-1)

    real = prefactor * integral_real
    imaginary = prefactor * integral_imaginary
    return real, imaginary
