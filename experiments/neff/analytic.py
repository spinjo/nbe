"""Exact decoupled-EM-sector reference for the neff fixed-background runs (validation only, NOT the
production code path). With the nu-coupling off, comoving EM entropy s_EM = (rho_EM + P_EM)/T is
conserved, so T_EM(x) solves s_gamma(T) + s_e(T, m_e(x)) = s_EM(x0) -- a machine-precision root-find
whose asymptote is the exact (11/4)^(1/3) (electrons fully annihilated -> only the photon carries the
EM entropy). This is the curve the marched T_EM is *measured against* (accuracy must emerge, not be
imposed); the shared moment routine EquilibriumParticle._get_equi_moments means its systematic error
cancels against the marched solve, so max|T_EM - T_ref| isolates the integrator's discretization error.
"""

import math

import torch

from beans.particle import EquilibriumParticle

# electron -> photon entropy transfer asymptote: T_EM/T_EM,0 -> (11/4)^(1/3) as x -> infinity
T_EM_ASYMPTOTE = (11.0 / 4.0) ** (1.0 / 3.0)  # 1.401017...


def make_electron(me, mass0, dofs_e, n_dist=100, num_laggauss=16):
    """A fixed-T fermion whose _get_equi_moments provides rho_e/P_e/eta_e at arbitrary (T, m)."""
    return EquilibriumParticle(
        mass=me,
        is_boson=False,
        temperature=1.0,
        dofs=dofs_e,
        mass0=mass0,
        n_dist=n_dist,
        num_laggauss=num_laggauss,
    )


def _rho_P_e(electron, T, m):
    gp_dtype = torch.float64
    Tt = torch.tensor([[T]], dtype=gp_dtype)
    mt = torch.tensor([[m]], dtype=gp_dtype)
    zero = torch.zeros_like(Tt)
    _, _, rho_e, P_e, _ = electron._get_equi_moments(
        temperature=Tt, chemical_potential=zero, mass=mt
    )
    return float(rho_e), float(P_e)


def em_entropy(electron, T, m):
    # comoving EM entropy density s = (rho + P)/T for photon (pi^2/15 T^4, massless) + electron
    rho_e, P_e = _rho_P_e(electron, T, m)
    rho_g = math.pi**2 / 15 * T**4
    P_g = rho_g / 3
    return (rho_e + P_e + rho_g + P_g) / T


def em_temperature_entropy(
    logx, *, logx0, me, mass0, dofs_e, T0=1.0, n_dist=100, num_laggauss=16, electron=None, tol=1e-14
):
    """Exact T_EM(logx) from entropy conservation s(T, m_e(x)) = s(T0, m_e(x0)). Monotone in T, so a
    log-T bisection on [T0, 1.5 T0]. `electron` can be reused across calls to avoid rebuilding."""
    if electron is None:
        electron = make_electron(me, mass0, dofs_e, n_dist=n_dist, num_laggauss=num_laggauss)
    m0 = math.exp(logx0) * me / mass0
    S0 = em_entropy(electron, T0, m0)
    m = math.exp(logx) * me / mass0

    def f(T):
        return em_entropy(electron, T, m) - S0

    lo, hi = T0, 1.5 * T0
    if f(lo) >= 0.0:  # x == x0 (or numerically no rise): T == T0 exactly
        return lo
    u_lo, u_hi = math.log(lo), math.log(hi)
    for _ in range(200):
        u_mid = 0.5 * (u_lo + u_hi)
        if f(math.exp(u_mid)) < 0.0:
            u_lo = u_mid
        else:
            u_hi = u_mid
        if u_hi - u_lo < tol:
            break
    return math.exp(0.5 * (u_lo + u_hi))


def neff_from_densities(rho_nu_total, T_EM, rho_gamma=None):
    # PDF eq. 245/247: N_eff = (8/7)(11/4)^(4/3) rho_nu / rho_gamma. rho_gamma defaults to the analytic
    # massless-photon pi^2/15 T_EM^4; pass the trained photon's get_energy_density() to read it off the
    # particle state instead (equal by construction). The step-2 (Run B/C) observable.
    if rho_gamma is None:
        rho_gamma = math.pi**2 / 15 * T_EM**4
    return 8.0 / 7.0 * (11.0 / 4.0) ** (4.0 / 3.0) * rho_nu_total / rho_gamma
