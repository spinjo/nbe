"""Exact decoupled-EM-sector reference for the neff fixed-background runs (validation only, not the
production code path). With nu-coupling off, comoving EM entropy s_EM = (rho_EM + P_EM)/T is conserved,
so T_EM(x) solves s_gamma(T) + s_e(T, m_e(x)) = s_EM(x0) via machine-precision root-find; the ideal-gas
asymptote is exact (11/4)^(1/3). Shares EquilibriumParticle._get_equi_moments with the marched solve so
systematic error cancels: max|T_EM - T_ref| isolates the integrator's discretization error. Pass `qed`
to keep that property with the finite-T QED EoS corrections switched on."""

import math

import torch

from beans.particle import EquilibriumParticle

# electron -> photon entropy transfer asymptote: T_EM/T_EM,0 -> (11/4)^(1/3) as x -> infinity
T_EM_ASYMPTOTE = (11.0 / 4.0) ** (1.0 / 3.0)  # 1.401017...


def make_electron(me, mass0, dofs_e, n_dist=100, num_quad=32, quadrature="hermgauss"):
    """A fixed-T fermion whose _get_equi_moments provides rho_e/P_e/eta_e at arbitrary (T, m). The
    reference must share the marched electron's quadrature so max|T_EM-T_ref| isolates the integrator
    (not a residual quadrature mismatch between the two)."""
    return EquilibriumParticle(
        mass=me,
        is_boson=False,
        temperature=1.0,
        dofs=dofs_e,
        mass0=mass0,
        n_dist=n_dist,
        num_quad=num_quad,
        quadrature=quadrature,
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


def em_entropy(electron, T, m, qed=None):
    # comoving EM entropy density s = (rho + P)/T for photon (pi^2/15 T^4, massless) + electron
    rho_e, P_e = _rho_P_e(electron, T, m)
    rho_g = math.pi**2 / 15 * T**4
    P_g = rho_g / 3
    s = (rho_e + P_e + rho_g + P_g) / T
    if qed is not None:  # the O(e^2/e^3) EoS correction is part of the equilibrium plasma's entropy
        Tt = torch.tensor([[T]], dtype=torch.float64)
        rho_q, P_q = qed(Tt, torch.tensor([[m]], dtype=torch.float64))
        s = s + (float(rho_q) + float(P_q)) / T
    return s


def em_temperature_entropy(
    logx,
    *,
    logx0,
    me,
    mass0,
    dofs_e,
    T0=1.0,
    n_dist=100,
    num_quad=32,
    electron=None,
    tol=1e-14,
    qed=None,
):
    """Exact T_EM(logx) from entropy conservation s(T, m_e(x)) = s(T0, m_e(x0)). Monotone in T, so a
    log-T bisection on [T0, 1.5 T0]. `electron` can be reused across calls to avoid rebuilding.

    `qed` is EMParticle.qed_eos (or None): pass the march's own correction so the reference tracks the
    same EoS. Without it a qed_order > 0 march departs from this curve by the whole QED signal, which
    swamps the solver meters that read max|T_EM - T_ref| (the asymptote meter is unaffected -- it
    compares against the ideal (11/4)^(1/3), so it is what measures the QED shift)."""
    if electron is None:
        electron = make_electron(me, mass0, dofs_e, n_dist=n_dist, num_quad=num_quad)
    m0 = math.exp(logx0) * me / mass0
    S0 = em_entropy(electron, T0, m0, qed=qed)
    m = math.exp(logx) * me / mass0

    def f(T):
        return em_entropy(electron, T, m, qed=qed) - S0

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
    # rho_gamma stays IDEAL under model.background.qed_order > 0: by the standard convention the QED
    # EoS correction belongs to the plasma and enters N_eff only through T_EM (Bennett 1911.04504).
    if rho_gamma is None:
        rho_gamma = math.pi**2 / 15 * T_EM**4
    return 8.0 / 7.0 * (11.0 / 4.0) ** (4.0 / 3.0) * rho_nu_total / rho_gamma
