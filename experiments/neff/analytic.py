"""Exact decoupled-EM-sector reference for the neff fixed-background runs (validation only, not the
production code path). With nu-coupling off, comoving EM entropy s_EM = (rho_EM + P_EM)/T is conserved,
so T_EM(x) solves s_gamma(T) + s_e(T, m_e(x)) = s_EM(x0) via machine-precision root-find; the ideal-gas
asymptote is exact (11/4)^(1/3). Shares EquilibriumParticle._get_equi_moments with the marched solve so
systematic error cancels: max|T_EM - T_ref| isolates the integrator's discretization error. Pass `qed`
to keep that property with the finite-T QED EoS corrections switched on, and `bsm` for the extra
equilibrium species of the BSM runs -- there the asymptote is no longer (11/4)^(1/3) and comes from
`em_asymptote` instead.

The photon is the CLOSED-FORM massless boson dofs_g*pi^2/30*T^4, where the marched photon particle
carries the n_dist-truncated Bose k-series: the series sits 3.0e-7 relative low at n_dist=100 (4.6e-6
at n_dist=40), so the two rho_gamma agree only to that much.
"""

import math

import torch

from beans.particle import EquilibriumParticle

# electron -> photon entropy transfer asymptote: T_EM/T_EM,0 -> (11/4)^(1/3) as x -> infinity
T_EM_ASYMPTOTE = (11.0 / 4.0) ** (1.0 / 3.0)  # 1.401017...


def make_electron(me, mass0, dofs_e, num_quad=32, quadrature="hermgauss"):
    """A fixed-T fermion whose _get_equi_moments provides rho_e/P_e/eta_e at arbitrary (T, m). Share
    the marched electron's quadrature rule AND node count, else max|T_EM-T_ref| reports the mismatch
    between the two as integrator error. (No `n_dist`: EquilibriumParticle reads it for bosons only.)
    """
    return EquilibriumParticle(
        mass=me,
        is_boson=False,
        temperature=1.0,
        dofs=dofs_e,
        mass0=mass0,
        num_quad=num_quad,
        quadrature=quadrature,
    )


def _scalars(T, m):
    # (1, 1) float64 pair on the DEFAULT device; the qed/bsm callables hop them onto the particle's
    return (
        torch.tensor([[T]], dtype=torch.float64),
        torch.tensor([[m]], dtype=torch.float64),
    )


def _rho_P_e(electron, T, m):
    Tt, mt = _scalars(T, m)
    _, _, rho_e, P_e = electron._get_equi_moments(
        temperature=Tt, chemical_potential=torch.zeros_like(Tt), mass=mt
    )
    return float(rho_e), float(P_e)


def em_entropy(electron, T, m, *, dofs_g, qed=None, bsm=None):
    # comoving EM entropy density s = (rho + P)/T for photon (massless, closed form) + electron, plus
    # any equilibrium species sharing T_EM: the O(e^2/e^3) QED EoS correction and the BSM bosons
    rho_e, P_e = _rho_P_e(electron, T, m)
    rho_g = dofs_g * math.pi**2 / 30.0 * T**4
    s = (rho_e + P_e + rho_g + rho_g / 3.0) / T
    for extra in (qed, bsm):
        if extra is not None:
            rho_x, P_x = extra(*_scalars(T, m))
            s = s + (float(rho_x) + float(P_x)) / T
    return s


def em_asymptote(electron, *, logx0, me, mass0, dofs_g, T0=1.0, qed=None, bsm=None):
    """T_EM/T0 (a RATIO, unlike `em_temperature_entropy`) as x -> infinity, from comoving EM entropy
    conservation: once every massive species has annihilated only the photon carries the entropy,
    s = (2 dofs_g pi^2/45) T^3, so T_inf = (45 s(x0) / (2 dofs_g pi^2))^(1/3).

    For the SM this is the ideal (11/4)^(1/3) up to the finite-x0 correction from the electron's mass
    at x0 -- so it also MEASURES that correction. With extra BSM dofs it is mass-dependent and has no
    closed form (the (21/4)^(1/3) limit only holds while phi and A' are still relativistic at x0)."""
    m0 = math.exp(logx0) * me / mass0
    S0 = em_entropy(electron, T0, m0, dofs_g=dofs_g, qed=qed, bsm=bsm)
    return (45.0 * S0 / (2.0 * dofs_g * math.pi**2)) ** (1.0 / 3.0) / T0


def em_temperature_entropy(
    logx,
    *,
    logx0,
    me,
    mass0,
    dofs_e,
    dofs_g,
    T0=1.0,
    num_quad=32,
    quadrature="hermgauss",
    electron=None,
    tol=1e-14,
    qed=None,
    bsm=None,
):
    """Exact T_EM(logx) from entropy conservation s(T, m_e(x)) = s(T0, m_e(x0)), as an ABSOLUTE
    temperature (unlike `em_asymptote`'s ratio). Monotone in T, so a log-T bisection, starting from
    [T0, 1.5 T0] and widening until the root is bracketed (the SM root is 1.401 T0, but extra BSM dofs
    push it to ~1.74 T0). `electron` can be reused across calls; the root-find is scalar, so each of
    the ~46 halvings runs the fermion moments on a (1, 1) tensor.

    `qed` is EMParticle.qed_eos_reference() and `bsm` is BSMEMParticle.bsm_reference() (or None):
    pass the march's own EoS so the reference tracks it, else a qed_order > 0 march departs from this
    curve by the whole QED signal. The asymptote meter is unaffected -- it compares against the ideal
    (11/4)^(1/3), so it is what measures the QED shift."""
    if electron is None:
        electron = make_electron(me, mass0, dofs_e, num_quad=num_quad, quadrature=quadrature)
    m0 = math.exp(logx0) * me / mass0
    S0 = em_entropy(electron, T0, m0, dofs_g=dofs_g, qed=qed, bsm=bsm)
    m = math.exp(logx) * me / mass0

    def f(T):
        return em_entropy(electron, T, m, dofs_g=dofs_g, qed=qed, bsm=bsm) - S0

    lo, hi = T0, 1.5 * T0
    if f(lo) >= 0.0:  # x == x0 (or numerically no rise): T == T0 exactly
        return lo
    for _ in range(20):  # widen; the SM root is below 1.5 T0, so it never does
        f_hi = f(hi)
        if f_hi > 0.0:
            break
        lo, hi = hi, 2.0 * hi
    assert f_hi > 0.0, "entropy reference: T_EM root not bracketed"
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


def neff_from_densities(rho_nu_total, rho_gamma):
    # PDF eq. 245/247: N_eff = (8/7)(11/4)^(4/3) rho_nu / rho_gamma. `rho_gamma` is the photon's own
    # get_energy_density(), i.e. the k-truncated series, NOT the closed form this module's entropy
    # reference uses (see the module docstring). The step-2 (Run B/C) observable.
    # rho_gamma stays IDEAL under model.background.qed_order > 0: by the standard convention the QED
    # EoS correction belongs to the plasma and enters N_eff only through T_EM (Bennett 1911.04504).
    return 8.0 / 7.0 * (11.0 / 4.0) ** (4.0 / 3.0) * rho_nu_total / rho_gamma


def neff_from_heating(ratio):
    # N_eff from an em_only heating ratio T_EM(x->inf)/T_EM(x0), the only N_eff Run A can form: it
    # carries no neutrino. The SM ratio (11/4)^(1/3) gives 3 by construction; a BSM EM sector heats
    # further and lands below. Step-1 (Run A) only -- Run B/C use neff_from_densities.
    return 3.0 * (11.0 / 4.0) ** (4.0 / 3.0) / ratio**4
