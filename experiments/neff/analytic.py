"""Exact decoupled-EM-sector reference for the neff runs (validation only, not the production path).

With nu-coupling off the comoving EM entropy (rho_EM + P_EM)/T is conserved, so T_EM(x) solves
s(T, m_e(x)) = s(T0, m_e(x0)) by root-find.

The reference photon is the closed-form massless boson dofs_g pi^2/30 T^4, where the marched photon
carries the n_dist-truncated Bose k-series, so the two rho_gamma agree only to that truncation.
"""

import math

import torch
from scipy.optimize import brentq

from beans.particle import EquilibriumParticle

# electron -> photon entropy transfer asymptote: T_EM/T_EM,0 -> (11/4)^(1/3) as x -> infinity
T_EM_ASYMPTOTE = (11.0 / 4.0) ** (1.0 / 3.0)


def make_electron(me, mass0, dofs_e, *, num_quad, quadrature):
    """A fixed-T fermion whose _get_equi_moments gives rho_e/P_e at arbitrary (T, m). Both
    quadrature arguments are required: sharing the marched electron's rule is what cancels the
    systematic error, leaving max|T_EM-T_ref| as the integrator's discretization error."""
    return EquilibriumParticle(
        mass=me,
        is_boson=False,
        temperature=1.0,
        dofs=dofs_e,
        mass0=mass0,
        num_quad=num_quad,
        quadrature=quadrature,
    )


def em_entropy(electron, T, m, *, dofs_g, qed=None, bsm=None):
    # (rho + P)/T for photon and electron, plus any equilibrium species sharing T_EM
    Tt = torch.tensor([[T]], dtype=torch.float64)
    mt = torch.tensor([[m]], dtype=torch.float64)
    _, _, rho_e, P_e = electron._get_equi_moments(
        temperature=Tt, chemical_potential=torch.zeros_like(Tt), mass=mt
    )
    rho_g = dofs_g * math.pi**2 / 30.0 * T**4
    s = (float(rho_e) + float(P_e) + rho_g + rho_g / 3.0) / T
    for extra in (qed, bsm):
        if extra is not None:
            rho_x, P_x = extra(Tt, mt)
            s = s + (float(rho_x) + float(P_x)) / T
    return s


def em_asymptote(electron, *, logx0, me, mass0, dofs_g, T0, qed=None, bsm=None):
    """T_EM/T0 as a ratio (unlike em_temperature_entropy) at x -> infinity, where only the photon
    carries the entropy: s = (2 dofs_g pi^2/45) T^3. For the SM this is (11/4)^(1/3) up to the
    finite-x0 correction from the electron's mass at x0, so it also measures that correction."""
    m0 = math.exp(logx0) * me / mass0
    S0 = em_entropy(electron, T0, m0, dofs_g=dofs_g, qed=qed, bsm=bsm)
    return (45.0 * S0 / (2.0 * dofs_g * math.pi**2)) ** (1.0 / 3.0) / T0


def em_temperature_entropy(logx, electron, *, logx0, me, mass0, dofs_g, T0, qed=None, bsm=None):
    """Exact T_EM(logx) from entropy conservation s(T, m_e(x)) = s(T0, m_e(x0)), as an absolute
    temperature (unlike em_asymptote's ratio). qed is EMParticle.qed_eos_reference() and bsm is
    BSMEMParticle.bsm_reference(): pass the march's own EoS so the reference tracks it."""
    m0 = math.exp(logx0) * me / mass0
    S0 = em_entropy(electron, T0, m0, dofs_g=dofs_g, qed=qed, bsm=bsm)
    m = math.exp(logx) * me / mass0

    def f(T):
        return em_entropy(electron, T, m, dofs_g=dofs_g, qed=qed, bsm=bsm) - S0

    lo, hi = T0, 1.5 * T0
    if f(lo) >= 0.0:  # x == x0 (or numerically no rise): T == T0 exactly
        return lo
    for _ in range(20):  # the SM root sits inside [T0, 1.5 T0]; extra BSM dofs push it out
        if f(hi) > 0.0:
            break
        lo, hi = hi, 2.0 * hi
    else:
        raise AssertionError("entropy reference: T_EM root not bracketed")
    return brentq(f, lo, hi, xtol=1e-16, rtol=1e-15)


def neff_from_densities(rho_nu_total, rho_gamma):
    # PDG eq. 245/247
    return 8.0 / 7.0 * (11.0 / 4.0) ** (4.0 / 3.0) * rho_nu_total / rho_gamma


def neff_from_heating(ratio):
    # N_eff from an em_only heating ratio T_EM(x->inf)/T_EM(x0); the SM (11/4)^(1/3) gives 3
    return 3.0 * (11.0 / 4.0) ** (4.0 / 3.0) / ratio**4
