"""Exact decoupled-EM-sector reference for the neff runs: validation, not the production path."""

import math

import torch
from scipy.optimize import brentq

from beans.particle import EquilibriumParticle
from experiments.neff.qed import ELECTRON_DOFS

# electron -> photon entropy transfer asymptote: T_EM/T_EM,0 -> (11/4)^(1/3) as x -> infinity
T_EM_ASYMPTOTE = (11.0 / 4.0) ** (1.0 / 3.0)


def make_electron(me, mass0, *, num_quad, quadrature):
    """Share the marched electron's quadrature so max|T_EM-T_ref| is pure discretization error."""
    return EquilibriumParticle(
        mass=me,
        statistics="fermi",
        temperature=1.0,
        dofs=ELECTRON_DOFS,
        mass0=mass0,
        num_quad=num_quad,
        quadrature=quadrature,
    )


def em_entropy(electron, T, m, *, dofs_g, qed=None, extra=None):
    # (rho + P)/T for photon and electron, plus any equilibrium species sharing T_EM
    Tt = torch.tensor([[T]], dtype=torch.float64)
    mt = torch.tensor([[m]], dtype=torch.float64)
    _, _, rho_e, P_e = electron._get_equi_moments(
        temperature=Tt, chemical_potential=torch.zeros_like(Tt), mass=mt
    )
    rho_g = dofs_g * math.pi**2 / 30.0 * T**4
    s = (float(rho_e) + float(P_e) + 4.0 / 3.0 * rho_g) / T
    for eos in (qed, extra):
        if eos is not None:
            rho_x, P_x = eos(Tt, mt)
            s = s + (float(rho_x) + float(P_x)) / T
    return s


def em_asymptote(electron, *, logx0, dofs_g, T0, qed=None, extra=None):
    """T_EM/T0 at x -> infinity, finite-x0 electron mass and any kept QED constant included."""
    kw = dict(logx0=logx0, dofs_g=dofs_g, T0=T0, qed=qed, extra=extra)
    return em_temperature_entropy(electron, logx0 + 20.0, **kw) / T0


def em_temperature_entropy(electron, logx, *, logx0, dofs_g, T0, qed=None, extra=None):
    """Exact T_EM(logx) from s(T, m_e(x)) = s(T0, m_e(x0)); pass the march's own qed/extra EoS."""
    me_over_mass0 = electron._mass / electron.mass0
    kw = dict(dofs_g=dofs_g, qed=qed, extra=extra)
    S0 = em_entropy(electron, T0, math.exp(logx0) * me_over_mass0, **kw)
    m = math.exp(logx) * me_over_mass0

    def f(T):
        return em_entropy(electron, T, m, **kw) - S0

    # photon-only temperature bounds the root, padded since a kept QED constant sits just above it
    T_photon = (45.0 * S0 / (2.0 * dofs_g * math.pi**2)) ** (1.0 / 3.0)
    return brentq(f, T0, 1.001 * T_photon, xtol=1e-16, rtol=1e-15)


def neff_from_densities(rho_nu_total, rho_em):
    # EJLS 2511.04747 eq. 5.2, rho_em = rho_gamma + rho_QED; the textbook form once rho_QED -> 0
    return 8.0 / 7.0 * (11.0 / 4.0) ** (4.0 / 3.0) * rho_nu_total / rho_em


def neff_from_heating(ratio):
    return 3.0 * (T_EM_ASYMPTOTE / ratio) ** 4
