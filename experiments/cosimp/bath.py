"""Electrophilic Co-SIMP bath (2002.04038): chi (index 0; chi and chibar merged, g = 2) against
one electron species (index 1; e-+e+, 4 dofs, Fermi-Dirac at the photon T, not marched).
Units T = 1, chi mass z = M/T, mP = M_Pl/M; the module functions take GeV."""

import math

import numpy as np
from scipy.special import kve

from nbe.bath import ConstantAmplitude, RadiationBath, Reaction
from nbe.particle import EquilibriumParticle

MP = 1.22089e19  # GeV, full Planck mass
ME = 0.51099895e-3  # GeV
ETA = 6.1e-10  # baryon-to-photon ratio, used as n_e/n_gamma as in 2002.04038 Eq. (1)
ZETA3 = 1.2020569031595942
GSTAR = 3.36  # gamma + three decoupled nu, in H
GSTAR_S = 3.91  # in s
OMEGA_H2 = 0.12
RHO_C_H2 = 1.05368e-5  # GeV cm^-3
S0 = 2891.2  # cm^-3
M_Y_RELIC = OMEGA_H2 * RHO_C_H2 / S0  # GeV, M Y_inf at Omega h^2 = 0.12
GEV2_CM2 = 0.389379e-27  # 1 GeV^-2 in cm^2
DOFS = 2  # chi, chibar
DOFS_E = 4  # e-, e+ x two spins


def per_state_density_scaled(m, T):
    """n_1 e^(m/T): the MB mu = 0 density of one internal state."""
    return m * m * T * kve(2, m / T) / (2 * math.pi**2)


def entropy(T):
    return 2 * math.pi**2 / 45 * GSTAR_S * T**3


def photon_density(T):
    return 2 * ZETA3 / math.pi**2 * T**3


def log_electron_fugacity(T):
    """ln xi with f_e = xi exp(-E/T) on the DOFS_E states giving
    n_e = sqrt((eta n_gamma)^2 + 4 n_0^2), n_0 the mu = 0 density of one charge state:
    xi = sqrt(1 + R^2), R = eta n_gamma / (DOFS_E n_1(m_e)), in logs (n_1 underflows)."""
    log_ratio = math.log(ETA * photon_density(T) / (DOFS_E * per_state_density_scaled(ME, T)))
    return 0.5 * float(np.logaddexp(0.0, 2 * (log_ratio + ME / T)))


def _lam(a, b, c):
    return a * a + b * b + c * c - 2 * a * b - 2 * a * c - 2 * b * c


def phase_space_2(s, m1, m2):
    """int dPhi_2 = p* / (4 pi sqrt(s))."""
    return math.sqrt(max(_lam(s, m1 * m1, m2 * m2), 0.0)) / (8 * math.pi * s)


def threshold_t(M):
    """t = (k - k')^2 of the electron legs for chi chi e at rest."""
    rs = 2 * M + ME
    e_out = (rs * rs + ME * ME - M * M) / (2 * rs)
    return 2 * ME * ME - 2 * ME * e_out


def threshold_rate(M):
    """K0: the 3 -> 2 event rate of unit-fugacity single states at rest per n_1^3, for
    Sum|M|^2 = 4 m_e^2 - t."""
    s = (2 * M + ME) ** 2
    return (4 * ME * ME - threshold_t(M)) * phase_space_2(s, M, ME) / (8 * M * M * ME)


def amplitude_coefficient(M, sigma_v2):
    """c in Sum|M|^2 = c (4 m_e^2 - t) [GeV^-4], summed over every leg's internal states, such
    that the bath terms give dn/dt = -c K0 n^2 n_e / 32 = -<sigma v^2>_0 n^2 n_e at threshold."""
    return 32.0 * sigma_v2 / threshold_rate(M)


def sigma_self_paper(M, sigma_v2):
    """2002.04038 Suppl.: sigma_self ~ 1e-37 cm^2 (MeV/M)^2 (<sigma v^2>/1e14 GeV^-5), in GeV^-2."""
    return 1e-37 * (1e-3 / M) ** 2 * (sigma_v2 / 1e14) / GEV2_CM2


def self_amplitude(M, sigma_self):
    """The constant |M|^2 of chi chi -> chi chi (summed over internal states, 1/2 for the
    identical finals) whose non-relativistic loss rate is n sigma_self v_rel."""
    return 64 * math.pi * DOFS**2 * M * M * sigma_self


class Electron(EquilibriumParticle):
    """e-+e+ at the photon T with mu = T ln xi(T) (log_electron_fugacity): the pairs plus the
    eta asymmetry."""

    def __init__(self, m_gev, **kwargs):
        super().__init__(
            mass=ME / m_gev,
            temperature=1.0,
            dofs=DOFS_E,
            statistics="fermi",
            **kwargs,
        )
        self.m_gev = m_gev

    def set_logx(self, logx):
        super().set_logx(logx)
        self.log_xi = log_electron_fugacity(self.m_gev / math.exp(self.logx))

    def get_chemical_potential(self):
        return self.condition.new_full((self.condition.shape[0],), self.log_xi)


class ChiChiE(Reaction):
    """chi chi e -> chibar e from chi^3 ebar e / Lambda^2: Sum|M|^2 = c (4 m_e^2 - t) / 2, t of the
    electron legs, c = amplitude_coefficient, 1/2 for the identical chi pair."""

    def __init__(self, particles, coefficient, m_gev):
        super().__init__((0, 0, 1), (0, 1), particles)
        self.coefficient, self.m_gev = coefficient, m_gev

    def get_amplitude(self, p):
        z = math.exp(self.particles[0].logx)
        me = ME / self.m_gev * z
        q = p[..., 2, :] - p[..., 4, :]  # e in, e out
        t = q[..., 0].square() - q[..., 1:].square().sum(-1)
        scale = self.coefficient * (self.m_gev / z) ** 4  # GeV^4 -> T units
        return scale * (4 * me * me - t) / 2


class CosimpBath(RadiationBath):
    """chi chi e <-> chibar e, plus chi chi <-> chi chi at the constant self_amplitude, halved for
    the identical in pair (no term at 0). Only chi is marched."""

    def __init__(self, particles, mP, gstar, coefficient, m_gev, self_amplitude, madnis):
        super().__init__(particles, mP=mP, gstar=gstar, madnis=madnis)
        assert len(self.particles) == 2
        reactions = [ChiChiE(self.particles, coefficient, m_gev)]
        if self_amplitude > 0:
            reactions.append(ConstantAmplitude((0, 0), (0, 0), self.particles, self_amplitude / 2))
        self.set_reactions(reactions, observed=(0,))
