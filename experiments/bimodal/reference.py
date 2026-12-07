"""Closed forms of Kahlhoefer & Wesener 2611.25812 (DSMC of a bimodal freeze-in spectrum): constants
(Sec. 3.3: constant g* = 3.36, g*S = 3.91, reduced M_pl = 2.4e18 GeV), the in-equilibrium decay
yield Eq. (3.30) and spectrum Eq. (3.31), and the Maxwell-Boltzmann rate formulas the tests check
the bath against. Energies in GeV unless a name says T units."""

import math

from scipy.integrate import quad
from scipy.special import k1, kn

M_PL = 2.4e18  # reduced Planck mass [GeV]
MP_BEANS = math.sqrt(8 * math.pi) * M_PL  # RadiationBath's mP: H = sqrt(8 pi^3 g*/90) T^2 / mP
GSTAR, GSTAR_S = 3.36, 3.91
OMEGA_H2_PER_Y_GEV = 2.744e8  # Omega h^2 = 2.744e8 (m / GeV) Y (s0 / rho_c h^-2)


def hubble(T):
    """H [GeV] at the bath T [GeV]: radiation at the constant g*."""
    return math.sqrt(math.pi**2 * GSTAR / 90) * T * T / M_PL


def entropy(T):
    return 2 * math.pi**2 / 45 * GSTAR_S * T**3


def decay_amplitude(m, gamma):
    """|M|^2 [GeV^2] of phi -> rho rho at width gamma, massless daughters: gamma = |M|^2/(32 pi m),
    the 1/2 of the identical pair included."""
    return 32 * math.pi * m * gamma


def x_decay(m, gamma):
    """m/T_dec with H(T_dec) = gamma."""
    return m / math.sqrt(gamma * M_PL / math.sqrt(math.pi**2 * GSTAR / 90))


def yield_decay_eq(m, gamma, x_max=math.inf):
    """Eq. (3.30): Y_rho (two per decay) from in-equilibrium decays of a Maxwell-Boltzmann phi at
    the bath T, integrated to x_max = m/T."""
    pref = 135 / math.pi**5 * math.sqrt(2.5) * M_PL * gamma / (m * m * GSTAR_S * math.sqrt(GSTAR))
    if math.isinf(x_max):
        return pref * 1.5 * math.pi  # int_0^inf x^3 K1 = 3 pi / 2
    return pref * quad(lambda x: x**3 * k1(x), 0, x_max, limit=200)[0]


def f_decay_eq(y, m, gamma):
    """Eq. (3.31): the late-time rho spectrum f(y = p/T) of in-equilibrium decays, m_rho << m."""
    return 12 * math.sqrt(10 / (GSTAR * math.pi * y)) * M_PL * gamma / (m * m) * math.exp(-y)


def n_mb(x, dofs=1):
    """Maxwell-Boltzmann n/T^3 at mu = 0, m/T = x (massless: dofs/pi^2)."""
    if x == 0:
        return dofs / math.pi**2
    return dofs * x * x * kn(2, x) / (2 * math.pi**2)


def n_inverse_energy_mb(x, dofs=1):
    """Maxwell-Boltzmann n <1/E> T^-2 at mu = 0: dofs x K1(x) / (2 pi^2)."""
    return dofs * x * k1(x) / (2 * math.pi**2)


def sigma_v_23_massless(amp):
    """<sigma v> of rho rho -> rho rho rho (1/3! inside), massless MB: |M|^2/(3072 pi^3); amp and the
    result in the same units (T units: |M|^2 T^2)."""
    return amp / (3072 * math.pi**3)
