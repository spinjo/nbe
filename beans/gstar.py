"""Tabulated SM degrees of freedom g_eff(T), h_eff(T) (Drees et al. 1503.03513, as shipped with
DRAKE v1.0), the photon temperature T(a) of an expanding SM bath, and a march clock on it. Log-log
cubic splines in T [GeV]."""

import math
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

# not in a data/ dir: the cluster sync skips those
DREES = Path(__file__).with_name("dof_Drees_etal.dat")
M_PL = 1.2209e19  # full Planck mass [GeV]


class DegreesOfFreedom:
    def __init__(self, path=DREES):
        T, heff, sqrt_geff, sqrt_gstar = np.loadtxt(path, skiprows=1, unpack=True)
        order = np.argsort(T)
        lnT = np.log(T[order])
        self.T_min, self.T_max = T.min(), T.max()
        self._lnh = CubicSpline(lnT, np.log(heff[order]))
        self._lng = CubicSpline(lnT, 2 * np.log(sqrt_geff[order]))
        self._lnsqrt_gstar = CubicSpline(lnT, np.log(sqrt_gstar[order]))
        # ln(h T^3) is monotone in ln T: its inverse gives T at a given entropy per comoving volume
        lnS = self._lnh(lnT) + 3 * lnT
        self._lnT_of_lnS = CubicSpline(lnS, lnT)

    def _lnT(self, T):
        return np.log(np.clip(T, self.T_min, self.T_max))

    def g_eff(self, T):
        return np.exp(self._lng(self._lnT(T)))

    def h_eff(self, T):
        return np.exp(self._lnh(self._lnT(T)))

    def sqrt_gstar(self, T):
        """The table's g_*^(1/2) = h_eff/sqrt(g_eff) (1 + dln h_eff/dln T / 3)."""
        return np.exp(self._lnsqrt_gstar(self._lnT(T)))

    def dlnh_dlnT(self, T):
        return self._lnh(self._lnT(T), 1)

    def entropy(self, T):
        return 2 * math.pi**2 / 45 * self.h_eff(T) * T**3

    def hubble(self, T, planck_mass=M_PL):
        """H = sqrt(4 pi^3 g_eff / 45) T^2 / M_Pl, with the full Planck mass."""
        return np.sqrt(4 * math.pi**3 * self.g_eff(T) / 45) * T**2 / planck_mass

    def temperature(self, a, T_ref):
        """T at scale factor a (a = 1 at T_ref) from h_eff a^3 T^3 = const."""
        lnS = math.log(self.h_eff(T_ref)) + 3 * math.log(T_ref) - 3 * np.log(a)
        lnT = self._lnT_of_lnS(lnS)
        for _ in range(2):  # Newton polish against the forward spline
            lnT = lnT - (self._lnh(lnT) + 3 * lnT - lnS) / (self._lnh(lnT, 1) + 3)
        return np.exp(lnT)


DOF = DegreesOfFreedom()


class SMClock:
    """Comoving march clock logx = ln x_clock, x_clock = x0 a with a = 1 at T_ref = m/x0, on an SM
    bath with running h_eff: the physical T(a), the comoving bath temperature tau = T a / T_ref
    (momenta in units T_ref/a), and H from g_eff(T); m [GeV] is the clock mass, 1 in march units."""

    def __init__(self, x0, m):
        self.x0, self.m = float(x0), float(m)
        self.T_ref = self.m / self.x0

    def temperature(self, logx):
        return float(DOF.temperature(math.exp(logx) / self.x0, self.T_ref))

    def tau(self, logx):
        return self.temperature(logx) * math.exp(logx) / self.x0 / self.T_ref

    def x_phys(self, logx):
        return self.m / self.temperature(logx)

    def logx_at(self, T):
        """The logx where temperature(logx) = T: h_eff a^3 T^3 = h_eff(T_ref) T_ref^3."""
        h = DOF.h_eff
        return math.log(self.x0) + (math.log(h(self.T_ref) / h(T)) / 3 + math.log(self.T_ref / T))

    def logx_of(self, x_phys):
        return self.logx_at(self.m / x_phys)

    def hubble(self, logx):
        """H a / T_ref, the rate the comoving collision term is divided by."""
        return float(DOF.hubble(self.temperature(logx))) * math.exp(logx) / self.m
