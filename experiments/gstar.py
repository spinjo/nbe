"""Tabulated SM g_eff(T) and h_eff(T), log-log cubic splines in T [GeV], and the march clocks."""

import functools
import math
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import CubicSpline

TABLES = {
    # Drees et al. 1503.03513, as shipped with DRAKE v1.0: a free gas above a few GeV
    "drees": Path(__file__).with_name("dof_Drees_etal.dat"),
    # Saikawa-Shirai 1803.01038: interacting QCD and EW
    "ss2018": Path(__file__).with_name("dof_Saikawa_Shirai_2018.dat"),
}
M_PL = 1.2209e19  # full Planck mass [GeV]
# Omega h^2 = OMEGA_PER_Y (m / GeV) Y with DRAKE's constants (T0 2.725 K, h_eff(T0) 3.9387,
# rho_c/h^2 1.05368e-5 GeV/cm^3)
OMEGA_PER_Y = 2.7633e8


class DegreesOfFreedom:
    def __init__(self, table="drees"):
        if table == "drees":
            T, heff, sqrt_geff, _ = np.loadtxt(TABLES[table], skiprows=1, unpack=True)
            geff = sqrt_geff**2
        else:  # T, g_rho, its error, g_s, its error
            T, geff, _, heff, _ = np.loadtxt(TABLES[table], comments="#", unpack=True)
        order = np.argsort(T)
        lnT = np.log(T[order])
        self.T_min, self.T_max = T.min(), T.max()
        self._lnh = CubicSpline(lnT, np.log(heff[order]))
        self._lng = CubicSpline(lnT, np.log(geff[order]))
        # ln(h T^3) is monotone in ln T: its inverse gives T at a given entropy per comoving volume
        lnS = self._lnh(lnT) + 3 * lnT
        self._lnT_of_lnS = CubicSpline(lnS, lnT)

    def _lnT(self, T):
        return np.log(np.clip(T, self.T_min, self.T_max))

    def g_eff(self, T):
        return np.exp(self._lng(self._lnT(T)))

    def h_eff(self, T):
        return np.exp(self._lnh(self._lnT(T)))

    def dlnh_dlnT(self, T):
        return self._lnh(self._lnT(T), 1)

    def entropy(self, T):
        return 2 * math.pi**2 / 45 * self.h_eff(T) * T**3

    def hubble(self, T):
        """H = sqrt(4 pi^3 g_eff / 45) T^2 / M_Pl, with the full Planck mass."""
        return np.sqrt(4 * math.pi**3 * self.g_eff(T) / 45) * T**2 / M_PL

    def temperature(self, a, T_ref):
        """T at scale factor a (a = 1 at T_ref, a float or an array) from h_eff a^3 T^3 = const."""
        lnS = np.log(self.h_eff(T_ref)) + 3 * np.log(T_ref) - 3 * np.log(a)
        lnT = self._lnT_of_lnS(lnS)
        for _ in range(2):  # Newton polish against the forward spline
            lnT = lnT - (self._lnh(lnT) + 3 * lnT - lnS) / (self._lnh(lnT, 1) + 3)
        return np.exp(lnT)


@functools.cache
def degrees_of_freedom(table="drees"):
    return DegreesOfFreedom(table)


class SMClock:
    """March clock logx = ln(x0 a), a = 1 at T_ref = m/x0, on an SM bath with running h_eff; momenta
    in units T_ref/a, the clock mass m [GeV] is 1 in march units."""

    def __init__(self, x0, m, dof=None):
        self.x0, self.m, self.dof = float(x0), float(m), dof or degrees_of_freedom()
        self.T_ref = self.m / self.x0

    def temperature(self, logx):
        return float(self.dof.temperature(math.exp(logx) / self.x0, self.T_ref))

    def tau(self, logx, condition=None):
        """The comoving bath temperature T a / T_ref; only a RowSMClock reads the condition."""
        return self.temperature(logx) * math.exp(logx) / self.x0 / self.T_ref

    def x_phys(self, logx):
        return self.m / self.temperature(logx)

    def logx_of(self, x_phys):
        """The logx at physical x = m/T: h_eff a^3 T^3 = h_eff(T_ref) T_ref^3."""
        T, h = self.m / x_phys, self.dof.h_eff
        return math.log(self.x0) + (math.log(h(self.T_ref) / h(T)) / 3 + math.log(self.T_ref / T))

    def hubble(self, logx, condition=None):
        """H a / T_ref, the rate the comoving collision term is divided by."""
        return float(self.dof.hubble(self.temperature(logx))) * math.exp(logx) / self.m


class RowSMClock:
    """An SMClock per condition row at the clock mass 10^lm_of(condition) GeV, x0 shared: every row
    marches in its own units T_ref(c)/a. tau and hubble are (B,), ln-linear in lm between nodes."""

    def __init__(self, x0, lm_of, lm_bounds, dof=None, nodes=1025, cache=64):
        self.x0, self.lm_of, self.dof = float(x0), lm_of, dof or degrees_of_freedom()
        self.lo, self.hi = (float(v) for v in lm_bounds)
        self.lm_nodes = np.linspace(self.lo, self.hi, int(nodes))
        self._grids, self._cache = {}, int(cache)

    def at(self, lm):
        return SMClock(self.x0, 10.0 ** float(lm), self.dof)

    def _grid(self, logx, like):
        key = (float(logx), like.device, like.dtype)
        if key not in self._grids:
            if len(self._grids) >= self._cache:
                self._grids.clear()
            m = 10.0**self.lm_nodes
            a, T_ref = math.exp(logx) / self.x0, m / self.x0
            T = self.dof.temperature(a, T_ref)
            ln_tau, ln_h = np.log(T * a / T_ref), np.log(self.dof.hubble(T) * math.exp(logx) / m)
            self._grids[key] = tuple(
                torch.as_tensor(v, device=like.device, dtype=like.dtype) for v in (ln_tau, ln_h)
            )
        return self._grids[key]

    def _rows(self, values, condition):
        lm = self.lm_of(condition).reshape(-1)
        t = (lm - self.lo) / (self.hi - self.lo) * (self.lm_nodes.size - 1)
        i = t.floor().clamp(0, self.lm_nodes.size - 2)
        w = t - i
        i = i.long()
        return (values[i] * (1 - w) + values[i + 1] * w).exp()

    def tau(self, logx, condition):
        return self._rows(self._grid(logx, condition)[0], condition)

    def hubble(self, logx, condition):
        return self._rows(self._grid(logx, condition)[1], condition)
