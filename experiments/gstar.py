"""Tabulated SM degrees of freedom g_eff(T), h_eff(T), the photon temperature T(a) of an expanding
SM bath, and a march clock on it. Log-log cubic splines in T [GeV]. Tables: "drees" (Drees et al.
1503.03513, as shipped with DRAKE v1.0; the default: a free gas above a few GeV) and "ss2018"
(Saikawa-Shirai 1803.01038 anc/standardmodel2018.dat: g_rho and g_s with interacting QCD and EW,
quoted uncertainty 6-9 % at T 1-10 GeV)."""

import functools
import math
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import CubicSpline

# not in a data/ dir: the cluster sync skips those
TABLES = {
    "drees": Path(__file__).with_name("dof_Drees_etal.dat"),
    "ss2018": Path(__file__).with_name("dof_Saikawa_Shirai_2018.dat"),
}
M_PL = 1.2209e19  # full Planck mass [GeV]


class DegreesOfFreedom:
    def __init__(self, table="drees"):
        if table == "drees":
            T, heff, sqrt_geff, sqrt_gstar = np.loadtxt(TABLES[table], skiprows=1, unpack=True)
            geff = sqrt_geff**2
        else:  # T, g_rho, its error, g_s, its error
            T, geff, _, heff, _ = np.loadtxt(TABLES[table], comments="#", unpack=True)
            sqrt_gstar = None
        order = np.argsort(T)
        lnT = np.log(T[order])
        self.T_min, self.T_max = T.min(), T.max()
        self._lnh = CubicSpline(lnT, np.log(heff[order]))
        self._lng = CubicSpline(lnT, np.log(geff[order]))
        if sqrt_gstar is None:  # g*^(1/2) = h/sqrt(g) (1 + d ln h/d ln T / 3)
            sqrt_gstar = heff[order] / np.sqrt(geff[order]) * (1 + self._lnh(lnT, 1) / 3)
        else:
            sqrt_gstar = sqrt_gstar[order]
        self._lnsqrt_gstar = CubicSpline(lnT, np.log(sqrt_gstar))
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

    def hubble(self, T):
        """H = sqrt(4 pi^3 g_eff / 45) T^2 / M_Pl, with the full Planck mass."""
        return np.sqrt(4 * math.pi**3 * self.g_eff(T) / 45) * T**2 / M_PL

    def temperature(self, a, T_ref):
        """T at scale factor a (a = 1 at T_ref) from h_eff a^3 T^3 = const; T_ref a float or an
        array."""
        lnS = np.log(self.h_eff(T_ref)) + 3 * np.log(T_ref) - 3 * np.log(a)
        lnT = self._lnT_of_lnS(lnS)
        for _ in range(2):  # Newton polish against the forward spline
            lnT = lnT - (self._lnh(lnT) + 3 * lnT - lnS) / (self._lnh(lnT, 1) + 3)
        return np.exp(lnT)


@functools.cache
def degrees_of_freedom(table="drees"):
    return DegreesOfFreedom(table)


DOF = degrees_of_freedom()


class SMClock:
    """Comoving march clock logx = ln x_clock, x_clock = x0 a with a = 1 at T_ref = m/x0, on an SM
    bath with running h_eff: the physical T(a), the comoving bath temperature tau = T a / T_ref
    (momenta in units T_ref/a), and H from g_eff(T); m [GeV] is the clock mass, 1 in march units;
    dof the table (degrees_of_freedom)."""

    def __init__(self, x0, m, dof=DOF):
        self.x0, self.m, self.dof = float(x0), float(m), dof
        self.T_ref = self.m / self.x0

    def temperature(self, logx):
        return float(self.dof.temperature(math.exp(logx) / self.x0, self.T_ref))

    def tau(self, logx, condition=None):
        """The comoving bath T; condition: the rows a per-row clock (RowSMClock) reads, unused
        here."""
        return self.temperature(logx) * math.exp(logx) / self.x0 / self.T_ref

    def x_phys(self, logx):
        return self.m / self.temperature(logx)

    def logx_at(self, T):
        """The logx where temperature(logx) = T: h_eff a^3 T^3 = h_eff(T_ref) T_ref^3."""
        h = self.dof.h_eff
        return math.log(self.x0) + (math.log(h(self.T_ref) / h(T)) / 3 + math.log(self.T_ref / T))

    def logx_of(self, x_phys):
        return self.logx_at(self.m / x_phys)

    def hubble(self, logx, condition=None):
        """H a / T_ref, the rate the comoving collision term is divided by."""
        return float(self.dof.hubble(self.temperature(logx))) * math.exp(logx) / self.m


class RowSMClock:
    """An SMClock per condition row: row c has the clock mass m(c) = 10^lm(c) GeV and marches in
    its own units T_ref(c)/a, T_ref(c) = m(c)/x0 (per-row energy units: every mass in units of
    m(c), H from g_eff(T(c))); x0 is shared. tau and hubble per row as (B,) tensors, ln-linear in
    lm between `nodes` masses on lm_bounds, evaluated once per logx; lm_of maps the (B, dim)
    condition to lm (B,). at(lm) is one row's SMClock (readouts, seeds)."""

    def __init__(self, x0, lm_of, lm_bounds, dof=DOF, nodes=1025, cache=64):
        self.x0, self.lm_of, self.dof = float(x0), lm_of, dof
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
