"""Rate-only locator of the Omega h^2 = 0.12 surface from rates.Rates (no Boltzmann solve):
Omega_S = Omega_cosc + Omega_coan, the relics of psi1's linear conversion equation and of the
total yield's freeze-out added; it underestimates Omega, so the surface lies at
u_S = log10(theta / theta_S) >= 0. Box: the march's conditional box around it."""

import contextlib
import functools
import math

import numpy as np
import torch
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq

from experiments.gstar import OMEGA_PER_Y

from .rates import Rates

X_RATES = np.geomspace(1.0, 1000.0, 91)  # k_hat's nodes, ln k linear in ln x between
X_ANN = np.geomspace(1.0, 1000.0, 31)  # A's nodes, fewer: ln A is near-linear in ln x and costly
X = np.geomspace(1.0, 1000.0, 4001)  # quadrature grid
OMEGA_TARGET = 0.12
LM_NODES, V_NODES = 9, 17  # a box's nodes of ln theta_S on its lm and v axes


class Point:
    """The locator at one (m, M) [GeV] of the setup (rates.Rates keywords)."""

    def __init__(self, m, M, **setup):
        self.m, self.M = float(m), float(M)
        self.rates = Rates(m, M, **setup)
        lx = np.log(X)
        self.ly1 = np.array([self.rates.ln_y_eq(x, "psi1") for x in X])
        self.ly2 = np.array([self.rates.ln_y_eq(x, "psi2") for x in X])
        self.lA = np.interp(lx, np.log(X_ANN), np.log([self.rates.A(x) for x in X_ANN]))

    @functools.cached_property
    def k_hat(self):  # only theta_S needs it
        lk = np.log([self.rates.k_hat(x) for x in X_RATES])
        return np.exp(np.interp(np.log(X), np.log(X_RATES), lk))

    def omega_cosc(self, theta):
        """The exact relic of dY_psi1 / dx = -k (Y_psi1 - Y_psi1^eq), psi2 at equilibrium."""
        k = theta * theta * self.k_hat
        tau = cumulative_trapezoid(k[::-1], -X[::-1], initial=0.0)[::-1]  # int_x^X[-1] k dx'
        y = math.exp(self.ly1[0] - tau[0]) + np.trapezoid(k * np.exp(self.ly1 - tau), X)
        return OMEGA_PER_Y * self.m * y

    def omega_coan(self):
        """The freeze-out relic of the total yield, psi1 and psi2 in chemical equilibrium."""
        lyt = np.logaddexp(self.ly1, self.ly2)
        ytot, aeff = np.exp(lyt), np.exp(self.lA + 2 * (self.ly2 - lyt))
        frozen = 2 * aeff * ytot < -np.gradient(
            lyt, X
        )  # the annihilation rate below the expansion's
        if not frozen.any():
            raise ValueError(f"no freeze-out on the x grid at m {self.m:g}")
        i_f = int(np.argmax(frozen))
        p = -np.log(aeff[-1] / aeff[-2]) / np.log(X[-1] / X[-2])  # power-law tail past the grid
        tail = aeff[-1] * X[-1] / (p - 1.0)
        freeze_out = 1.0 / (2 * ytot[i_f]) + np.trapezoid(aeff[i_f:], X[i_f:]) + tail
        return OMEGA_PER_Y * self.m / freeze_out

    def theta_s(self):
        """theta with Omega_cosc + Omega_coan = OMEGA_TARGET; None past the coannihilation edge."""
        rest = OMEGA_TARGET - self.omega_coan()
        if rest <= 0.0:
            return None

        def f(lt):  # falls with theta
            return math.log(max(self.omega_cosc(math.exp(lt)), 1e-300) / rest)

        lo, hi = math.log(1e-9), math.log(1e-3)
        assert f(lo) > 0 > f(hi), (self.m, self.M, f(lo), f(hi))
        return math.exp(brentq(f, lo, hi, xtol=1e-10))


def dm_edge_s(m, **setup):
    """The mass splitting [GeV] at which Omega_coan = OMEGA_TARGET (Omega_coan rises with dm)."""
    f = lambda dm: math.log(Point(m, m + dm, **setup).omega_coan() / OMEGA_TARGET)  # noqa: E731
    lo, hi = 0.05, 0.3 * m
    assert f(lo) < 0 < f(hi), (m, f(lo), f(hi))
    return brentq(f, lo, hi, xtol=1e-3)


@contextlib.contextmanager
def one_thread():
    """The rate quadratures are small tensors: torch's threads only cost."""
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(n)


def cubic(values, t, per_row=False):
    """Catmull-Rom interpolation on a uniform grid at the fractional index t (B,): values
    (N, ...) shared by the rows, or with per_row (B, N). Past either end the ghost node continues
    the end parabola."""
    n = values.shape[1 if per_row else 0]
    i = t.detach().floor().clamp(0, n - 2).long()

    def node(k):
        j = (i + k).clamp(0, n - 1)
        return values.gather(1, j[:, None])[:, 0] if per_row else values[j]

    w, lo, hi = t - i, i > 0, i < n - 2
    if not per_row and values.dim() > 1:
        w, lo, hi = w[:, None], lo[:, None], hi[:, None]
    p1, p2 = node(0), node(1)
    p0, p3 = (
        torch.where(lo, node(-1), 3 * (p1 - p2) + node(2)),
        torch.where(hi, node(2), 3 * (p2 - p1) + node(-1)),
    )
    return p1 + 0.5 * w * (
        p2 - p0 + w * (2 * p0 - 5 * p1 + 4 * p2 - p3 + w * (3 * (p1 - p2) + p3 - p0))
    )


class Box:
    """The conditional box around the surface, c = (lm, v, u_S): lm = log10(m / GeV) over
    m_range, v in [0, 1] with dm = M - m = dm_min + v (dm_frac dm_edge_S(m) - dm_min),
    u_S = log10(theta / theta_S(m, dm)) over u_range."""

    def __init__(self, m_range, dm_min, dm_frac, u_range, **setup):
        assert 0.0 < dm_frac < 1.0, "dm_frac: a fraction of the coannihilation edge dm_edge_S"
        self.lm_range = tuple(math.log10(float(m)) for m in m_range)
        assert self.lm_range[1] > self.lm_range[0], "m_range: [lo, hi] GeV"
        self.dm_min, self.dm_frac, self.u_range = (
            float(dm_min),
            float(dm_frac),
            tuple(float(u) for u in u_range),
        )
        self.lm_nodes = np.linspace(*self.lm_range, LM_NODES)
        with one_thread():
            self.dm_edge_nodes = np.array([dm_edge_s(10.0**lm, **setup) for lm in self.lm_nodes])
            self.theta_s_nodes = np.array(
                [
                    [
                        Point(10.0**lm, 10.0**lm + dm, **setup).theta_s()
                        for dm in self._dm_nodes(edge)
                    ]
                    for lm, edge in zip(self.lm_nodes, self.dm_edge_nodes, strict=True)
                ]
            )

    def _dm_nodes(self, edge):
        return self.dm_min + np.linspace(0.0, 1.0, V_NODES) * (self.dm_frac * edge - self.dm_min)

    def _lm_index(self, lm):
        return (lm - self.lm_range[0]) / (self.lm_range[1] - self.lm_range[0]) * (LM_NODES - 1)

    def dm(self, lm, v):
        """dm [GeV] on tensors."""
        edge = cubic(
            torch.as_tensor(self.dm_edge_nodes, device=v.device, dtype=v.dtype), self._lm_index(lm)
        )
        return self.dm_min + v * (self.dm_frac * edge - self.dm_min)

    def theta(self, lm, v, u):
        """theta = theta_S 10^u on tensors, v in [0, 1]."""
        ln_theta = torch.as_tensor(np.log(self.theta_s_nodes), device=v.device, dtype=v.dtype)
        return (
            cubic(cubic(ln_theta, self._lm_index(lm)), v * (V_NODES - 1), per_row=True).exp()
            * 10.0**u
        )

    def centre(self):
        """(m, M, theta) at the middle of every axis."""
        lm, v, u = (
            torch.tensor([x], dtype=torch.float64)
            for x in (0.5 * sum(self.lm_range), 0.5, 0.5 * sum(self.u_range))
        )
        m = 10.0 ** float(lm)
        return m, m + float(self.dm(lm, v)), float(self.theta(lm, v, u))

    def meta(self):
        return dict(
            m_range=[10.0**lm for lm in self.lm_range],
            dm_min=self.dm_min,
            dm_frac=self.dm_frac,
            u_range=list(self.u_range),
            lm_nodes=self.lm_nodes.tolist(),
            dm_edge_S_nodes=self.dm_edge_nodes.tolist(),
            theta_S_nodes=self.theta_s_nodes.tolist(),
        )
