"""MB thermally averaged rates at one (m, M) for the surface locator: psi1's conversion rate per
unit x at theta = 1, k_hat(x) (k = theta^2 k_hat), and A(x) with
dY_psi2 / dx = -A (Y_psi2^2 - Y_psi2^eq^2), from processes.processes' |M|^2 by Gondolo-Gelmini
reaction densities."""

import math

import numpy as np
import torch
from scipy.special import k1e, kve

from . import amplitudes as amp
from .processes import processes

_V, _WV = np.polynomial.legendre.leggauss(96)  # sqrt(s) = threshold + T v^2, v in [0, sqrt 60]
_V, _WV = 0.5 * math.sqrt(60.0) * (_V + 1), 0.5 * math.sqrt(60.0) * _WV
_C, _WC = np.polynomial.legendre.leggauss(24)  # cos theta in the centre-of-mass frame


def reaction_density(T, ma, mb, mc, md, msq, shift):
    """MB reaction density of a b -> c d summed over all states, times e^(shift / T) [GeV^4]."""
    rs = max(ma + mb, mc + md) + T * _V * _V
    s = rs * rs
    pin, pout = amp.momentum_cm(s, ma, mb), amp.momentum_cm(s, mc, md)
    e1, e3 = (s + ma * ma - mb * mb) / (2 * rs), (s + mc * mc - md * md) / (2 * rs)
    t = ma * ma + mc * mc - 2 * (e1[:, None] * e3[:, None] - (pin * pout)[:, None] * _C[None, :])
    s_t, t_t = (
        torch.as_tensor(np.array(v), dtype=torch.float64, device="cpu")
        for v in (np.broadcast_to(s[:, None], t.shape), t)
    )
    ang = np.sum(_WC * msq(s_t, t_t).numpy(), axis=1)
    radial = 2 * T * _V * k1e(rs / T) * np.exp(-(rs - shift) / T) * pin * pout
    return T / (128 * math.pi**5) * float(np.sum(_WV * radial * ang))


def _n_eq_scaled(T, mass, g, ref):
    """MB n^eq e^(ref / T)."""
    return g * mass * mass * T * kve(2, mass / T) * math.exp(-(mass - ref) / T) / (2 * math.pi**2)


class Rates:
    """k_hat(x), A(x) and the MB equilibrium yields at one (m, M) [GeV]; setup:
    processes.processes' keywords."""

    def __init__(self, m, M, *, dof, **setup):
        self.m, self.M, self.dof = float(m), float(M), dof
        psi2 = amp.psi2_species(self.M, setup["psi2_split"])
        self.psi2 = {name: dofs for name, (_, dofs) in psi2.items()}
        self.mass = {"psi1": self.m} | {name: mass for name, (mass, _) in psi2.items()}
        self.mass |= {name: mass for name, (_, mass, _) in amp.PARTNERS.items()}
        self.processes = [(p, p.msq(self.mass)) for p in processes(**setup)]

    def density(self, T, process, msq, ref):
        """A process' reaction density at T with its multiplicity, times e^(ref / T) [GeV^4]."""
        a, b, c, d = (self.mass[name] for name in process.legs)
        if process.t_leg == 3:
            c, d = d, c
        return process.multiplicity * reaction_density(T, a, b, c, d, msq, ref)

    def _dt_dx(self, T):
        return (1.0 + float(self.dof.dlnh_dlnT(T)) / 3.0) / (float(self.dof.hubble(T)) * self.m / T)

    def k_hat(self, x):
        """dt/dx Gamma_conv of psi1 at theta = 1."""
        T, ref = self.m / x, self.M
        r = sum(self.density(T, p, msq, ref) for p, msq in self.processes if p.legs[0] == "psi1")
        return self._dt_dx(T) * r / _n_eq_scaled(T, self.m, amp.G_PSI1, ref)

    def sigma_v_eff(self, x):
        """<sigma v>_eff [GeV^-2] of the total psi2 density; a mixed state pair counts in both
        orders."""
        T = self.m / x
        gam = sum(
            (1 if p.legs[0] == p.legs[1] else 2) * self.density(T, p, msq, 2 * self.M)
            for p, msq in self.processes
            if p.legs[1] in self.psi2
        )
        return (
            gam
            / sum(_n_eq_scaled(T, self.mass[name], g, self.M) for name, g in self.psi2.items()) ** 2
        )

    def A(self, x):
        T = self.m / x
        return self._dt_dx(T) * float(self.dof.entropy(T)) * self.sigma_v_eff(x)

    def ln_y_eq(self, x, which):
        """ln Y^eq (MB) of psi1 or of the total psi2 at x."""
        T = self.m / x
        dofs = {"psi1": amp.G_PSI1} if which == "psi1" else self.psi2
        n = sum(_n_eq_scaled(T, self.mass[name], g, self.m) for name, g in dofs.items())
        return math.log(n / float(self.dof.entropy(T))) - x
