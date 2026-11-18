"""The ALP of 2602.11100 on its fixed SM bath (2.8), Drees g* on experiments.gstar.SMClock: the
learned ALP is index 0, then the photon (1) and the charged fermions (2, ...), in equilibrium."""

import math

import numpy as np
from scipy.special import logsumexp

from beans.bath import Bath, CollisionTerm
from beans.generator import pad_like
from beans.kinematics import minkowski_inner
from experiments.gstar import DOF

ALPHA = 1 / 137.036  # 2602 text at (2.15)
# PDG 2024 masses [GeV] and charges of the 2602 (2.17)-(2.18) charged fermions
LEPTONS = {"e": 0.51099895e-3, "mu": 0.1056583755, "tau": 1.77686}
QUARKS = {  # name: (mass, Q)
    "u": (2.16e-3, 2 / 3),
    "d": (4.70e-3, -1 / 3),
    "s": (93.5e-3, -1 / 3),
    "c": (1.2730, 2 / 3),
    "b": (4.183, -1 / 3),
    "t": (172.57, 2 / 3),
}
T_QUARK = 1.0  # 2602 (2.18): quark targets and the quark m_gamma for T >= 1 GeV
T_LEPTON_MGAMMA = 0.1  # leptons alone in m_gamma for T <= 0.1 GeV; log-log interpolation between
T_F = 1e-5  # 2602's final temperature [GeV] (Sec. 2.2)


def _ln_q2_n2_rho(T, m, g, q2):
    """ln(Q^2 n^2/rho) of an ideal Fermi gas of g states at mu = 0, with e^(-m/T) factored out of f
    (no underflow at m/T ~ 1e8)."""
    u = np.logspace(-6, math.log10(60.0), 2000)[None, :]  # p/T
    z = (m / T)[:, None]
    e = np.sqrt(u**2 + z**2)
    f = np.exp(z - e) / (1.0 + np.exp(-e))  # f e^(m/T)
    dn = u**3 * f  # p^2 dp = u^3 dln u, times T^3
    n = g / (2 * math.pi**2) * np.trapezoid(dn, np.log(u), axis=1) * T**3
    rho = g / (2 * math.pi**2) * np.trapezoid(dn * e, np.log(u), axis=1) * T**4
    return math.log(q2) + 2 * np.log(n) - np.log(rho) - m / T


class PhotonMass:
    """m_gamma^2(T) = 4 pi alpha sum_i Q_i^2 n_i^2/rho_i, 2602 (2.17): leptons for T <= 0.1 GeV,
    leptons + quarks for T >= 1 GeV, log-log linear in between (2602 Fig. 5 leaves it open)."""

    def __init__(self):
        lnT = np.linspace(math.log(1e-6), math.log(DOF.T_max), 600)
        T = np.exp(lnT)
        lep = [_ln_q2_n2_rho(T, m, 4, 1.0) for m in LEPTONS.values()]
        qrk = [_ln_q2_n2_rho(T, m, 12, q * q) for m, q in QUARKS.values()]
        c = math.log(4 * math.pi * ALPHA)
        ln_lep, ln_full = c + logsumexp(lep, axis=0), c + logsumexp(lep + qrk, axis=0)
        lo, hi = math.log(T_LEPTON_MGAMMA), math.log(T_QUARK)
        t = np.clip((lnT - lo) / (hi - lo), 0.0, 1.0)
        a, b = np.interp(lo, lnT, ln_lep), np.interp(hi, lnT, ln_full)
        self.lnT = lnT
        self.ln_m2 = np.where(lnT <= lo, ln_lep, np.where(lnT >= hi, ln_full, a + t * (b - a)))

    def __call__(self, T):
        """m_gamma [GeV] at T [GeV]."""
        return float(np.exp(0.5 * np.interp(math.log(T), self.lnT, self.ln_m2)))


class _RowScaled(CollisionTerm):
    """An ALP term whose weight carries row_factor(condition): each condition row's rate against
    the centre's (f_a^-2, g^2)."""

    def __init__(self, idxs_in, idxs_out, particles, row_factor):
        super().__init__(idxs_in, idxs_out, particles)
        self.row_factor = row_factor

    def _per_row(self, w):
        return w * pad_like(self.row_factor(self.particles[0].condition), w)


def _invariants(p):
    # 2 p1.p_k for k = 2, 3, 4: the m_a -> 0 forms factorise into these, and u = 2 m^2 - s - t would
    # cancel catastrophically in the forward peaks
    p1, *rest = p.unbind(dim=-2)
    return [2.0 * minkowski_inner(p1, q) for q in rest]


class LeptonAnnihilation(_RowScaled):
    """a gamma <-> l+ l- (legs a, gamma, l, l): 8 c s^2/((m^2-t)(m^2-u)), c = e^2 m^2/(2 f_a^2) at
    the centre f_a, 2602 (2.11) at m_a -> 0, summed over partner states (g_e- g_e+ g_gamma = 8)."""

    def __init__(self, idxs_in, idxs_out, particles, coupling, row_factor):
        super().__init__(idxs_in, idxs_out, particles, row_factor)
        self.coupling = float(coupling)

    def get_amplitude(self, p):
        s, m2_t, m2_u = _invariants(p)
        return self._per_row(8.0 * self.coupling * s**2 / (m2_t * m2_u))


class LeptonCompton(LeptonAnnihilation):
    """a l <-> gamma l (legs a, l, gamma, l): 16 c t^2/((s-m^2)(m^2-u)), 2602 (2.12) at m_a -> 0;
    16 = g_l g_gamma g_l for each of the l- and l+ targets."""

    def get_amplitude(self, p):
        s_m2, t_neg, m2_u = _invariants(p)  # t = -2 p1.p3, both massless
        return self._per_row(16.0 * self.coupling * t_neg**2 / (s_m2 * m2_u))


class Primakoff(_RowScaled):
    """a f <-> gamma f (legs a, f, gamma, f), 2602 (2.16) at m_a -> 0, m_gamma(T) in the t channel:
    W = 16 N_c^2 |M|^2 = 8 N_c pi alpha Q^2 g^2 (-t)(2 (s-m^2)^2 + 2 t s + t^2)/(t - m_gamma^2)^2,
    g [GeV^-1] at the centre. A quark target vanishes below T_QUARK (2.18)."""

    def __init__(
        self, idxs_in, idxs_out, particles, *, g_gev, m_gev, q2, n_c, quark, clock, photon_mass,
        row_factor,
    ):  # fmt: skip
        super().__init__(idxs_in, idxs_out, particles, row_factor)
        self.g2, self.m2, self.factor = g_gev**2, m_gev**2, 8.0 * n_c * math.pi * ALPHA * q2
        self.quark, self.clock, self.photon_mass = quark, clock, photon_mass

    def get_amplitude(self, p):
        logx = self.particles[0].logx
        T, unit = self.clock.temperature(logx), math.exp(logx) / self.clock.m  # a/T_ref [1/GeV]
        if self.quark and T < T_QUARK:
            return 0.0
        s_m2, t_neg, _ = _invariants(p)
        s = s_m2 + self.m2 * unit**2
        mg2 = (self.photon_mass(T) * unit) ** 2
        k = t_neg * (2 * s_m2**2 - 2 * t_neg * s + t_neg**2) / (t_neg + mg2) ** 2
        return self._per_row(self.factor * self.g2 / unit**2 * k)  # g [1/GeV] scales by 1/unit


class NeffAlpBath(Bath):
    """[alp, photon, fermions...]: the ALP's terms, H from the clock."""

    def __init__(self, particles, clock, terms, madnis=None):
        super().__init__(particles, madnis=madnis, clock=clock)
        self.process_list = list(terms)
        self.process_list_by_particle = {0: list(terms)}
