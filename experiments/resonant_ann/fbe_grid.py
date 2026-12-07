"""Grid fBE referee (impl resonant_ann S9): DRAKE's fBE (2103.01944 Eqs. (3)-(6), DRAKE v1.0 src/fBE.wl) for the VRES toy,
solved on a momentum grid, independent of the beans march.

chi is MB with g = 2 (f per species, chibar identical), the bath in equilibrium at T = m / x.
- Grid: comoving u = p / T~, T~ = T (h_eff(T) / h_eff(T0))^(1/3) (T~ a const, so df/dt at fixed u = C[f], no drift term);
  N cells of width du on [0, u_max], nodes at the cell centres, cell volumes V_i = int u^2 du.
- Elastic: DRAKE's Fokker-Planck operator Eq. (5), (gamma/2)[T E f'' + (2TE/p + p + Tp/E) f' + 3 f]
  = (gamma / 2p^2) d/dp [p^2 (T E f' + p f)], as finite volumes with the face flux T E e^(-E/T) d(f e^(E/T))/dp
  (exponential fitting: number conserved exactly, e^(-E/T) stationary exactly); gamma = rho^4 nbe.MomentumTransferRate.
- Annihilation (DRAKE fBE.wl / compiled.wl: Cann = AM.(q^2 feq) feq - AM.(q^2 f) f): df(p)/dt = g int d^3k/(2pi)^3
  <sv>_theta(p, k) [feq(p) feq(k) - f(p) f(k)], <sv>_theta = 1/2 int dcos (1 - p k cos / (E_p E_k)) sv_lab(s)
  = (1 / (8 p k E_p E_k)) int_{s-}^{s+} sv_lab(s) (s - 2 m^2) ds, s+- = 2 m^2 + 2 (E_p E_k +- p k).
  sv_lab (s - 2 m^2) = a(s) D(s), D the Breit-Wigner of Eq. (19); the pole part a(M^2) D is taken in the narrow-width limit
  (a box in k: the pairs whose s-range contains M^2, integrated against the piecewise-linear f) plus its Lorentzian
  tails (analytic, AnnihilationKernel.tail), the rest
  (a(s) - a(M^2)) D is tabulated in s (cumulative Gauss-Legendre, dense around the pole) and integrated with the cell
  volumes. Valid for a pole above threshold by many widths (Fig. 2 delta <= -0.005: 500 widths).
- Time: ln x, dt / dln x = 1 / H~ = NBE_COEFF g_*^(1/2) m / (x s(T)) (the nBE ODE's coefficient, nbe.solve_nbe), scipy
  BDF with the analytic Jacobian.
Readouts: Y = n / s, T_chi = <p^2 / (3 E)> (DRAKE's y = m T_chi / s^(2/3)), f(u) snapshots."""

import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import roots_legendre

from experiments.gstar import DOF

from .nbe import NBE_COEFF, X0, MomentumTransferRate

G_CHI = 2.0
_GL4 = roots_legendre(4)
_GL6 = roots_legendre(6)
_GL8 = roots_legendre(8)
Z_CUT = 30.0


def _gl(fun, a, b, rule):
    """Gauss-Legendre of fun on [a, b] (arrays of equal shape)."""
    z, w = rule
    mid, half = (a + b) / 2, (b - a) / 2
    return half * sum(wk * fun(mid + half * zk) for zk, wk in zip(z, w))


class AnnihilationKernel:
    """<sv>_theta pieces for chi chibar -> f fbar through the s-channel vector (Eq. (19), nbe.sigma_v_lab)."""

    def __init__(self, m, r, delta, gamma_t, rho, s_max):
        assert delta < 0, "pole above threshold only (narrow-width split)"
        self.m, self.r, self.delta, self.gamma_t, self.rho = m, r, delta, gamma_t, rho
        self.M2 = 4 * m * m / (1 + delta)
        self.W = gamma_t * self.M2  # D = M^4 / ((s - M^2)^2 + W^2)
        assert self.M2 - 4 * m * m > 300 * self.W, "pole within 300 widths of threshold: narrow-width split invalid"
        self.a_R = float(self.a(self.M2))
        self.c_res = self.a_R * math.pi * self.M2 / gamma_t  # int a(M^2) D ds over the pole
        c = self.M2 / 2 - m * m  # s = M^2 <=> E_p E_k - p k cos = c
        self.c, self.R = c, math.sqrt(c * c - m**4)
        # cumulative background table I(s) = int_{4m^2}^s (a - a_R) D
        s0, m2 = 4 * m * m, m * m
        t = np.concatenate(
            [[0.0], m2 * np.logspace(-10, math.log10((s_max - s0) / m2), 6000)]
        )
        off = self.W * np.logspace(-2, 8, 1000)
        pole = self.M2 + np.concatenate([-off[::-1], [0.0], off])
        nodes = np.unique(np.concatenate([s0 + t, pole[(pole > s0) & (pole < s_max)]]))
        seg = _gl(self.h_bg, nodes[:-1], nodes[1:], _GL8)
        self.nodes, self.table = nodes, np.concatenate([[0.0], np.cumsum(seg)])

    def a(self, s):
        """sv_lab(s) (s - 2 m^2) / D(s)."""
        st = np.asarray(s) / (4 * self.m**2)
        kin = np.sqrt(np.clip(1 - self.r**2 / st, 0.0, None))
        return self.rho**4 * (1 + self.delta) ** 2 / (192 * math.pi) * kin * 4 * (2 * st + 1) * (2 * st + self.r**2)

    def D(self, s):
        st = np.asarray(s) / (4 * self.m**2)
        return 1 / ((st * (1 + self.delta) - 1) ** 2 + self.gamma_t**2)

    def h_bg(self, s):
        return (self.a(s) - self.a_R) * self.D(s)

    def bg_integral(self, lo, hi):
        """int_lo^hi (a - a_R) D ds: the table, or Gauss-Legendre on short intervals away from the pole."""
        out = np.interp(hi, self.nodes, self.table) - np.interp(lo, self.nodes, self.table)
        short = (hi - lo < 0.02 * self.m**2) & (
            np.minimum(abs(lo - self.M2), abs(hi - self.M2)) > 200 * self.W
        ) & ~((lo < self.M2) & (hi > self.M2))
        if short.any():
            out[short] = _gl(self.h_bg, lo[short], hi[short], _GL6)
        return out

    def tail(self, lo, hi):
        """The pole part beyond its narrow-width step: a(M^2) M^2 / gamma_t [R(z_hi) - R(z_lo)], z = (s - M^2) / W,
        R(z) = arctan z - (pi / 2) sgn z = -arctan(1 / z) (the Lorentzian tails), odd; set to 0 within Z_CUT widths of the
        pole, where its odd part integrates to ~0 and its jump would undo the exact window integration."""
        out = np.zeros(np.shape(lo))
        for s, sign in ((hi, 1.0), (lo, -1.0)):
            z = (s - self.M2) / self.W
            far = abs(z) > Z_CUT
            out[far] -= sign * np.arctan(1 / z[far])
        return self.a_R * self.M2 / self.gamma_t * out

    def window(self, p, E):
        """k range of the pairs (p, k) whose s-range contains M^2 (in the narrow-width limit)."""
        m2 = self.m**2
        return abs(self.c * p - E * self.R) / m2, (self.c * p + E * self.R) / m2


class FBEGrid:
    """f(u) for one Fig. 2 point; elastic 'fp' (DRAKE Eq. (5)) times gamma_scale, or 'none'."""

    def __init__(self, m, r, delta, gamma_t, rho, n=400, u_max=60.0, x0=X0, gamma_scale=1.0, elastic="fp", mtr=None):
        self.m, self.rho, self.x0, self.gamma_scale, self.elastic = m, rho, x0, gamma_scale, elastic
        self.n, self.du = n, u_max / n
        self.uf = self.du * np.arange(n + 1)  # faces
        self.u = (self.uf[:-1] + self.uf[1:]) / 2
        self.V = (self.uf[1:] ** 3 - self.uf[:-1] ** 3) / 3
        self.T0 = m / x0
        self.h0 = float(DOF.h_eff(self.T0))
        p_max = u_max * self.T0 * 1.0001
        E_max = math.sqrt(m * m + p_max**2)
        self.ker = AnnihilationKernel(m, r, delta, gamma_t, rho, s_max=2 * m * m + 2 * (E_max**2 + p_max**2) * 1.01)
        self.mtr = mtr if mtr is not None else (MomentumTransferRate(m, r, delta) if elastic == "fp" else None)
        zl, wl = _GL4
        self._z, self._w = (zl + 1) / 2, wl / 2  # on [0, 1]
        self._cache = {}

    # ---- state at x
    def temps(self, x):
        T = self.m / x
        return T, T * (float(DOF.h_eff(T)) / self.h0) ** (1 / 3)

    def inv_hubble(self, x):
        T = self.m / x
        return NBE_COEFF * float(DOF.sqrt_gstar(T)) * self.m / (x * float(DOF.entropy(T)))

    def operators(self, lnx):
        """(P, L, feq, 1/H~) at ln x: FP matrix P (tridiagonal, dense), loss-rate matrix L (rate_i = (L f)_i)."""
        if lnx in self._cache:
            return self._cache[lnx]
        x = math.exp(lnx)
        T, Tt = self.temps(x)
        m, n = self.m, self.n
        p = self.u * Tt
        E = np.sqrt(m * m + p * p)
        feq = np.exp(-E / T)
        # annihilation: background with the cell volumes, pole part against the piecewise-linear f
        P_, K_ = np.meshgrid(p, p, indexing="ij")
        E_, EK = np.meshgrid(E, E, indexing="ij")
        sm = 2 * m * m + 2 * (E_ * EK - P_ * K_)
        sp = 2 * m * m + 2 * (E_ * EK + P_ * K_)
        Kbg = (self.ker.bg_integral(sm.ravel(), sp.ravel()).reshape(sm.shape) + self.ker.tail(sm, sp)) / (
            8 * P_ * K_ * E_ * EK
        )
        L = G_CHI / (2 * math.pi**2) * Kbg * (Tt**3 * self.V)[None, :]
        lo, hi = self.ker.window(p, E)
        knodes = np.concatenate([[0.0], p])  # interval c spans [knodes[c], knodes[c+1]]; f constant below p_0
        a = np.clip(lo[:, None], knodes[None, :-1], knodes[None, 1:])
        b = np.clip(hi[:, None], knodes[None, :-1], knodes[None, 1:])
        z = a[..., None] + (b - a)[..., None] * self._z  # (n, n, 4) GL nodes
        wz = (b - a)[..., None] * self._w * z / np.sqrt(m * m + z * z)  # weight x k / E_k
        left = knodes[None, :-1, None]
        dk = (knodes[1:] - knodes[:-1])[None, :, None]
        t = (z - left) / dk  # linear interpolation fraction towards node c (interval c = [node c-1, node c])
        B = np.zeros((n, n))
        B += (wz * t).sum(-1)  # onto node c (the right end of interval c)
        B[:, :-1] += (wz[:, 1:] * (1 - t[:, 1:])).sum(-1)  # onto node c-1 (left end), interval 0 has none
        B[:, 0] += (wz[:, 0] * (1 - t[:, 0])).sum(-1)  # interval 0: f constant = f_0
        L += G_CHI * self.ker.c_res / (16 * math.pi**2 * (p * E))[:, None] * B
        # Fokker-Planck in flux form
        Pm = np.zeros((n, n))
        if self.elastic == "fp":
            gam = self.gamma_scale * self.rho**4 * self.mtr(x)
            if gam > 0:
                pf = self.uf[1:-1] * Tt
                Ef = np.sqrt(m * m + pf * pf)
                ah = (E[1:] - E[:-1]) / (2 * T)
                coef = pf**2 * T * Ef / (self.du * Tt)  # p_f^2 T E_f / dp
                up, dn = coef * np.exp(ah), coef * np.exp(-ah)  # flux_f = up f_{i+1} - dn f_i
                vol = Tt**3 * self.V
                i = np.arange(n - 1)
                # cell i gains +flux_{i+1/2}, cell i+1 loses it
                Pm[i, i + 1] += up / vol[i]
                Pm[i, i] -= dn / vol[i]
                Pm[i + 1, i + 1] -= up / vol[i + 1]
                Pm[i + 1, i] += dn / vol[i + 1]
                Pm *= gam / 2
        out = (Pm, L, feq, self.inv_hubble(x))
        if len(self._cache) > 8:
            self._cache.clear()
        self._cache[lnx] = out
        return out

    def rhs(self, lnx, f):
        Pm, L, feq, ih = self.operators(lnx)
        return ih * (Pm @ f - f * (L @ f) + feq * (L @ feq))

    def jac(self, lnx, f):
        Pm, L, feq, ih = self.operators(lnx)
        return ih * (Pm - np.diag(L @ f) - f[:, None] * L)

    # ---- readouts
    def Y(self, x, f):
        T, Tt = self.temps(x)
        return G_CHI * Tt**3 * (self.V @ f) / (2 * math.pi**2 * float(DOF.entropy(T)))

    def T_chi(self, x, f):
        _, Tt = self.temps(x)
        p = self.u * Tt
        E = np.sqrt(self.m**2 + p * p)
        return (self.V * p * p / (3 * E)) @ f / (self.V @ f)

    def number_rate_eq(self, x):
        """g int d^3p/(2pi)^3 feq (L feq), the equilibrium annihilation rate density (= <sv> n_eq^2)."""
        _, L, feq, _ = self.operators(math.log(x))
        _, Tt = self.temps(x)
        return G_CHI * Tt**3 / (2 * math.pi**2) * (self.V * feq) @ (L @ feq)

    def n_eq(self, x):
        _, L, feq, _ = self.operators(math.log(x))
        _, Tt = self.temps(x)
        return G_CHI * Tt**3 / (2 * math.pi**2) * (self.V @ feq)

    def solve(self, x_end, rtol=1e-7, atol=1e-24, n_out=300, f0=None):
        """BDF from f = e^(-E/T) at x0 (DRAKE's start, chemical + kinetic equilibrium) to x_end."""
        if f0 is None:
            f0 = self.operators(math.log(self.x0))[2]
        t_eval = np.linspace(math.log(self.x0), math.log(x_end), n_out)
        sol = solve_ivp(
            self.rhs, (t_eval[0], t_eval[-1]), f0, method="BDF", jac=self.jac, rtol=rtol, atol=atol, t_eval=t_eval
        )
        assert sol.success, sol.message
        x = np.exp(sol.t)
        Y = np.array([self.Y(xx, sol.y[:, i]) for i, xx in enumerate(x)])
        Tc = np.array([self.T_chi(xx, sol.y[:, i]) for i, xx in enumerate(x)])
        return dict(x=x, Y=Y, T_chi_over_T=Tc * x / self.m, f=sol.y.T, u=self.u, nfev=sol.nfev, njev=sol.njev)
