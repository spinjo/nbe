"""Number-density Boltzmann equation of 2103.01944 Eq. (9) for the resonant model Eq. (19), as DRAKE v1.0 solves it
(nBE.wl, models/VRES/VRES.wl): MB chi with g = 2 (Y per species, chibar the same), Drees et al. g_eff / h_eff,
x = m/T, dY/dx = -sqrt(pi/45) M_Pl g_*^(1/2) m / x^2 <sigma v>(x) (Y^2 - Y_eq^2) from x 10 (Y = Y_eq).
<sigma v> is the Gondolo-Gelmini average of sigma v_lab, Eq. (19), with the Breit-Wigner pole resolved by an arctan
substitution (DRAKE: `resonance` = the split point s_R = 4 m^2 / (1 + delta)). rho(delta) follows from
(Omega_chi h^2)_nBE = 0.060 per species, i.e. 2 Omega_chi h^2 = 0.12, the normalisation of Fig. 2 (impl D8).
Run as a module to (re)write rho_delta.csv: python -m experiments.resonant_ann.nbe."""

import math
from pathlib import Path

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import kve

from experiments.gstar import DOF

NBE_COEFF = 3.2262726e18  # sqrt(pi/45) M_Pl in GeV, DRAKE nBE.wl
OMEGA_PER_Y = 2.7633e10  # Omega h^2 per Y at m = 100 GeV, DRAKE's constants (experiments.forbidden_dm, its D5)
X0 = 10.0
W_MAX = 100.0  # e^-w cut of the Gondolo-Gelmini integral in w = x (sqrt(s)/m - 2)
POLE_WINDOW = 1e3  # half-widths of the BW integrated in the arctan variable


def omega_h2(Y, m):
    return OMEGA_PER_Y * m / 100.0 * Y


def sigma_v_lab(s, m, r, delta, gamma_t, rho):
    """Eq. (19) = DRAKE sv[s] (GeV^-2): rho^4 / (384 pi m^2) sqrt(1 - r^2/st) (1 + delta)^2 / (2 st - 1) alpha D,
    st = s / (4 m^2), alpha = 4 (2 st + 1)(2 st + r^2), D = 1/((st (1 + delta) - 1)^2 + gamma_t^2); 0 below 4 m_f^2."""
    st = np.asarray(s, dtype=float) / (4 * m * m)
    kin = np.sqrt(np.clip(1 - r * r / st, 0.0, None))
    alpha = 4 * (2 * st + 1) * (2 * st + r * r)
    D = 1 / ((st * (1 + delta) - 1) ** 2 + gamma_t**2)
    return rho**4 / (384 * math.pi * m * m) * kin * (1 + delta) ** 2 / (2 * st - 1) * alpha * D


def sigma_v(x, m, r, delta, gamma_t, rho=1.0):
    """Gondolo-Gelmini <sigma v>(x) (GeV^-2), MB: with sqrt(s) = m q, q = 2 + w/x,
    <sigma v> = rho^4 (1 + delta)^2 / (384 pi m^2) / (2 kve(2, x)^2) int dw q sqrt(q^2 - 4) sqrt(1 - r^2/st) alpha D
    kve(1, x q) e^-w (the (s - 2 m^2) of sigma = sv (s - 2 m^2)/sqrt(s (s - 4 m^2)) cancels Eq. (19)'s 2 st - 1).
    The pole w_R = x (2 / sqrt(1 + delta) - 2) of half-width dw = x gamma_t / ((1 + delta) q_R / 2) is integrated in
    theta = arctan((w - w_R) / dw) over the part of its POLE_WINDOW half-widths above threshold (also a pole just below
    threshold, delta >= 0, whose tail peaks there)."""

    def g(w):  # everything but D
        d = w / x
        q = 2 + d
        st = q * q / 4
        return (
            q
            * math.sqrt(d * (4 + d))
            * math.sqrt(max(1 - r * r / st, 0.0))
            * 4
            * (2 * st + 1)
            * (2 * st + r * r)
            * kve(1, x * q)
            * math.exp(-w)
        )

    def D(w):
        q = 2 + w / x
        return 1 / ((q * q / 4 * (1 + delta) - 1) ** 2 + gamma_t**2)

    def f(w):
        return g(w) * D(w)

    q_R = 2 / math.sqrt(1 + delta)
    w_R = x * (q_R - 2)
    dw = x * gamma_t / ((1 + delta) * q_R / 2)
    w_f = 2 * x * max(r - 1.0, 0.0)  # f f-bar threshold above 2 m (r > 1)
    kw = dict(limit=400, epsabs=0.0, epsrel=1e-9)
    lo, hi = max(w_R - POLE_WINDOW * dw, w_f), min(w_R + POLE_WINDOW * dw, W_MAX)
    if dw > 1.0 or lo >= hi:  # a pole broader than e^-w, or its window outside [w_f, W_MAX]
        pts = [w_R] if w_f < w_R < W_MAX else None
        return _norm(quad(f, w_f, W_MAX, points=pts, **kw)[0], x, m, delta, rho)
    th_lo, th_hi = math.atan((lo - w_R) / dw), math.atan((hi - w_R) / dw)

    def f_theta(th):  # f dw = g D dw, D dw = dtheta (1 + tan^2) dw D: smooth in theta
        w = w_R + dw * math.tan(th)
        return f(w) * dw / math.cos(th) ** 2

    total = quad(f_theta, th_lo, th_hi, **kw)[0]
    if lo > w_f:
        total += quad(f, w_f, lo, **kw)[0]
    if hi < W_MAX:
        total += quad(f, hi, W_MAX, **kw)[0]
    return _norm(total, x, m, delta, rho)


def _norm(integral, x, m, delta, rho):
    return rho**4 * (1 + delta) ** 2 / (384 * math.pi * m * m) * integral / (2 * kve(2, x) ** 2)


def yield_eq(x, m, g=2.0):
    """MB n_eq / s = g 45 x^2 K2(x) / (4 pi^4 h_eff)."""
    x = np.asarray(x, dtype=float)
    return g * 45 * x * x * kve(2, x) * np.exp(-x) / (4 * math.pi**4 * DOF.h_eff(m / x))


class ThermalAverage:
    """<sigma v>(x) at rho = 1 on a log-x grid, cubic in ln x of ln <sigma v>."""

    def __init__(self, m, r, delta, gamma_t, x_lo=X0 / 2, x_hi=1e8, n=241):
        lnx = np.linspace(math.log(x_lo), math.log(x_hi), n)
        self._spline = CubicSpline(
            lnx, [math.log(sigma_v(math.exp(u), m, r, delta, gamma_t)) for u in lnx]
        )

    def __call__(self, x):
        return np.exp(self._spline(np.log(x)))


def solve_nbe(rho, m, sv, x0=X0, x_end=1e8, rtol=1e-10, dense=False):
    """Y(x_end) from Y(x0) = Y_eq (Radau in ln Y against ln x), or the solve_ivp result with dense."""

    def rhs(u, y):
        x = math.exp(u)
        rate = NBE_COEFF * DOF.sqrt_gstar(m / x) * m / x * rho**4 * sv(x)
        Yeq = yield_eq(x, m)
        return [-rate * (math.exp(y[0]) - Yeq * Yeq * math.exp(-y[0]))]

    sol = solve_ivp(
        rhs,
        (math.log(x0), math.log(x_end)),
        [math.log(yield_eq(x0, m))],
        method="Radau",
        rtol=rtol,
        atol=1e-12,
        first_step=1e-6,
        dense_output=dense,
    )
    return sol if dense else math.exp(sol.y[0, -1])


def relic_rho(m, sv, target=0.060, x_end=1e8):
    """rho with (Omega_chi h^2)_nBE = target per species (brentq in ln rho)."""

    def f(ln_rho):
        return math.log(omega_h2(solve_nbe(math.exp(ln_rho), m, sv, x_end=x_end), m) / target)

    return math.exp(brentq(f, math.log(1e-6), math.log(10.0), xtol=1e-9))


def momentum_transfer_rate(x, m, r, delta, rho, g_chi=2.0):
    """gamma(x) of Eq. (6) (GeV), the Fokker-Planck rate DRAKE takes, from the exact elastic |M|^2 (bath.msq_elastic,
    f + fbar summed): gamma = 1/(3 g_chi m T) int d^3k/(2 pi)^3 g(1 - g) int_{-4 k_cm^2}^0 dt (-t) |M|^2 / (64 pi k omega
    m^2), s = m^2 + 2 omega m + m_f^2, k_cm^2 = m^2 k^2 / s, g Fermi-Dirac at T = m/x."""
    from .bath import msq_elastic

    T, mf = m / x, r * m

    def inner(k):
        om = math.sqrt(k * k + mf * mf)
        s = m * m + 2 * om * m + mf * mf
        t_min = -4 * m * m * k * k / s
        it = quad(
            lambda t: -t * msq_elastic(s / m**2, t / m**2, r, delta, rho), t_min, 0.0, epsrel=1e-11
        )[0]
        e = om / T
        occ = math.exp(-e) / (1 + math.exp(-e)) ** 2  # g (1 - g)
        return k * k / (2 * math.pi**2) * occ * it / (64 * math.pi * k * om * m * m)

    k_hi = math.sqrt((mf + 60 * T) ** 2 - mf * mf)
    return quad(inner, 0.0, k_hi, limit=200, epsrel=1e-10)[0] / (3 * g_chi * m * T)


class MomentumTransferRate:
    """gamma(x) (GeV) of Eq. (6) at rho = 1 (gamma ~ rho^4) on a log-x grid, cubic in ln x of ln gamma (as DRAKE's
    PrepSCATT tabulates it); 0 past x_hi, where gamma ~ e^{-r x} has left the fp64 range (and gamma / H < 1e-200)."""

    def __init__(self, m, r, delta, x_lo=X0 / 2, x_hi=1500.0, n=241):
        self.x_lo, self.x_hi = x_lo, x_hi
        lnx = np.linspace(math.log(x_lo), math.log(x_hi), n)
        self._spline = CubicSpline(
            lnx, [math.log(momentum_transfer_rate(math.exp(u), m, r, delta, 1.0)) for u in lnx]
        )

    def __call__(self, x):
        assert x >= self.x_lo, f"x {x} below the gamma table ({self.x_lo})"
        return 0.0 if x > self.x_hi else float(np.exp(self._spline(math.log(x))))


DELTA_GRID = np.unique(
    np.round(
        np.concatenate([np.arange(-0.42, 0.2201, 0.005), [-3e-3, -2e-3, -1e-3, 1e-3, 2e-3, 3e-3]]),
        6,
    )
)
RHO_TABLE = Path(__file__).with_name("rho_delta.csv")


def _row(args):
    """rho(delta) at 0.060 (fixed point rho <- rho (Omega / 0.060)^(1/4), Omega ~ rho^-4), and the nBE's
    x where Y is within 0.1 % / 0.01 % of Y(1e8), gamma/H at x 10, 20, 30."""
    delta, m, r, gamma_t = args
    sv = ThermalAverage(m, r, delta, gamma_t)
    rho = 1e-2
    for _ in range(60):
        om = omega_h2(solve_nbe(rho, m, sv), m)
        rho *= (om / 0.060) ** 0.25
        if abs(math.log(om / 0.060)) < 1e-10:
            break
    sol = solve_nbe(rho, m, sv, dense=True)
    lnx = np.linspace(math.log(X0), math.log(1e8), 4001)
    lnY = sol.sol(lnx)[0]
    frac = np.exp(lnY - lnY[-1]) - 1
    x_frozen = [float(np.exp(lnx[np.argmax(frac < tol)])) for tol in (1e-3, 1e-4)]
    gh = [
        momentum_transfer_rate(x, m, r, delta, rho) / float(DOF.hubble(m / x))
        for x in (10.0, 20.0, 30.0)
    ]
    return [delta, rho, om, *x_frozen, *gh]


def write_rho_table(m=1000.0, r=0.4, gamma_t=1e-5, path=RHO_TABLE, workers=4):
    from multiprocessing import Pool

    with Pool(workers) as pool:
        rows = pool.map(_row, [(float(d), m, r, gamma_t) for d in DELTA_GRID])
    header = (
        f"# rho(delta) with (Omega_chi h^2)_nBE = 0.060 per species (2 Omega h^2 = 0.12), m {m:g} GeV, r {r:g}, "
        f"gamma_t {gamma_t:g}, x 10 -> 1e8; experiments/resonant_ann/nbe.py (impl D8). x_frozen_*: nBE Y within "
        "1e-3 / 1e-4 of Y(1e8); gammaH_*: gamma/H (Eq. (6), exact elastic |M|^2) at x 10, 20, 30\n"
        "delta,rho,omega_h2,x_frozen_1e-3,x_frozen_1e-4,gammaH_10,gammaH_20,gammaH_30\n"
    )
    with open(path, "w") as fh:
        fh.write(header)
        fh.writelines(",".join(f"{v:.10g}" for v in row) + "\n" for row in rows)
    return rows


if __name__ == "__main__":
    write_rho_table()
