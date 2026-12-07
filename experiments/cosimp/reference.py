"""Number-density Boltzmann equation of electrophilic Co-SIMP (2002.04038 Eq. (1)) for
chi chi e <-> chibar e, chi and chibar merged (n the total density, g = 2), z = M/T:

    dY/dz = -<sigma v^2>_0 r(z) n_e s Y (Y - Y_eq) / (H z),

<sigma v^2>_0 the threshold rate coefficient, r(z) the exact Maxwell-Boltzmann thermal average of
Sum |M|^2 = c (4 m_e^2 - t) over its threshold value (r = 1: Eq. (1) as printed),
n_e = sqrt((eta n_gamma)^2 + 4 n_0^2), n_0 the mu = 0 density of one charge state. GeV units."""

import math

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.interpolate import CubicSpline
from scipy.special import kve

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


def hubble(T):
    return math.sqrt(8 * math.pi**3 * GSTAR / 90) * T * T / MP


def entropy(T):
    return 2 * math.pi**2 / 45 * GSTAR_S * T**3


def photon_density(T):
    return 2 * ZETA3 / math.pi**2 * T**3


def log_electron_fugacity(T):
    """ln xi with f_e = xi exp(-E/T) on the DOFS_E states giving the total n_e:
    xi = sqrt(1 + R^2), R = eta n_gamma / (DOFS_E n_1(m_e)), in logs (n_1 underflows)."""
    log_ratio = math.log(ETA * photon_density(T) / (DOFS_E * per_state_density_scaled(ME, T)))
    return 0.5 * float(np.logaddexp(0.0, 2 * (log_ratio + ME / T)))


def electron_density(T):
    """n_e- + n_e+ = sqrt((eta n_gamma)^2 + 4 n_0^2)."""
    n0 = 2 * per_state_density_scaled(ME, T) * math.exp(-ME / T)
    return math.sqrt((ETA * photon_density(T)) ** 2 + 4 * n0 * n0)


def yield_eq(M, T):
    return DOFS * per_state_density_scaled(M, T) * math.exp(-M / T) / entropy(T)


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


def _w3(s, M):
    """int dPhi_3(P; e, chi, chi) (4 m_e^2 - t) of chibar e -> chi chi e at s; t is linear in
    the e' direction cosine, so its CM average is 2 m_e^2 - 2 E_k E_q."""
    rs = math.sqrt(s)
    e_k = (s + ME * ME - M * M) / (2 * rs)

    def integrand(m2):
        beta = math.sqrt(max(1 - 4 * M * M / m2, 0.0))
        e_q = (s + ME * ME - m2) / (2 * rs)
        p_q = math.sqrt(max(_lam(s, ME * ME, m2), 0.0)) / (2 * rs)
        weight = (2 * ME * ME + 2 * e_k * e_q) / (2 * math.pi)
        return beta / (8 * math.pi) * p_q / (4 * math.pi * rs) * weight

    return quad(integrand, 4 * M * M, (rs - ME) ** 2, epsabs=0, epsrel=1e-11, limit=200)[0]


def rate_shift(M, T):
    """r = gamma(T) / (n_1(M)^2 n_1(m_e) K0), gamma the exact MB rate of chibar e -> chi chi e
    at unit fugacities: (1/(2pi)^3) int ds sqrt(s) T K1(sqrt(s)/T) Phi_2(s) W_3(s). r -> 1 at
    T -> 0; the common e^(-(2M + m_e)/T) is scaled out of both."""
    rmin = 2 * M + ME

    def integrand(u):
        rs = rmin + u
        s = rs * rs
        return (
            2 * rs * rs * T * kve(1, rs / T) * math.exp(-u / T)
            * phase_space_2(s, M, ME) * _w3(s, M) / (2 * math.pi) ** 3
        )

    gamma = quad(integrand, 0, 80 * T, epsabs=0, epsrel=1e-10, limit=200)[0]
    norm = per_state_density_scaled(M, T) ** 2 * per_state_density_scaled(ME, T) * threshold_rate(M)
    return gamma / norm


def rate_shift_spline(M, z_min=3.0, z_max=1e3, points=60):
    """r(z) as a cubic spline in ln z."""
    lz = np.linspace(math.log(z_min), math.log(z_max), points)
    spline = CubicSpline(lz, [rate_shift(M, M / math.exp(v)) for v in lz])
    return lambda z: float(spline(math.log(z)))


def solve(M, sigma_v2, z_eval, z0, y0=None, rate=None, rtol=1e-10):
    """Y at the increasing z_eval from Y(z0) = y0 (equilibrium if None); rate r(z), None: r = 1."""
    r = rate if rate is not None else (lambda z: 1.0)

    def rhs(z, u):  # u = ln Y
        T = M / z
        y = math.exp(u[0])
        k = sigma_v2 * r(z) * electron_density(T) * entropy(T) / (hubble(T) * z)
        return [-k * (y - yield_eq(M, T))]

    u0 = math.log(yield_eq(M, M / z0) if y0 is None else y0)
    z_eval = np.asarray(z_eval, dtype=float)
    sol = solve_ivp(
        rhs, (z0, z_eval[-1]), [u0], method="Radau", t_eval=z_eval, rtol=rtol, atol=1e-12 * abs(u0)
    )
    assert sol.success, sol.message
    return np.exp(sol.y[0])


def sigma_self_paper(M, sigma_v2):
    """2002.04038 Suppl.: sigma_self ~ 1e-37 cm^2 (MeV/M)^2 (<sigma v^2>/1e14 GeV^-5), in GeV^-2."""
    return 1e-37 * (1e-3 / M) ** 2 * (sigma_v2 / 1e14) / GEV2_CM2


def self_amplitude(M, sigma_self):
    """The constant |M|^2 of chi chi -> chi chi (summed over internal states, 1/2 for the
    identical finals) whose non-relativistic loss rate is n sigma_self v_rel."""
    return 64 * math.pi * DOFS**2 * M * M * sigma_self


def write_reference(path, M, sigma_v2, z0=8.0, z1=60.0, points=401):
    """z, Y_eq, Y of Eq. (1) as printed (r = 1) and with the exact r(z), r(z) as csv."""
    z = np.geomspace(z0, z1, points)
    rate = rate_shift_spline(M, z_min=0.9 * z0, z_max=1.1 * z1)
    y_const = solve(M, sigma_v2, z, z0=z0)
    y_exact = solve(M, sigma_v2, z, z0=z0, rate=rate)
    y_eq = np.array([yield_eq(M, M / v) for v in z])
    r = np.array([rate(v) for v in z])
    header = (
        f"source: experiments/cosimp/reference.py (code output), M = {M} GeV, "
        f"<sigma v^2>_0 = {sigma_v2} GeV^-5, g* {GSTAR}, g*s {GSTAR_S}, eta {ETA}, "
        f"equilibrium start z0 = {z0}\n"
        "z,Y_eq,Y_eq1_const,Y_eq1_exact,r"
    )
    table = np.column_stack([z, y_eq, y_const, y_exact, r])
    np.savetxt(path, table, delimiter=",", header=header, comments="# ")


if __name__ == "__main__":
    import sys

    write_reference(sys.argv[1], M=150e-6, sigma_v2=7.786e16)
