"""Constants and couplings of vanilla N1 leptogenesis (2605.16540 Eq. (25), 0907.0205 = HPW) at
T = 1, z = M/T. Every rate carries h_M = H(M)/M once and the clock divides it out: M fixes units."""

import math

M_PL = 1.221e19  # GeV, HPW
M1_GEV = 1.0e10
ZETA3 = 1.2020569031595942
N_GAMMA = 2 * ZETA3 / math.pi**2  # photon number density at T = 1: N_B-L = n_B-L/n_gamma
G_N = 2  # N1 helicities, summed in every |M|^2
H_T = 0.95  # top Yukawa, constant (ULYSSES's _HT)


def decay_amplitude_sq(K, hm, z):
    """|M|^2 of N1 -> l Phi, both CP channels: Gamma_rf = |M|^2/(16 pi g_N M) = K hm z."""
    return G_N * 16 * math.pi * K * hm * z**2


def scattering_prefactor(K, hm):
    """g_N 24 h_t^2 M m~/v^2 of HPW A.3 and A.63, with M m~/v^2 = 8 pi Gamma_rf/M = 8 pi K hm."""
    return G_N * 24 * H_T**2 * 8 * math.pi * K * hm
