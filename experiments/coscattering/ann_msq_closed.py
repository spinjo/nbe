"""Generated closed forms from symbolic traces, not to be edited by hand: spin- and
polarisation-summed |M|^2 of the triplet's psi2(p1) psi2(p2) -> B3(p3) B4(p4) annihilations into
bosons (unitary gauge, m_psi2+ = m_psi2_0 = M) by an exact symbolic trace, as Laurent polynomials in
the denominators; s = (p1 + p2)^2, t = (p1 - p3)^2, any consistent mass unit. Bases (couplings in
experiments/coscattering/ann_msq.py): tu (psi2 exchange in t and u, unit couplings), pm_ww and zp_vw
(psi2 exchange in t + an s-channel vector: the coefficients X, Y, Z of ct^2, ct cs, cs^2), vh
(s-channel V -> V h, unit coupling). k = constants_<base>(masses). mean_<base>(s, t0, d, k): the
exact mean over cos theta (t in [t0 - d, t0 + d]) of tu, pm_ww, zp_vw, from the Laurent terms about
the midpoint (powers, atanh, no cancellation as d -> 0); kernel_vh(s, t, k): vh at one t (quadratic
in t)."""

import torch


def constants_tu(M, m3, m4):
    """psi2 psi2 -> V3 V4 by psi2 exchange in t and u, unit couplings; a = t - M^2, b = u - M^2."""
    return (
        M**2,  # a
        M**2 + m3**2 + m4**2,  # b
        -8 * (2 * M**2 + m3**2) * (2 * M**2 + m4**2),  # msq: a^-2
        16 * (-2 * M**2 + m3**2 + m4**2) * (2 * M**2 + m3**2 + m4**2),  # msq: a^-1 b^-1
        -16 * (2 * M**2 + m3**2 + m4**2),  # msq: a^-1
        8,  # msq: a^-1 b^1
        -8 * (2 * M**2 + m3**2) * (2 * M**2 + m4**2),  # msq: b^-2
        -16 * (2 * M**2 + m3**2 + m4**2),  # msq: b^-1
        8,  # msq: a^1 b^-1
    )


@torch.compile
def mean_tu(s, t0, d, k):
    """psi2 psi2 -> V3 V4 by psi2 exchange in t and u. The mean over cos theta in [-1, 1]: t in
    [t0 - d, t0 + d] (constants_tu)."""
    a = t0 - k[0]
    b = k[1] - s - t0
    K = a + b
    m_a_m2 = 1 / (a * a - d * d)
    m_a_m1 = torch.atanh(d / a) / d
    m_b_m2 = 1 / (b * b - d * d)
    m_b_m1 = torch.atanh(d / b) / d
    msq = (
        k[2] * (m_a_m2)
        + k[3] * ((1 / K) * m_a_m1 + (1 / K) * m_b_m1)
        + k[4] * (m_a_m1)
        + k[5] * ((K) * m_a_m1 + (-1) * 1.0)
        + k[6] * (m_b_m2)
        + k[7] * (m_b_m1)
        + k[8] * ((K) * m_b_m1 + (-1) * 1.0)
    )
    return msq


def constants_pm_ww(M, m4):
    """psi2+ psi2- -> W+(p3) W-(p4) (m4 = m_W): psi2_0 in t (ct = g^2) + A, Z in s (cs = e^2 / s +
    (g c_W)^2 / (s - m_Z^2)), the coefficients of ct^2, ct cs, cs^2; a = t - M^2, b = s."""
    return (
        M**2,  # a
        0.0,  # b
        -8 * (2 * M**2 + m4**2) ** 2,  # X: a^-2
        16 * (-M + m4) * (M + m4),  # X: a^-1
        -8,  # X: a^-1 b^1
        -2 * (-8 * M**2 + 5 * m4**2) / m4**2,  # X: 1
        8 / m4**2,  # X: b^1
        4 / m4**2,  # X: a^1
        -2 / m4**4,  # X: a^1 b^1
        -2 / m4**4,  # X: a^2
        -16 * m4**2 * (2 * M**2 + m4**2),  # Y: a^-1
        -16 * (M**2 + 2 * m4**2),  # Y: a^-1 b^1
        8 * (4 * M**2 + 3 * m4**2),  # Y: 1
        4 * (-8 * M**2 + 5 * m4**2) / m4**2,  # Y: b^1
        -16 / m4**2,  # Y: b^2
        -16 / m4**2,  # Y: a^1 b^1
        4 / m4**4,  # Y: a^1 b^2
        -8 / m4**2,  # Y: a^2
        4 / m4**4,  # Y: a^2 b^1
        -24 * m4**4,  # Z: 1
        8 * (-8 * M**2 + m4**2),  # Z: b^1
        -2 * (-8 * M**2 + 17 * m4**2) / m4**2,  # Z: b^2
        8 / m4**2,  # Z: b^3
        48 * m4**2,  # Z: a^1
        -40,  # Z: a^1 b^1
        12 / m4**2,  # Z: a^1 b^2
        -2 / m4**4,  # Z: a^1 b^3
        -24,  # Z: a^2
        8 / m4**2,  # Z: a^2 b^1
        -2 / m4**4,  # Z: a^2 b^2
    )


@torch.compile
def mean_pm_ww(s, t0, d, k):
    """psi2+ psi2- -> W+ W-: X, Y, Z. The mean over cos theta in [-1, 1]: t in [t0 - d, t0 + d]
    (constants_pm_ww)."""
    a = t0 - k[0]
    b = s + k[1]
    m_a_m2 = 1 / (a * a - d * d)
    m_a_m1 = torch.atanh(d / a) / d
    m_a_1 = a
    m_a_2 = a**2 + 1 / 3 * d**2
    X = (
        k[2] * (m_a_m2)
        + k[3] * (m_a_m1)
        + k[4] * b * (m_a_m1)
        + k[5] * (1.0)
        + k[6] * b * (1.0)
        + k[7] * (m_a_1)
        + k[8] * b * (m_a_1)
        + k[9] * (m_a_2)
    )
    Y = (
        k[10] * (m_a_m1)
        + k[11] * b * (m_a_m1)
        + k[12] * (1.0)
        + k[13] * b * (1.0)
        + k[14] * b * b * (1.0)
        + k[15] * b * (m_a_1)
        + k[16] * b * b * (m_a_1)
        + k[17] * (m_a_2)
        + k[18] * b * (m_a_2)
    )
    Z = (
        k[19] * (1.0)
        + k[20] * b * (1.0)
        + k[21] * b * b * (1.0)
        + k[22] * b * b * b * (1.0)
        + k[23] * (m_a_1)
        + k[24] * b * (m_a_1)
        + k[25] * b * b * (m_a_1)
        + k[26] * b * b * b * (m_a_1)
        + k[27] * (m_a_2)
        + k[28] * b * (m_a_2)
        + k[29] * b * b * (m_a_2)
    )
    return X, Y, Z


def constants_zp_vw(M, m3, m4):
    """psi2+(p1) psi2_0(p2) -> V(p3) W+(p4) (m3 = m_V, m4 = m_W): psi2+ in t + W in s, unit coupling
    (|M|^2 x (g c_V)^2); a = t - M^2, b = s - m_W^2."""
    return (
        M**2,  # a
        m4**2,  # b
        -8 * (2 * M**2 + m3**2) * (2 * M**2 + m4**2),  # msq: a^-2
        -16 * (M**2 * m3**2 + 2 * M**2 * m4**2 + 2 * m3**2 * m4**2 + m4**4),  # msq: a^-1 b^-1
        -8 * (4 * M**2 + m3**2 + 2 * m4**2),  # msq: a^-1
        -8,  # msq: a^-1 b^1
        2
        * (
            4 * M**2 * m3**4
            - 12 * M**2 * m3**2 * m4**2
            - 16 * M**2 * m4**4
            + m3**4 * m4**2
            - 14 * m3**2 * m4**4
            - 8 * m4**6
        )
        / m4**2,  # msq: b^-2
        4 * (-8 * M**2 * m4**2 + m3**4 + m3**2 * m4**2 - 4 * m4**4) / m4**2,  # msq: b^-1
        -24,  # msq: 1
        2 * m3**2 * (m3**2 + 8 * m4**2) / m4**2,  # msq: a^1 b^-2
        -2 * (m3**2 + 16 * m4**2) / m4**2,  # msq: a^1 b^-1
        -2 * (m3**2 + 8 * m4**2) / m4**2,  # msq: a^2 b^-2
    )


@torch.compile
def mean_zp_vw(s, t0, d, k):
    """psi2+ psi2_0 -> V W+. The mean over cos theta in [-1, 1]: t in [t0 - d, t0 + d]
    (constants_zp_vw)."""
    a = t0 - k[0]
    b = s - k[1]
    ib = 1 / b
    m_a_m2 = 1 / (a * a - d * d)
    m_a_m1 = torch.atanh(d / a) / d
    m_a_1 = a
    m_a_2 = a**2 + 1 / 3 * d**2
    msq = (
        k[2] * (m_a_m2)
        + k[3] * ib * (m_a_m1)
        + k[4] * (m_a_m1)
        + k[5] * b * (m_a_m1)
        + k[6] * ib * ib * (1.0)
        + k[7] * ib * (1.0)
        + k[8] * (1.0)
        + k[9] * ib * ib * (m_a_1)
        + k[10] * ib * (m_a_1)
        + k[11] * ib * ib * (m_a_2)
    )
    return msq


def constants_vh(M, m3, m4):
    """psi2 psi2 -> V(p3) h(p4) by V* in s, unit coupling (m3 = m_V, m4 = m_h); a = t, b = s."""
    return (
        0.0,  # a
        0.0,  # b
        -2 * (M**4 - 3 * M**2 * m3**2 + M**2 * m4**2 + m3**2 * m4**2) / m3**2,  # msq: 1
        2 * (M**2 + 2 * m3**2) / m3**2,  # msq: b^1
        2 * (2 * M**2 + m3**2 + m4**2) / m3**2,  # msq: a^1
        -2 / m3**2,  # msq: a^1 b^1
        -2 / m3**2,  # msq: a^2
    )


@torch.compile
def kernel_vh(s, t, k):
    """k = constants_vh(...): k[0..1] the denominators' shifts, then the coefficients."""
    a = t + k[0]
    b = s + k[1]
    msq = k[2] + k[3] * b + k[4] * a + k[5] * a * b + k[6] * a * a
    return msq
