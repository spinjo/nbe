"""Generated closed forms from symbolic traces, not to be edited by hand: spin- and
polarisation-summed |M|^2 at theta = 1 of boson_msq's three base amplitudes (v_to_w, h_to_w,
w_to_w0: unitary gauge, m_psi2+ = m_psi2_0 = M) by an exact symbolic trace, as Laurent polynomials
in the propagator denominators a, b (c). constants_<base>(masses, couplings) -> k, kernel_<base>(s,
t, k) -> sum |M|^2, s = (p1 + p2)^2, t = (p1 - p3)^2 of psi1(p1) X(p2) -> Y(p3) psi2(p4); any
consistent mass unit. fp64: <= 1e-13 of 50-digit arithmetic from threshold to sqrt(s) -
threshold = 5 TeV at m 490, M 500."""

import torch


def constants_v_to_w(m, M, mv, mw, cv, g):
    """psi1(p1) V(p2) -> W-(p3) psi2+(p4), V = Z (mv = m_Z, cv = g c_W) or the photon (mv = 0, cv =
    e): its formula is the m_V -> 0 limit (the V current is conserved at m_psi2+ = m_psi2_0). a =
    t - M^2 (psi2+ exchange), b = u - m_W^2 (W)."""
    cc = cv**2 * g**2
    return (
        M**2,  # a
        m**2 + mv**2 + M**2,  # b
        cc
        * (
            -4
            * (2 * M**2 + mv**2)
            * (-M + m - mw)
            * (-M + m + mw)
            * (M**2 + 2 * M * m + m**2 + 2 * mw**2)
            / mw**2
        ),  # a^-2
        cc
        * (
            -4
            * (
                -(M**6) * mv**2
                + 2 * M**6 * mw**2
                + 3 * M**4 * m**2 * mv**2
                - 6 * M**4 * m**2 * mw**2
                + 4 * M**4 * mv**2 * mw**2
                + 4 * M**4 * mw**4
                + M**3 * m * mv**4
                - 12 * M**3 * m * mw**4
                - 3 * M**2 * m**4 * mv**2
                + 6 * M**2 * m**4 * mw**2
                - M**2 * m**2 * mv**4
                - 4 * M**2 * m**2 * mw**4
                + 5 * M**2 * mv**2 * mw**4
                - 2 * M**2 * mw**6
                - M * m**3 * mv**4
                + 12 * M * m**3 * mw**4
                + 4 * M * m * mv**4 * mw**2
                - 14 * M * m * mv**2 * mw**4
                - 12 * M * m * mw**6
                + m**6 * mv**2
                - 2 * m**6 * mw**2
                + m**4 * mv**4
                - 4 * m**4 * mv**2 * mw**2
                - 4 * m**2 * mv**4 * mw**2
                + 5 * m**2 * mv**2 * mw**4
                + 6 * m**2 * mw**6
                - 8 * mv**2 * mw**6
                - 4 * mw**8
            )
            / mw**4
        ),  # a^-1 b^-1
        cc
        * (
            4
            * (
                -2 * M**4 * mw**2
                + M**3 * m * mv**2
                - M**2 * m**2 * mv**2
                + 4 * M**2 * m**2 * mw**2
                - 2 * M**2 * mw**4
                - M * m**3 * mv**2
                + 2 * M * m * mv**2 * mw**2
                + 12 * M * m * mw**4
                + m**4 * mv**2
                - 2 * m**4 * mw**2
                - 2 * m**2 * mv**2 * mw**2
                - 2 * m**2 * mw**4
                + 2 * mv**2 * mw**4
                + 4 * mw**6
            )
            / mw**4
        ),  # a^-1
        cc * (4 * (M**2 - 2 * M * m + m**2 + 2 * mw**2) / mw**2),  # a^-1 b^1
        cc
        * (
            (1 / 2)
            * (
                M**4 * mv**6
                + 12 * M**4 * mv**4 * mw**2
                - 12 * M**4 * mv**2 * mw**4
                - 16 * M**4 * mw**6
                - 2 * M**2 * m**2 * mv**6
                - 24 * M**2 * m**2 * mv**4 * mw**2
                + 24 * M**2 * m**2 * mv**2 * mw**4
                + 32 * M**2 * m**2 * mw**6
                - M**2 * mv**6 * mw**2
                - 8 * M**2 * mv**4 * mw**4
                - 44 * M**2 * mv**2 * mw**6
                - 16 * M**2 * mw**8
                - 2 * M * m * mv**6 * mw**2
                - 32 * M * m * mv**4 * mw**4
                + 136 * M * m * mv**2 * mw**6
                + 96 * M * m * mw**8
                + m**4 * mv**6
                + 12 * m**4 * mv**4 * mw**2
                - 12 * m**4 * mv**2 * mw**4
                - 16 * m**4 * mw**6
                + 3 * m**2 * mv**6 * mw**2
                + 24 * m**2 * mv**4 * mw**4
                - 44 * m**2 * mv**2 * mw**6
                - 16 * m**2 * mw**8
                - 4 * mv**4 * mw**6
                + 56 * mv**2 * mw**8
                + 32 * mw**10
            )
            / mw**6
        ),  # b^-2
        cc
        * (
            -1
            / 2
            * (
                2 * M**4 * mv**4
                - 12 * M**4 * mv**2 * mw**2
                + 16 * M**4 * mw**4
                - 4 * M**2 * m**2 * mv**4
                + 24 * M**2 * m**2 * mv**2 * mw**2
                - 32 * M**2 * m**2 * mw**4
                + M**2 * mv**6
                + 6 * M**2 * mv**4 * mw**2
                - 24 * M**2 * mv**2 * mw**4
                + 16 * M**2 * mw**6
                - 2 * M * m * mv**6
                - 12 * M * m * mv**4 * mw**2
                - 96 * M * m * mw**6
                + 2 * m**4 * mv**4
                - 12 * m**4 * mv**2 * mw**2
                + 16 * m**4 * mw**4
                + m**2 * mv**6
                + 6 * m**2 * mv**4 * mw**2
                + 24 * m**2 * mv**2 * mw**4
                + 16 * m**2 * mw**6
                + 8 * mv**4 * mw**4
                + 8 * mv**2 * mw**6
                - 32 * mw**8
            )
            / mw**6
        ),  # b^-1
        cc
        * (
            (1 / 2)
            * (
                M**4 * mv**2
                - 2 * M**2 * m**2 * mv**2
                + 2 * M**2 * mv**4
                - M**2 * mv**2 * mw**2
                + 8 * M**2 * mw**4
                - 4 * M * m * mv**4
                + 6 * M * m * mv**2 * mw**2
                - 16 * M * m * mw**4
                + m**4 * mv**2
                + 2 * m**2 * mv**4
                - 5 * m**2 * mv**2 * mw**2
                + 8 * m**2 * mw**4
                + 48 * mw**6
            )
            / mw**6
        ),  # 1
        cc * (-1 / 2 * mv**2 * (-M + m) ** 2 / mw**6),  # b^1
        cc * (-2 * mv**2 * (mv**2 + 8 * mw**2) * (-(M**2) + m**2 + mw**2) / mw**4),  # a^1 b^-2
        cc
        * (-2 * (-(M**2) * mv**2 + m**2 * mv**2 - mv**2 * mw**2 - 16 * mw**4) / mw**4),  # a^1 b^-1
        cc * (2 * (mv**2 + 8 * mw**2) / mw**2),  # a^2 b^-2
    )


@torch.compile
def kernel_v_to_w(s, t, k):
    """k = constants_v_to_w(...): k[0..1] the denominators' shifts, k[2..] the coefficient of each
    monomial."""
    a = t - k[0]
    b = k[1] - s - t
    ia, ib = 1 / a, 1 / b
    return (
        k[2] * ia * ia  # a^-2
        + k[3] * ia * ib  # a^-1 b^-1
        + k[4] * ia  # a^-1
        + k[5] * ia * b  # a^-1 b^1
        + k[6] * ib * ib  # b^-2
        + k[7] * ib  # b^-1
        + k[8]  # 1
        + k[9] * b  # b^1
        + k[10] * a * ib * ib  # a^1 b^-2
        + k[11] * a * ib  # a^1 b^-1
        + k[12] * a * a * ib * ib  # a^2 b^-2
    )


def constants_h_to_w(m, M, mw, mh, g):
    """psi1(p1) h(p2) -> W-(p3) psi2+(p4); a = s - M^2 (psi2_0 in s), b = u - m_W^2 (W exchange)."""
    cc = g**4
    return (
        M**2,  # a
        m**2 + mh**2 + M**2,  # b
        cc
        * (-4 * (-M + m) ** 2 * (2 * M**2 + mw**2) * (M + m - mh) * (M + m + mh) / mw**2),  # a^-2
        cc
        * (
            4
            * (-M + m)
            * (
                M**5
                + M**4 * m
                - 2 * M**3 * m**2
                - 2 * M**3 * mw**2
                - 2 * M**2 * m**3
                + M**2 * m * mh**2
                - 4 * M**2 * m * mw**2
                + M * m**4
                - 2 * M * m**2 * mw**2
                + 3 * M * mh**2 * mw**2
                - 2 * M * mw**4
                + m**5
                - m**3 * mh**2
                + m * mh**2 * mw**2
                - 2 * m * mw**4
            )
            / mw**2
        ),  # a^-1 b^-1
        cc
        * (
            -4 * (-M + m) * (-2 * M**3 - M**2 * m + 2 * M * m**2 + 2 * M * mw**2 + m**3) / mw**2
        ),  # a^-1
        cc * (4 * (-M + m) ** 2 / mw**2),  # a^-1 b^1
        cc
        * (
            (1 / 2)
            * (
                M**4 * mh**4
                - 4 * M**4 * mh**2 * mw**2
                + 8 * M**4 * mw**4
                - 2 * M**2 * m**2 * mh**4
                + 8 * M**2 * m**2 * mh**2 * mw**2
                - 16 * M**2 * m**2 * mw**4
                + 3 * M**2 * mh**4 * mw**2
                - 8 * M**2 * mh**2 * mw**4
                + 4 * M**2 * mw**6
                - 2 * M * m * mh**4 * mw**2
                + 8 * M * m * mh**2 * mw**4
                - 24 * M * m * mw**6
                + m**4 * mh**4
                - 4 * m**4 * mh**2 * mw**2
                + 8 * m**4 * mw**4
                - m**2 * mh**4 * mw**2
                + 4 * m**2 * mw**6
                + 4 * mh**2 * mw**6
                - 8 * mw**8
            )
            / mw**4
        ),  # b^-2
        cc
        * (
            (1 / 2)
            * (
                2 * M**4 * mh**2
                - 8 * M**4 * mw**2
                - 4 * M**2 * m**2 * mh**2
                + 16 * M**2 * m**2 * mw**2
                - M**2 * mh**4
                + 2 * M**2 * mh**2 * mw**2
                + 28 * M**2 * mw**4
                + 2 * M * m * mh**4
                - 4 * M * m * mh**2 * mw**2
                - 32 * M * m * mw**4
                + 2 * m**4 * mh**2
                - 8 * m**4 * mw**2
                - m**2 * mh**4
                + 2 * m**2 * mh**2 * mw**2
                + 4 * m**2 * mw**4
                - 8 * mw**6
            )
            / mw**4
        ),  # b^-1
        cc
        * (
            (1 / 2)
            * (-M + m)
            * (
                -(M**3)
                - M**2 * m
                + M * m**2
                + 2 * M * mh**2
                - 3 * M * mw**2
                + m**3
                - 2 * m * mh**2
                + 7 * m * mw**2
            )
            / mw**4
        ),  # 1
        cc * (-1 / 2 * (-M + m) ** 2 / mw**4),  # b^1
        cc
        * (
            2
            * (-(M**2) * mh**2 + 2 * M**2 * mw**2 + m**2 * mh**2 - 2 * m**2 * mw**2 - mh**2 * mw**2)
            / mw**2
        ),  # a^1 b^-2
        cc * (2 * (-(M**2) + m**2 + mw**2) / mw**2),  # a^1 b^-1
        cc * (2),  # a^2 b^-2
    )


@torch.compile
def kernel_h_to_w(s, t, k):
    """k = constants_h_to_w(...): k[0..1] the denominators' shifts, k[2..] the coefficient of each
    monomial."""
    a = s - k[0]
    b = k[1] - s - t
    ia, ib = 1 / a, 1 / b
    return (
        k[2] * ia * ia  # a^-2
        + k[3] * ia * ib  # a^-1 b^-1
        + k[4] * ia  # a^-1
        + k[5] * ia * b  # a^-1 b^1
        + k[6] * ib * ib  # b^-2
        + k[7] * ib  # b^-1
        + k[8]  # 1
        + k[9] * b  # b^1
        + k[10] * a * ib * ib  # a^1 b^-2
        + k[11] * a * ib  # a^1 b^-1
        + k[12] * a * a * ib * ib  # a^2 b^-2
    )


def constants_w_to_w0(m, M, mw, mh, g):
    """psi1(p1) W+(p2) -> W+(p3) psi2_0(p4); a = s - M^2 (psi2+ in s), b = t - M^2 (crossed psi2
    exchange, momentum p1 - p3), c = u - m_h^2 (h exchange)."""
    cc = g**4
    return (
        M**2,  # a
        M**2,  # b
        m**2 + 2 * mw**2 + M**2 - mh**2,  # c
        cc
        * (
            -4
            * (2 * M**2 + mw**2)
            * (-M + m - mw)
            * (-M + m + mw)
            * (M**2 + 2 * M * m + m**2 + 2 * mw**2)
            / mw**2
        ),  # a^-2
        cc * (16 * (M**2 + M * m + 2 * mw**2) * (2 * M**2 - M * m + m**2 - 2 * mw**2)),  # a^-1 b^-1
        cc
        * (
            4
            * (-M + m)
            * (
                M**5
                + M**4 * m
                - 2 * M**3 * m**2
                - 2 * M**3 * mw**2
                - 2 * M**2 * m**3
                + M**2 * m * mh**2
                - 4 * M**2 * m * mw**2
                + M * m**4
                - 2 * M * m**2 * mw**2
                + 3 * M * mh**2 * mw**2
                - 2 * M * mw**4
                + m**5
                - m**3 * mh**2
                + m * mh**2 * mw**2
                - 2 * m * mw**4
            )
            / mw**2
        ),  # a^-1 c^-1
        cc
        * (
            -4
            * (
                3 * M**4
                - 3 * M**3 * m
                - 3 * M**2 * m**2
                + 5 * M**2 * mw**2
                + 3 * M * m**3
                - 14 * M * m * mw**2
                + m**2 * mw**2
                - 8 * mw**4
            )
            / mw**2
        ),  # a^-1
        cc * (-4 * (M**2 - 2 * M * m + m**2 + 2 * mw**2) / mw**2),  # a^-1 b^1
        cc
        * (
            -4
            * (2 * M**2 + mw**2)
            * (-M + m - mw)
            * (-M + m + mw)
            * (M**2 + 2 * M * m + m**2 + 2 * mw**2)
            / mw**2
        ),  # b^-2
        cc
        * (
            4
            * (-M + m)
            * (
                M**5
                + M**4 * m
                - 2 * M**3 * m**2
                - 2 * M**3 * mw**2
                - 2 * M**2 * m**3
                + M**2 * m * mh**2
                - 4 * M**2 * m * mw**2
                + M * m**4
                - 2 * M * m**2 * mw**2
                + 3 * M * mh**2 * mw**2
                - 2 * M * mw**4
                + m**5
                - m**3 * mh**2
                + m * mh**2 * mw**2
                - 2 * m * mw**4
            )
            / mw**2
        ),  # b^-1 c^-1
        cc
        * (
            -4
            * (
                3 * M**4
                - 3 * M**3 * m
                - 3 * M**2 * m**2
                + 5 * M**2 * mw**2
                + 3 * M * m**3
                - 14 * M * m * mw**2
                + m**2 * mw**2
                - 8 * mw**4
            )
            / mw**2
        ),  # b^-1
        cc
        * (
            (1 / 2)
            * (-M + m) ** 2
            * (M + m - mh)
            * (M + m + mh)
            * (mh**4 - 4 * mh**2 * mw**2 + 12 * mw**4)
            / mw**4
        ),  # c^-2
        cc
        * (
            -1
            / 2
            * (-M + m)
            * (
                -6 * M**3 * mh**2
                - 20 * M**3 * mw**2
                - 6 * M**2 * m * mh**2
                - 20 * M**2 * m * mw**2
                + 6 * M * m**2 * mh**2
                + 20 * M * m**2 * mw**2
                - 3 * M * mh**4
                - 28 * M * mw**4
                + 6 * m**3 * mh**2
                + 20 * m**3 * mw**2
                - 5 * m * mh**4
                - 4 * m * mw**4
            )
            / mw**4
        ),  # c^-1
        cc
        * (
            (-M + m)
            * (-(M**3) + M * m**2 + M * mh**2 + 7 * M * mw**2 + 3 * m * mh**2 + m * mw**2)
            / mw**4
        ),  # 1
        cc * (2 * (-M + m) * (M + m) * (mh**2 + 2 * mw**2) / mw**4),  # b^1 c^-1
        cc * ((1 / 2) * (-M + m) ** 2 / mw**4),  # b^1
        cc * (-4 * (M**2 - 2 * M * m + m**2 + 2 * mw**2) / mw**2),  # a^1 b^-1
        cc * (2 * (-M + m) * (M + m) * (mh**2 + 2 * mw**2) / mw**4),  # a^1 c^-1
        cc * ((1 / 2) * (-M + m) ** 2 / mw**4),  # a^1
    )


@torch.compile
def kernel_w_to_w0(s, t, k):
    """k = constants_w_to_w0(...): k[0..2] the denominators' shifts, k[3..] the coefficient of each
    monomial."""
    a = s - k[0]
    b = t - k[1]
    c = k[2] - s - t
    ia, ib, ic = 1 / a, 1 / b, 1 / c
    return (
        k[3] * ia * ia  # a^-2
        + k[4] * ia * ib  # a^-1 b^-1
        + k[5] * ia * ic  # a^-1 c^-1
        + k[6] * ia  # a^-1
        + k[7] * ia * b  # a^-1 b^1
        + k[8] * ib * ib  # b^-2
        + k[9] * ib * ic  # b^-1 c^-1
        + k[10] * ib  # b^-1
        + k[11] * ic * ic  # c^-2
        + k[12] * ic  # c^-1
        + k[13]  # 1
        + k[14] * b * ic  # b^1 c^-1
        + k[15] * b  # b^1
        + k[16] * a * ib  # a^1 b^-1
        + k[17] * a * ic  # a^1 c^-1
        + k[18] * a  # a^1
    )
