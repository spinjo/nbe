"""psi psi -> SM SM of the triplet at tree level, micrOMEGAs' channel set: the bosonic |M|^2 from the generated
ann_msq_closed, the fermion pairs by s-channel vector currents (_msq_ffbar). Each channel enters by its exact mean over
the CM angle; f massless except the top."""

import math
from collections.abc import Callable
from typing import NamedTuple

import torch

from . import amplitudes as amp
from . import ann_msq_closed as amc

GL2 = 1 / math.sqrt(3)  # 2-node Gauss-Legendre in cos theta: exact for the channels quadratic in t
# ordered pairs: +- = -+; 0+ = +0 = 0- = -0; ++ = --
PAIR_WEIGHT = {"00": 1, "+-": 2, "0+": 4, "++": 2}
# a split psi's ordered state pairs, observed first; together they sum to PAIR_WEIGHT
SPLIT_PAIRS = {
    ("psi_0", "psi_0"): {"00": 1},
    ("psi_0", "psi_pm"): {"0+": 2},
    ("psi_pm", "psi_pm"): {"+-": 2, "++": 2},
    ("psi_pm", "psi_0"): {"0+": 2},
}
# psi+ psi- -> f fbar: (label, Q, T3, colours, generations, massive top); psi+ psi0 -> f fbar': (label, colours, generations, top)
NEUTRAL_FERMIONS = (
    ("nu", 0.0, 0.5, 1, 3, False),
    ("lep", -1.0, -0.5, 1, 3, False),
    ("up", 2 / 3, 0.5, 3, 2, False),
    ("down", -1 / 3, -0.5, 3, 3, False),
    ("top", 2 / 3, 0.5, 3, 1, True),
)
CHARGED_FERMIONS = (("lep", 1, 3, False), ("ud", 3, 2, False), ("tb", 3, 1, True))


class Channel(NamedTuple):
    pair: str  # PAIR_WEIGHT key
    label: str
    m3: float  # final-state masses, leg 3 at t = (p1 - p3)^2
    m4: float
    sym: float  # 1/2 for identical final particles
    mean: Callable  # (s, t0, d) -> the mean of sum over all spins |M|^2 over t in [t0 - d, t0 + d] = cos theta in [-1, 1]


def _kernel(base, consts, coupling):
    """The angular mean of a generated base times its coupling."""
    k, mean = amp.device_constants(consts), getattr(amc, f"mean_{base}")
    return lambda s, t0, d: coupling * mean(s, t0, d, k(s.device))


def _gl2(msq):
    """The angular mean of a channel quadratic in t."""
    return lambda s, t0, d: 0.5 * (msq(s, t0 - GL2 * d) + msq(s, t0 + GL2 * d))


def _vh(M, mv, mh, c):
    """psi psi -> V h: (c / (s - m_V^2))^2 x the unit-coupling closed form, c = c_psi g_VVh."""
    k = amp.device_constants(amc.constants_vh(M, mv, mh))
    return _gl2(lambda s, t: (c / (s - mv * mv)) ** 2 * amc.kernel_vh(s, t, k(s.device)))


def _pm_ww(M, mw, ct, e2, cz2, mz):
    k = amp.device_constants(amc.constants_pm_ww(M, mw))

    def mean(s, t0, d):
        xyz = amc.mean_pm_ww(s, t0, d, k(s.device))
        cs = e2 / s + cz2 / (s - mz * mz)
        return ct * ct * xyz[0] + ct * cs * xyz[1] + cs * cs * xyz[2]

    return mean


def _msq_ffbar(M, m3, m4, couplings):
    """psi psi -> f fbar by s-channel vector currents: sum_f n_f [C_v^2 L.F(+m3 m4) + C_a^2 L.F(-m3 m4)]; couplings:
    (n_f, C_v(s), C_a(s)) with the propagators, for final states of one mass pair."""

    def msq(s, t):
        u = 2 * M * M + m3 * m3 + m4 * m4 - s - t
        d12, d34 = (s - 2 * M * M) / 2, (s - m3 * m3 - m4 * m4) / 2
        d13, d24 = (M * M + m3 * m3 - t) / 2, (M * M + m4 * m4 - t) / 2
        d14, d23 = (M * M + m4 * m4 - u) / 2, (M * M + m3 * m3 - u) / 2
        a = d12 + M * M
        lf = lambda b: 16 * (2 * d13 * d24 + 2 * d14 * d23 - 2 * d12 * b - 2 * a * d34 + 4 * a * b)  # noqa: E731
        lv, la = lf(d34 + m3 * m4), lf(d34 - m3 * m4)
        return sum(n * (cv(s) ** 2 * lv + ca(s) ** 2 * la) for n, cv, ca in couplings)

    return msq


def channels(M, g):
    """All psi psi -> SM SM channels at the triplet mass M and the SU(2) coupling g."""
    sw, mw, mz, mh, mt = amp.SW, amp.M_W, amp.M_Z, amp.M_H, amp.M_T
    cw = math.sqrt(1 - sw * sw)
    e, cz = g * sw, g * cw
    tu = lambda m3, m4, c: _kernel("tu", amc.constants_tu(M, m3, m4), c)  # noqa: E731
    vw = lambda mv, c: _kernel("zp_vw", amc.constants_zp_vw(M, mv, mw), c)  # noqa: E731
    out = [
        Channel("00", "W+ W-", mw, mw, 1.0, tu(mw, mw, g**4)),
        Channel("++", "W+ W+", mw, mw, 0.5, tu(mw, mw, g**4)),
        Channel("+-", "Z Z", mz, mz, 0.5, tu(mz, mz, cz**4)),
        Channel("+-", "A Z", 0.0, mz, 1.0, tu(0.0, mz, e * e * cz * cz)),
        Channel("+-", "A A", 0.0, 0.0, 0.5, tu(0.0, 0.0, e**4)),
        Channel("+-", "W+ W-", mw, mw, 1.0, _pm_ww(M, mw, g * g, e * e, cz * cz, mz)),
        Channel("+-", "Z h", mz, mh, 1.0, _vh(M, mz, mh, g * g * mz)),
        Channel("0+", "Z W+", mz, mw, 1.0, vw(mz, (g * cz) ** 2)),
        Channel("0+", "A W+", 0.0, mw, 1.0, vw(0.0, (g * e) ** 2)),
        Channel("0+", "W+ h", mw, mh, 1.0, _vh(M, mw, mh, g * g * mw)),
    ]
    neutral, charged = {}, {}  # (label, massive top) -> couplings
    for label, q, t3, nc, gens, top in NEUTRAL_FERMIONS:
        v, a = t3 / 2 - q * sw * sw, t3 / 2
        cv = lambda s, q=q, v=v: e * e * q / s + g * g * v / (s - mz * mz)  # noqa: E731
        ca = lambda s, a=a: g * g * a / (s - mz * mz)  # noqa: E731
        neutral.setdefault((label if top else "f fbar", top), []).append((nc * gens, cv, ca))
    cww = lambda s: g * g / (2 * math.sqrt(2)) / (s - mw * mw)  # noqa: E731
    for label, nc, gens, top in CHARGED_FERMIONS:
        charged.setdefault((label if top else "f fbar'", top), []).append((nc * gens, cww, cww))
    for pair, groups in (("+-", neutral), ("0+", charged)):
        for (label, top), cpl in groups.items():
            m3, m4 = (mt, mt if pair == "+-" else 0.0) if top else (0.0, 0.0)
            out.append(Channel(pair, label, m3, m4, 1.0, _gl2(_msq_ffbar(M, m3, m4, cpl))))
    return out


def cos_integral(ch, s, M):
    """int_-1^1 dcos sum|M|^2 of one channel at s, cos the CM angle between p1 and p3."""
    rs = s.sqrt()
    p_i, p_f = amp.momentum_cm(s, M, M), amp.momentum_cm(s, ch.m3, ch.m4)
    e3 = (s + ch.m3**2 - ch.m4**2) / (2 * rs)
    return 2 * ch.mean(s, M * M + ch.m3**2 - rs * e3, 2 * p_i * p_f)


def msq_total(chans, s, M, weights=PAIR_WEIGHT):
    """The s-only |M|^2 of psi psi -> F F (massless F) over all states that gives dn/dt = -<sigma v>(n^2 - n_eq^2) for
    the total triplet density; weights: the ordered state pairs summed."""
    tot = torch.zeros_like(s)
    for ch in chans:
        if ch.pair not in weights:
            continue
        tot = tot + weights[ch.pair] * ch.sym * amp.momentum_cm(s, ch.m3, ch.m4) / s.sqrt() * cos_integral(ch, s, M)
    return tot
