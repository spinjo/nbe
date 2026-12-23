"""The processes of a setup, listed once for the bath (bath.py) and the surface locator's rates
(rates.py). Legs by name: psi1, psi2 or its states psi2_0 and psi2_pm, and the SM partners of
amplitudes.PARTNERS."""

import math
from collections.abc import Callable
from typing import NamedTuple

from . import amplitudes as amp
from . import ann_msq
from . import boson_msq as bm

DARK = ("psi1", "psi2")  # the marched species
STATE_OF = {"psi2_0": "psi2", "psi2_pm": "psi2"}  # a leg's species: a split psi2's states
NAMES = (*DARK, *STATE_OF, *amp.PARTNERS)  # the bath's order


def species_of(leg):
    return STATE_OF.get(leg, leg)


class Process(NamedTuple):
    """a b -> c d by leg name. msq(mass) -> (s, t) -> |M|^2 summed over all states,
    t = (p_a - p_c)^2 or with t_leg 3 (p_a - p_d)^2, GeV; mixing: |M|^2 is at theta = 1 and scales
    with theta^2."""

    legs: tuple
    multiplicity: int
    msq: Callable
    mixing: bool = False
    t_leg: int = 2


def processes(*, g2, boson_channels, top_channels, annihilation, psi2_split):
    """The setup's processes: the light conversion psi1 f -> psi2 f', psi2 psi2 -> f f (massless f
    standing in for every SM final state, only sigma(s) enters), and optionally the boson and top
    conversions."""
    assert annihilation in ("s_wave", "tree"), f"model.annihilation {annihilation}"
    assert not psi2_split or annihilation == "tree", "psi2_split needs model.annihilation tree"
    p0, pm = ("psi2_0", "psi2_pm") if psi2_split else ("psi2", "psi2")

    def tree(weights):
        def msq(mass):
            channels = ann_msq.channels(mass[p0], g2)
            return lambda s, t: ann_msq.msq_total(channels, s, mass[p0], weights)

        return msq

    def s_wave(mass):
        M = mass["psi2"]
        return lambda s, t: 16 * math.pi * amp.G_PSI2**2 * amp.sigma_v(M, g2) * (s - 2 * M * M)

    def light(mass):
        return lambda s, t: amp.msq_conversion(s, t, 0.0, 0.0, mass["psi1"], mass[pm], g2)

    out = [Process(("psi1", "f", pm, "f"), amp.N_CHANNELS, light, mixing=True)]
    if psi2_split:
        out += [
            Process((a, b, "f", "f"), 1, tree(weights))
            for (a, b), weights in ann_msq.SPLIT_PAIRS.items()
        ]
    else:
        out.append(
            Process(
                ("psi2", "psi2", "f", "f"),
                1,
                s_wave if annihilation == "s_wave" else tree(ann_msq.PAIR_WEIGHT),
            )
        )
    if boson_channels:
        for x, y in bm.CONVERSIONS:
            psi2 = p0 if (x, y) == ("W", "W") else pm

            def msq(mass, x=x, y=y, psi2=psi2):
                return bm.closed_form(x, y, m=mass["psi1"], M=mass[psi2], g=g2)

            out.append(Process(("psi1", x, psi2, y), amp.N_BOSON, msq, mixing=True, t_leg=3))
    if top_channels:
        for x, y in (("t", "f"), ("f", "t")):
            m2, m4 = amp.PARTNERS[x][1], amp.PARTNERS[y][1]

            def msq(mass, m2=m2, m4=m4):
                return lambda s, t: amp.msq_conversion(s, t, m2, m4, mass["psi1"], mass[pm], g2)

            out.append(Process(("psi1", x, pm, y), amp.N_TOP, msq, mixing=True))
    return out


def names(procs):
    """The bath's particles for a process list, in its order: every leg, and the species psi2 (its
    states' host)."""
    legs = {leg for p in procs for leg in p.legs} | {"psi2"}
    return [name for name in NAMES if name in legs]
