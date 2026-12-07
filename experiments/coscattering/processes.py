"""The processes of a setup, listed once for the bath (bath.py) and the surface locator's rates (rates.py). Legs by
name: chi, psi or its states psi_0 and psi_pm, and the SM partners of amplitudes.PARTNERS."""

import math
from collections.abc import Callable
from typing import NamedTuple

from . import amplitudes as amp
from . import ann_msq
from . import boson_msq as bm

DARK = ("chi", "psi")  # the marched species
STATE_OF = {"psi_0": "psi", "psi_pm": "psi"}  # a leg's species: a split psi's states
NAMES = (*DARK, *STATE_OF, *amp.PARTNERS)  # the bath's order


def species_of(leg):
    return STATE_OF.get(leg, leg)


class Process(NamedTuple):
    """a b -> c d by leg name. msq(mass) -> (s, t) -> |M|^2 summed over all states, t = (p_a - p_c)^2 or with t_leg 3
    (p_a - p_d)^2, GeV; mixing: |M|^2 is at theta = 1 and scales with theta^2."""

    legs: tuple
    multiplicity: int
    msq: Callable
    mixing: bool = False
    t_leg: int = 2


def processes(*, g2, boson_channels, top_channels, annihilation, psi_split):
    """The setup's processes: the light conversion chi f -> psi f', psi psi -> f f (massless f standing in for every SM
    final state, only sigma(s) enters), and optionally the boson and top conversions."""
    assert annihilation in ("s_wave", "tree"), f"model.annihilation {annihilation}"
    assert not psi_split or annihilation == "tree", "model.psi_split needs model.annihilation tree"
    p0, pm = ("psi_0", "psi_pm") if psi_split else ("psi", "psi")

    def light(a, c):
        return lambda mass: lambda s, t: amp.msq_conversion(s, t, mass[a], mass[c], g2)

    def tree(weights):
        def msq(mass):
            channels = ann_msq.channels(mass[p0], g2)
            return lambda s, t: ann_msq.msq_total(channels, s, mass[p0], weights)

        return msq

    def s_wave(mass):
        M = mass["psi"]
        return lambda s, t: 16 * math.pi * amp.G_PSI**2 * amp.sigma_v(M, g2) * (s - 2 * M * M)

    out = [Process(("chi", "f", pm, "f"), amp.N_CHANNELS, light("chi", pm), mixing=True)]
    if psi_split:
        out += [Process((a, b, "f", "f"), 1, tree(weights)) for (a, b), weights in ann_msq.SPLIT_PAIRS.items()]
    else:
        out.append(Process(("psi", "psi", "f", "f"), 1, s_wave if annihilation == "s_wave" else tree(ann_msq.PAIR_WEIGHT)))
    if boson_channels:
        for family, (x, y) in bm.FAMILIES.items():
            psi = p0 if family == bm.PSI0_FAMILY else pm
            msq = lambda mass, family=family, psi=psi: bm.closed_form(family, m=mass["chi"], M=mass[psi], g=g2)  # noqa: E731
            out.append(Process(("chi", x, psi, y), amp.N_BOSON, msq, mixing=True, t_leg=3))
    if top_channels:
        for x, y in (("t", "f"), ("f", "t")):
            m2, m4 = amp.PARTNERS[x][1], amp.PARTNERS[y][1]
            msq = lambda mass, m2=m2, m4=m4: lambda s, t: amp.msq_conversion_massive(s, t, m2, m4, mass["chi"], mass[pm], g2)  # noqa: E731
            out.append(Process(("chi", x, pm, y), amp.N_TOP, msq, mixing=True))
    return out


def names(procs):
    """The bath's particles for a process list, in its order: every leg, and the species psi (its states' host)."""
    legs = {leg for p in procs for leg in p.legs} | {"psi"}
    return [name for name in NAMES if name in legs]
