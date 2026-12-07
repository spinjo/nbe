"""Boson conversions chi X <-> psi Y, the channels micrOMEGAs adds to 1910's light-fermion one: spin- and
polarisation-summed |M|^2 at theta = 1 in unitary gauge, from the generated boson_msq_closed. Charge conjugates have
the same |M|^2."""

from . import amplitudes as amp
from . import boson_msq_closed as bmc

PSI0_FAMILY = "chiW_psi0W"  # the one family landing on psi0
# family -> (incoming boson, outgoing boson) of chi X -> Y psi; psi = psi+ except in PSI0_FAMILY
FAMILIES = {
    "chiZ_psiW": ("Z", "W"),
    "chiW_psiZ": ("W", "Z"),
    "chiA_psiW": ("A", "W"),
    "chiW_psiA": ("W", "A"),
    "chih_psiW": ("h", "W"),
    "chiW_psih": ("W", "h"),
    "chiW_psi0W": ("W", "W"),
}


def _base(family):
    """(base amplitude, its V or h, crossed): a family with an incoming W is its base crossed, s <-> t."""
    x, y = FAMILIES[family]
    if family == PSI0_FAMILY:
        return "w_to_w0", None, False
    crossed = x == "W"
    b = y if crossed else x
    return ("h_to_w" if b == "h" else "v_to_w"), b, crossed


def closed_form(family, *, m, M, g):
    """(s, t) -> sum |M|^2 at theta = 1 of one family, s = (p_chi + p_x)^2, t = (p_chi - p_y)^2. One psi mass M for
    psi+ and psi0: the gauge cancellation needs the kinematics' psi mass."""
    base, b, crossed = _base(family)
    if base == "w_to_w0":
        consts = bmc.constants_w_to_w0(m, M, amp.M_W, amp.M_H, g)
    elif base == "h_to_w":
        consts = bmc.constants_h_to_w(m, M, amp.M_W, amp.M_H, g)
    else:
        cv, mv = (g * amp.SW, 0.0) if b == "A" else (g * (1 - amp.SW**2) ** 0.5, amp.M_Z)  # A: e = g s_W; Z: g c_W
        consts = bmc.constants_v_to_w(m, M, mv, amp.M_W, cv, g)
    k, kernel = amp.device_constants(consts), getattr(bmc, f"kernel_{base}")
    return (lambda s, t: kernel(t, s, k(s.device))) if crossed else (lambda s, t: kernel(s, t, k(s.device)))
