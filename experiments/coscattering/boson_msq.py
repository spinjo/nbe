"""Boson conversions psi1 X <-> psi2 Y, the channels micrOMEGAs adds to 1910's light-fermion one:
spin- and polarisation-summed |M|^2 at theta = 1 in unitary gauge, from the generated
boson_msq_closed. Charge conjugates have the same |M|^2."""

from . import amplitudes as amp
from . import boson_msq_closed as bmc

# (X, Y) of psi1 X -> Y psi2; psi2 = psi2+ except for W W, which lands on psi2_0
CONVERSIONS = (("Z", "W"), ("W", "Z"), ("A", "W"), ("W", "A"), ("h", "W"), ("W", "h"), ("W", "W"))


def closed_form(x, y, *, m, M, g):
    """(s, t) -> sum |M|^2 at theta = 1 of psi1 X -> Y psi2, s = (p_psi1 + p_x)^2,
    t = (p_psi1 - p_y)^2. One psi2 mass M for psi2+ and psi2_0: the gauge cancellation needs the
    kinematics' psi2 mass. An incoming W crosses its base, s <-> t."""
    crossed = x == "W" and y != "W"
    b = y if crossed else x
    if (x, y) == ("W", "W"):
        base, consts = "w_to_w0", bmc.constants_w_to_w0(m, M, amp.M_W, amp.M_H, g)
    elif b == "h":
        base, consts = "h_to_w", bmc.constants_h_to_w(m, M, amp.M_W, amp.M_H, g)
    else:
        cv, mv = (
            (g * amp.SW, 0.0) if b == "A" else (g * (1 - amp.SW**2) ** 0.5, amp.M_Z)
        )  # A: e = g s_W; Z: g c_W
        base, consts = "v_to_w", bmc.constants_v_to_w(m, M, mv, amp.M_W, cv, g)
    k, kernel = amp.device_constants(consts), getattr(bmc, f"kernel_{base}")
    return (
        (lambda s, t: kernel(t, s, k(s.device)))
        if crossed
        else (lambda s, t: kernel(s, t, k(s.device)))
    )
