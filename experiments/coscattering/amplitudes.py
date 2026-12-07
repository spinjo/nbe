"""Singlet-triplet coscattering of 1910.01549: SM inputs, the psi states, the W-exchange conversion chi f -> psi+ f' and
the s-wave triplet annihilation. Masses and invariants in GeV; floats or tensors."""

import math

import torch

# micrOMEGAs' SM inputs; m_Z = m_W / c_W at tree level, which the Z channels' gauge cancellations need
M_W = 80.38  # GeV
SW = 0.474
M_H = 125.0
M_T = 172.5  # top pole mass
M_Z = M_W / math.sqrt(1 - SW * SW)
# SM partners at the bath T: name -> (statistics, GeV, states per charge and colour state)
PARTNERS = {
    "f": ("fermi", 0.0, 2),
    "W": ("bose", M_W, 3),
    "Z": ("bose", M_Z, 3),
    "h": ("bose", M_H, 1),
    "A": ("bose", 0.0, 2),
    "t": ("fermi", M_T, 2),
}
N_CHANNELS = 36  # light conversions: psi+ with l+, nu (3 each), u, dbar, c, sbar (3 colours each), plus charge conjugates
N_BOSON = 2  # boson conversions: the charge conjugate
N_TOP = 6  # top / bottom conversions: 3 colours x the charge conjugate
DARK_STATISTICS = "fermi"  # chi and psi: Majorana fermions
G_CHI, G_PSI = 2, 6
G_PSI0, G_PSI_PM = 2, 4  # psi0, psi+- of a split psi
OMEGA_COEFF = 2.7633e10  # Omega h^2 = OMEGA_COEFF (m / 100 GeV) Y


def psi_splitting(M):
    """m_psi+- - m_psi0 at the triplet mass M: micrOMEGAs' fit of the two-loop splitting (1212.5989)."""
    lm = M.log() if torch.is_tensor(M) else math.log(M)
    return (-412.2 + 304.7 * lm - 60.71 * lm**2 + 5.40 * lm**3 - 0.181 * lm**4) / 1000


def psi_species(M, psi_split):
    """name -> (mass, dofs) of psi's states: psi itself, or under psi_split psi_0 and the heavier psi_pm."""
    if not psi_split:
        return {"psi": (M, G_PSI)}
    return {"psi_0": (M, G_PSI0), "psi_pm": (M + psi_splitting(M), G_PSI_PM)}


def momentum_cm(s, ma, mb):
    """Centre-of-mass |p| of a two-body state at s, 0 below threshold."""
    return ((s - (ma + mb) ** 2) * (s - (ma - mb) ** 2)).clip(min=0) ** 0.5 / (2 * s**0.5)


def msq_conversion(s, t, m, M, g2):
    """Spin-summed |M|^2 of chi(p1) f(p2) -> psi+(p3) f'(p4) at theta = 1, massless f, f', t = (p1 - p3)^2:
    8 g2^4 [(p1.p2)(p3.p4) + (p1.p4)(p2.p3) - m M (p2.p4)] / (t - m_W^2)^2."""
    u = m * m + M * M - s - t
    bracket = (s - m * m) * (s - M * M) / 4 + (m * m - u) * (M * M - u) / 4 + m * M * t / 2
    return 8 * g2**4 * bracket / (t - M_W * M_W) ** 2


def msq_conversion_massive(s, t, m2, m4, m, M, g2):
    """msq_conversion with massive quarks q(p2), q'(p4), unitary-gauge W: (g2^4 / 2) [L.Q - 2 (Lq).(Qq) / m_W^2 +
    (qLq)(qQq) / m_W^4] / (t - m_W^2)^2, L = Tr[(p3 + M) g (p1 + m) g], Q = Tr[p4 g p2 g P_L], q = p1 - p3."""
    mw = M_W
    u = m * m + m2 * m2 + M * M + m4 * m4 - s - t
    d12, d34 = (s - m * m - m2 * m2) / 2, (s - M * M - m4 * m4) / 2
    d13, d24 = (m * m + M * M - t) / 2, (m2 * m2 + m4 * m4 - t) / 2
    d14, d23 = (m * m + m4 * m4 - u) / 2, (m2 * m2 + M * M - u) / 2
    lq = 16 * (d12 * d34 + d14 * d23 - m * M * d24)
    # q = p1 - p3 = p4 - p2 dotted into each leg
    q1, q3, q2, q4 = m * m - d13, d13 - M * M, d24 - m2 * m2, m4 * m4 - d24
    c3, c1, cl = 4 * q1, 4 * q3, -4 * (d13 - m * M)  # (Lq)^mu = c3 p3 + c1 p1 + cl q
    b4, b2, bq = 2 * q2, 2 * q4, -2 * d24  # (Qq)^mu = b4 p4 + b2 p2 + bq q
    dot = {(3, 4): d34, (3, 2): d23, (3, 0): q3, (1, 4): d14, (1, 2): d12, (1, 0): q1, (0, 4): q4, (0, 2): q2, (0, 0): t}
    lqqq = sum(ca * cb * dot[(i, j)] for ca, i in ((c3, 3), (c1, 1), (cl, 0)) for cb, j in ((b4, 4), (b2, 2), (bq, 0)))
    qlq, qqq = 4 * (2 * q1 * q3 - t * (d13 - m * M)), 2 * (2 * q2 * q4 - t * d24)
    return g2**4 / 2 * (lq - 2 * lqqq / mw**2 + qlq * qqq / mw**4) / (t - mw * mw) ** 2


def sigma_v(M, g2):
    """Tree-level s-wave sigma v of the triplet for dn/dt = -sigma v (n^2 - n_eq^2) of the total density:
    hep-ph/0512090 Eq. (13) times the 1/2 its own Table 1 needs in this equation."""
    return 37 * g2**4 / (192 * math.pi * M * M)


def device_constants(consts):
    """device -> a closed form's constants as one fp64 tensor, moved once per device (torch.compile would guard on
    Python floats). A (B, 1) mass per row gives (n, B, 1) constants."""
    rows = [c for c in consts if torch.is_tensor(c)]
    if rows:
        k = torch.stack(torch.broadcast_tensors(*(torch.as_tensor(c, dtype=rows[0].dtype, device=rows[0].device) for c in consts)))
        return lambda device: k
    k_cpu, k_on = torch.tensor(consts, dtype=torch.float64), {}

    def get(device):
        kd = k_on.get(device)
        if kd is None:
            kd = k_on[device] = k_cpu.to(device)
        return kd

    return get
