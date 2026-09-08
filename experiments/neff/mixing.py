"""Three-flavour neutrino mixing (QKEs), Sec. 5.1 of solving_boltzmann_ml-80.pdf (eqs. 98-154).

The flavour algebra alone: the PMNS/vacuum matrices, the effective Hamiltonian (eq. 100) and the
four process kernels (eqs. 121-154) for the Hermitian 3x3 flavour matrix F = R + i*I. Which state
is marched and how F is assembled from it is the scheme's business, see `experiments/neff/atao.py`.

Flavour index order is (e, mu, tau); all quantities are comoving (y = a*p_phys, a = x/mass0), so
every dimensionful constant carries its own a-power (see `Couplings`).
"""

import math

import torch

from beans.linalg import matmul_small

FLAVOURS = ("e", "mu", "tau")

# NuFIT 6.1 normal ordering at delta_CP = 0, in MeV (www.nu-fit.org node/309: the 6.0 fit,
# JHEP 12 (2024) 216, updated with JUNO arXiv:2511.14593). Only theta12 and theta13 matter at
# 1e-5 -- FPV 2008.01074 eq. 4.11 gives dN/dtheta12 = 1.2e-3/rad, dN/dtheta13 = 3.4e-3/rad.
SIN2_TH12 = 0.3088  # +0.0067 -0.0066
SIN2_TH13 = 0.02249  # +-0.00057
SIN2_TH23 = 0.470  # +0.017 -0.014, lower octant (IO best fit: 0.550)
DM2_21 = 7.537e-17  # 7.537e-5 eV^2
DM2_3L_NO = 2.521e-15  # +2.521e-3 eV^2
DM2_3L_IO = -2.500e-15  # -2.500e-3 eV^2
M_W = 80379.0
M_Z = 91187.6


def dm2_31(inverted: bool = False, dm2_21=DM2_21, dm2_3l_no=DM2_3L_NO, dm2_3l_io=DM2_3L_IO):
    """m3^2 - m1^2 from NuFIT's per-ordering Dm2_3l, which is Dm2_31 for NO and Dm2_32 for IO."""
    assert inverted in (True, False), f"inverted_ordering={inverted!r} is not a bool"
    return dm2_3l_io + dm2_21 if inverted else dm2_3l_no


DM2_31 = dm2_31()


def pmns_matrix(sin2_th12=SIN2_TH12, sin2_th13=SIN2_TH13, sin2_th23=SIN2_TH23, **tensor_kwargs):
    """Real PMNS matrix U = R23 R13 R12 at delta_CP = 0."""
    s12, s13, s23 = (math.sqrt(v) for v in (sin2_th12, sin2_th13, sin2_th23))
    c12, c13, c23 = (math.sqrt(1.0 - v) for v in (sin2_th12, sin2_th13, sin2_th23))
    r12 = torch.tensor([[c12, s12, 0.0], [-s12, c12, 0.0], [0.0, 0.0, 1.0]], **tensor_kwargs)
    r13 = torch.tensor([[c13, 0.0, s13], [0.0, 1.0, 0.0], [-s13, 0.0, c13]], **tensor_kwargs)
    r23 = torch.tensor([[1.0, 0.0, 0.0], [0.0, c23, s23], [0.0, -s23, c23]], **tensor_kwargs)
    return r23 @ r13 @ r12


def vacuum_matrix(dm2_21=DM2_21, dm2_31=DM2_31, angles=None, **tensor_kwargs):
    """U dM^2 U^dag with dM^2 = diag(0, dm2_21, dm2_31) (eq. 102: the absolute masses drop out)."""
    u = pmns_matrix(**(angles or {}), **tensor_kwargs)
    dm2 = torch.diag(u.new_tensor([0.0, dm2_21, dm2_31]))
    return u @ dm2 @ u.transpose(-1, -2)


def tilde(real: torch.Tensor, imag: torch.Tensor):
    """Fermionic tilded matrices (eq. 113, lower sign): Rt = 1 - R, It = -I.

    imag = None means identically zero, the delta_CP = 0 state where F is real; every kernel below
    carries that None through instead of running its Im half against zeros.
    """
    eye = torch.eye(3, dtype=real.dtype, device=real.device).expand_as(real)
    return eye - real, None if imag is None else -imag


def _scaled(w, m):
    """w * m, propagating an identically-zero (None) matrix."""
    return None if m is None else w * m


def anticommutator(A: torch.Tensor, B: torch.Tensor):
    return matmul_small(A, B) + matmul_small(B, A)


class Couplings:
    """Comoving oscillation couplings at scale factor a = x/mass0.

    The vacuum term carries a^2 and both thermal potentials a^-4, so H_eff scales as a^1 -- the
    same power the comoving Hubble rate carries, leaving H_eff/H a-invariant.
    """

    def __init__(self, GF, m_W=M_W, m_Z=M_Z, dm2_21=DM2_21, dm2_31=DM2_31, **angles):
        self.GF = GF
        self.m_W2 = m_W**2
        self.m_Z2 = m_Z**2
        self.dm2_21 = dm2_21
        self.dm2_31 = dm2_31
        self.angles = angles

    def vacuum(self, a: float, **tensor_kwargs):
        vac = vacuum_matrix(
            dm2_21=self.dm2_21, dm2_31=self.dm2_31, angles=self.angles, **tensor_kwargs
        )
        return a**2 * vac

    def c_w(self, a: float):
        return 4.0 * self.GF / (math.sqrt(2.0) * self.m_W2) / a**4

    def c_z(self, a: float):
        return 8.0 * math.sqrt(2.0) * self.GF / (3.0 * self.m_Z2) / a**4


def h_eff(y, vac, rho_e_plus_p_e, rho_nu, c_w, c_z, y_min):
    """H_eff(y) = vac/(2y) - c_w*y*(rho_e+P_e)*Pi_e - c_z*y*rho_nu (eq. 100), real and symmetric.

    rho_nu is the eq. 101 matrix built from the R components alone: feeding it full-F moments would
    silently generate the [i*H_I, .] terms the theory does not have; at delta_CP != 0 the full
    Hermitian moment is the CP-symmetric rho + rhobar, with Fbar = F^T. Callers pass its traceless
    part, since any multiple of the identity drops out of the commutator.
    """
    y = y.clamp(min=y_min)
    pi_e = torch.diag(vac.new_tensor([1.0, 0.0, 0.0]))
    matter = (c_w * rho_e_plus_p_e.to(dtype=vac.dtype, device=vac.device))[..., None, None]
    return (0.5 / y)[..., None, None] * vac - y[..., None, None] * (matter * pi_e + c_z * rho_nu)


def _jacobi(m11, m12, m22):
    """(c, sn, t) of the Jacobi rotation diagonalising [[m11, m12], [m12, m22]].

    The |theta| <= pi/4 branch, so an already-diagonal block gives exactly the identity rather than
    a signed permutation.
    """
    flat = m12 == 0
    tau = (m22 - m11) / torch.where(flat, torch.ones_like(m12), 2.0 * m12)
    sgn = torch.where(tau < 0, -torch.ones_like(tau), torch.ones_like(tau))
    t = torch.where(flat, torch.zeros_like(tau), sgn / (tau.abs() + (1.0 + tau * tau).sqrt()))
    c = 1.0 / (1.0 + t * t).sqrt()
    return c, t * c, t


def arrowhead_reduction(vac: torch.Tensor):
    """(R, head, z, s) writing 2y*H_eff = vac - sigma*Pi_e as an arrowhead in one fixed frame:

        R^T (2y H_eff) R = [[head - sigma, z1, z2], [z1, s1, 0], [z2, 0, s2]] ,   s1 <= s2

    all four constant over the batch, for `beans.linalg.arrowhead_eigh` to solve in closed form --
    no `eigh`, no per-matrix workspace. One Jacobi rotation of the mu-tau block does it, since that
    plane commutes with Pi_e and the whole (x, y) dependence sits in sigma = 2 y^2 c_w (rho_e+P_e).
    """
    c, sn, _ = _jacobi(vac[1, 1], vac[1, 2], vac[2, 2])
    R = torch.eye(3, dtype=vac.dtype, device=vac.device)
    R[1, 1], R[1, 2], R[2, 1], R[2, 2] = c, sn, -sn, c
    arrow = R.mT @ vac @ R
    s = torch.stack([arrow[1, 1], arrow[2, 2]])
    z = torch.stack([arrow[0, 1], arrow[0, 2]])
    swap = s[0] > s[1]  # the poles must ascend for the secular interlacing to hold
    kept = vac.new_tensor([0, 1, 2], dtype=torch.long)
    order = torch.where(swap, vac.new_tensor([0, 2, 1], dtype=torch.long), kept)
    z, s = torch.where(swap, z.flip(0), z), torch.where(swap, s.flip(0), s)
    return R[:, order], arrow[0, 0], z, s


def matter_arrowhead(head, z, poles, b, s):
    """The arrowhead of 2y H_eff = vac - s*B per y, for a general symmetric B and s = 2 y^2.

    `head`, `z`, `poles` are `arrowhead_reduction`'s constants and `b` is R^T B R, broadcasting
    against `s`. Returns (head, z, poles, ja, jb): the arrowhead pieces at each y, plus the two
    mu-tau columns of the extra rotation J in sorted-pole order, so the full frame is R J W with W
    from `beans.linalg.arrowhead_eigh(head, z, poles)`. One rotation suffices because B's only
    shape-breaking entry is its mu-tau off-diagonal, killed by an angle depending on y through s.
    """
    b00, b01, b02 = b[..., 0, 0], b[..., 0, 1], b[..., 0, 2]
    b11, b12, b22 = b[..., 1, 1], b[..., 1, 2], b[..., 2, 2]
    z1, z2 = z[0] - s * b01, z[1] - s * b02
    a11, a12, a22 = poles[0] - s * b11, -s * b12, poles[1] - s * b22
    c, sn, t = _jacobi(a11, a12, a22)
    p1, p2 = a11 - t * a12, a22 + t * a12
    zz1, zz2 = c * z1 - sn * z2, sn * z1 + c * z2
    swap = p1 > p2  # the poles must ascend for the secular interlacing to hold
    return (
        head - s * b00,
        torch.stack([torch.where(swap, zz2, zz1), torch.where(swap, zz1, zz2)], dim=-1),
        torch.stack([torch.where(swap, p2, p1), torch.where(swap, p1, p2)], dim=-1),
        torch.stack([torch.where(swap, sn, c), torch.where(swap, c, -sn)], dim=-1),
        torch.stack([torch.where(swap, c, sn), torch.where(swap, -sn, c)], dim=-1),
    )


# The Wilson coefficients of the Fermi EFT, per flavour, in g units (HT's c/(2 sqrt2 G_F) with
# 2 sqrt2 G_F = 3.2991e-5 GeV^-2). g_L^e carries the CC piece, i.e. g_L^e = 1 + g_L^NC at tree
# level, so these are the L_alpha of eqs. 109/110 directly.
#
#   ht_me    Hill-Tomalak 1911.01493 Table 4 at mu = m_e, the muon integrated out and the
#            coefficients run down to m_e. The default.
#   ht_mmu   the same table at mu = m_mu, before the electron-loop running of the vector coupling.
#            The ht_me spread is the LO scheme ambiguity.
#   b21      Bennett et al. 2012.02726 Table 1, the PDG SM one-loop nu_mu-e couplings; identical
#            to `gv_ga` at gV = -0.040, gA = -0.506.
#   fpv_tree Froustey-Pitrou-Volpe 2008.01074 App. B, tree level at sin^2 th_W = 0.231.
COUPLING_SCHEMES = {
    #            g_L (e, mu, tau)            g_R (e, mu, tau)
    "ht_me": ((0.7234, -0.2724, -0.2703), (0.2296, 0.2337, 0.2359)),
    "ht_mmu": ((0.7274, -0.2726, -0.2704), (0.2336, 0.2336, 0.2358)),
    "b21": ((0.727, -0.273, -0.273), (0.233, 0.233, 0.233)),
    "fpv_tree": ((0.731, -0.269, -0.269), (0.231, 0.231, 0.231)),
}

# Hill-Tomalak's quoted uncertainty, 0.0029e-5 GeV^-2 on every coefficient, divided by 2 sqrt2 G_F.
# It is a hadronic gamma-Z input, i.e. one common shift of sin^2 th_W(0), so all six coefficients
# move together and by the same amount -- hence the single scalar `shift` below, in absolute units
# of sin^2 th_W(0). The budget carries 2e-4 and quotes this one (NEFF_BUDGET.md §2.5).
HT_HADRONIC_SIGMA = 8.79e-4


class WeakCouplings:
    """Flavour-diagonal G_L = diag(g_L), G_R = diag(g_R) of the nu-e vertex (eqs. 109/110)."""

    def __init__(self, g_l, g_r):
        self.g_l = tuple(float(v) for v in g_l)
        self.g_r = tuple(float(v) for v in g_r)
        assert len(self.g_l) == len(self.g_r) == len(FLAVOURS)
        self._cache = {}

    @classmethod
    def from_scheme(cls, scheme: str, shift: float = 0.0):
        """A `COUPLING_SCHEMES` row, every coefficient moved by `shift` (= delta sin^2 th_W(0))."""
        assert scheme in COUPLING_SCHEMES, f"scheme={scheme!r} not in {tuple(COUPLING_SCHEMES)}"
        g_l, g_r = COUPLING_SCHEMES[scheme]
        d = float(shift)
        return cls([v + d for v in g_l], [v + d for v in g_r])

    @classmethod
    def from_gv_ga(cls, gV, gA):
        """One effective NC pair for every flavour, g_L = (gV + gA)/2, g_R = (gV - gA)/2, plus
        the CC +1 on nu_e. Reproduces `b21` exactly at (-0.040, -0.506)."""
        g_l, g_r = 0.5 * (gV + gA), 0.5 * (gV - gA)
        return cls([g_l + 1.0, g_l, g_l], [g_r] * len(FLAVOURS))

    def matrices(self, dtype=None, device=None):
        """(L_a L_b, R_a R_b, L_a R_b + R_a L_b), each (3, 3): all the W maps need of the vertex.

        Cached per (dtype, device) -- a `torch.tensor([...])` inside a kernel is a blocking
        host->device copy on every draw.
        """
        key = (dtype, device)
        if key not in self._cache:
            L = torch.tensor(self.g_l, dtype=dtype, device=device)
            R = torch.tensor(self.g_r, dtype=dtype, device=device)
            self._cache[key] = (
                L[:, None] * L[None, :],
                R[:, None] * R[None, :],
                L[:, None] * R[None, :] + R[:, None] * L[None, :],
            )
        return self._cache[key]

    def __repr__(self):
        gl = ", ".join(f"{v:.4f}" for v in self.g_l)
        gr = ", ".join(f"{v:.4f}" for v in self.g_r)
        return f"WeakCouplings(g_L=({gl}), g_R=({gr}))"


def w_nu_electron(s, t, u, me2, gf2, couplings: WeakCouplings):
    """Elementwise W-map weight W[Y]_ab = w_ab * Y_ab for nu_alpha e^-/e^+ elastic, merged.

    Merging 5.1.1 (eq. 123) and 5.1.2 (eq. 130) is exact: with no lepton asymmetry the two
    processes share the Mandelstams and their W maps differ only by G_L <-> G_R, so they add.
    `me2` and `gf2` are the comoving scalars at this control point.
    """
    ll, rr, lr = couplings.matrices(dtype=s.dtype, device=s.device)
    sq = ((s - me2) ** 2 + (u - me2) ** 2)[..., None, None]
    cross = (me2 * t)[..., None, None]
    return 32.0 * gf2 * ((ll + rr) * sq + 2.0 * lr * cross)


def w_nu_annihilation(s, t, u, me2, gf2, couplings: WeakCouplings):
    """Elementwise W-map weight for nu_alpha nubar_beta -> e^- e^+ (eq. 138)."""
    ll, rr, lr = couplings.matrices(dtype=s.dtype, device=s.device)
    return (
        32.0
        * gf2
        * (
            ll * ((u - me2) ** 2)[..., None, None]
            + rr * ((t - me2) ** 2)[..., None, None]
            + lr * (me2 * s)[..., None, None]
        )
    )


def _trace_map(Y):
    """T[Y] = Y + Tr[Y]*1 (eqs. 145/152)."""
    eye = torch.eye(3, dtype=Y.dtype, device=Y.device)
    tr = Y.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None]
    return Y + tr * eye


def kernels_nu_electron(R3, I3, f2, f4, w):
    """Merged nu_alpha e^pm elastic (5.1.1 + 5.1.2), eqs. 124/125 with the eq. 123+130 W map."""
    R3t, I3t = tilde(R3, I3)
    gain = ((1.0 - f2) * f4)[..., None, None] * w
    loss = (f2 * (1.0 - f4))[..., None, None] * w
    return gain * R3, _scaled(gain, I3), loss * R3t, _scaled(loss, I3t)


def kernels_nu_annihilation(R2, I2, f3, f4, w):
    """nu nubar -> e^- e^+ (5.1.3), eqs. 139/140; the leg-2 transpose is folded via R^T = R,
    I^T = -I, so the printed Itilde entries appear with an explicit minus."""
    R2t, I2t = tilde(R2, I2)
    gain = (f3 * f4)[..., None, None] * w
    loss = ((1.0 - f3) * (1.0 - f4))[..., None, None] * w
    return gain * R2t, _scaled(-gain, I2t), loss * R2, _scaled(-loss, I2)


def _nu_nu_kernels(kernel, R2, I2, R3, I3, R4, I4, pref):
    """(Re[K_G], Im[K_G], Re[K_L], Im[K_L]): gain tildes leg 2, loss tildes legs 3 and 4."""
    R2t, I2t = tilde(R2, I2)
    R3t, I3t = tilde(R3, I3)
    R4t, I4t = tilde(R4, I4)
    return (
        *kernel(R2t, I2t, R3, I3, R4, I4, pref),
        *kernel(R2, I2, R3t, I3t, R4t, I4t, pref),
    )


def _self_kernel(R2s, I2s, R3s, I3s, R4s, I4s, pref):
    # 8 G_F^2 s^2 (F3 T[F2 F4] + F4 T[F2 F3]) split by eqs. 146/147
    p = pref[..., None, None]
    if I2s is None:  # real state: a_im and b_im vanish, and with them the whole Im half
        a_re, b_re = _trace_map(matmul_small(R2s, R4s)), _trace_map(matmul_small(R2s, R3s))
        return p * (matmul_small(R3s, a_re) + matmul_small(R4s, b_re)), None
    a_re = _trace_map(R2s @ R4s - I2s @ I4s)
    a_im = _trace_map(I2s @ R4s + R2s @ I4s)
    b_re = _trace_map(R2s @ R3s - I2s @ I3s)
    b_im = _trace_map(I2s @ R3s + R2s @ I3s)
    re = p * (R3s @ a_re + R4s @ b_re - I3s @ a_im - I4s @ b_im)
    im = p * (I3s @ a_re + I4s @ b_re + R3s @ a_im + R4s @ b_im)
    return re, im


def kernels_nu_self(R2, I2, R3, I3, R4, I4, pref):
    """nu nu -> nu nu (5.1.4), pref = 8 G_F^2 s^2; symmetry factor S = 1/2 lives in multiplicity."""
    return _nu_nu_kernels(_self_kernel, R2, I2, R3, I3, R4, I4, pref)


def _pair_kernel(R2s, I2s, R3s, I3s, R4s, I4s, pref):
    # 8 G_F^2 u^2 (T[F2^T F4^T] F3 + T[F3 F4^T] F2^T) split by eqs. 153/154; legs 2 and 4 are the
    # antineutrinos, whose transposes are folded via R^T = R, I^T = -I
    p = pref[..., None, None]
    if I2s is None:  # real state: a_im and b_im vanish, and with them the whole Im half
        a_re, b_re = _trace_map(matmul_small(R2s, R4s)), _trace_map(matmul_small(R3s, R4s))
        return p * (matmul_small(a_re, R3s) + matmul_small(b_re, R2s)), None
    a_re = _trace_map(R2s @ R4s - I2s @ I4s)
    a_im = -_trace_map(R2s @ I4s + I2s @ R4s)
    b_re = _trace_map(R3s @ R4s + I3s @ I4s)
    b_im = _trace_map(I3s @ R4s - R3s @ I4s)
    re = p * (a_re @ R3s - a_im @ I3s + b_re @ R2s + b_im @ I2s)
    im = p * (a_re @ I3s + a_im @ R3s - b_re @ I2s + b_im @ R2s)
    return re, im


def kernels_nu_pair(R2, I2, R3, I3, R4, I4, pref):
    """nu nubar -> nu nubar (5.1.5), pref = 8 G_F^2 u^2; symmetry factor S = 1."""
    return _nu_nu_kernels(_pair_kernel, R2, I2, R3, I3, R4, I4, pref)


def collision_gain_loss(re_kg, im_kg, re_kl, im_kl, R1, I1):
    """Re/Im of 1/2 {K_G, Ftilde_1} and of 1/2 {K_L, F_1}, as (re_g, im_g, re_l, im_l).

    A matrix state has no scalar gain and loss, but these two anticommutators are the gain and loss
    rates of the observed diagonal, and their difference is the collision integrand.
    """
    R1t, I1t = tilde(R1, I1)
    if im_kg is None:  # real state: nothing to subtract, and the Im half vanishes
        return 0.5 * anticommutator(re_kg, R1t), None, 0.5 * anticommutator(re_kl, R1), None
    return (
        0.5 * (anticommutator(re_kg, R1t) - anticommutator(im_kg, I1t)),
        0.5 * (anticommutator(re_kg, I1t) + anticommutator(im_kg, R1t)),
        0.5 * (anticommutator(re_kl, R1) - anticommutator(im_kl, I1)),
        0.5 * (anticommutator(re_kl, I1) + anticommutator(im_kl, R1)),
    )


def collision_re_im(re_kg, im_kg, re_kl, im_kl, R1, I1):
    """Re/Im of the collision integrand (eqs. 116/117), without 1/(2E1) and S^(p)."""
    re_g, im_g, re_l, im_l = collision_gain_loss(re_kg, im_kg, re_kl, im_kl, R1, I1)
    return re_g - re_l, None if im_g is None else im_g - im_l
