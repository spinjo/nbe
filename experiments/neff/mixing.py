"""Three-flavour QKE algebra, Sec. 5.1 of solving_boltzmann_ml-80.pdf (eqs. 98-154).

F is the real symmetric 3x3 flavour matrix (e, mu, tau) at delta_CP = 0; everything is comoving
(y = a*p_phys, a = x/mass0), so each dimensionful constant carries its own a-power.
"""

import math

import torch

from beans.kinematics import matmul_small

FLAVOURS = ("e", "mu", "tau")
N_FLAVOURS = len(FLAVOURS)

# NuFIT 6.1 normal ordering at delta_CP = 0, in MeV (www.nu-fit.org node/309: the 6.0 fit,
# JHEP 12 (2024) 216, updated with JUNO arXiv:2511.14593).
SIN2_TH12 = 0.3088
SIN2_TH13 = 0.02249
SIN2_TH23 = 0.470  # lower octant
DM2_21 = 7.537e-17  # 7.537e-5 eV^2
DM2_3L_NO = 2.521e-15  # +2.521e-3 eV^2
DM2_3L_IO = -2.500e-15  # -2.500e-3 eV^2
M_W = 80379.0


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


def tilde(F: torch.Tensor):
    """Fermionic tilded matrix 1 - F (eq. 113, lower sign)."""
    return torch.eye(N_FLAVOURS, dtype=F.dtype, device=F.device).expand_as(F) - F


class Couplings:
    """Comoving oscillation couplings at a = x/mass0: vacuum ~ a^2, thermal ~ a^-4, H_eff ~ a."""

    def __init__(self, GF, dm2_21=DM2_21, dm2_31=DM2_31, **angles):
        self.GF = GF
        self.dm2_21 = dm2_21
        self.dm2_31 = dm2_31
        self.angles = angles

    def vacuum(self, a: float, **tensor_kwargs):
        vac = vacuum_matrix(
            dm2_21=self.dm2_21, dm2_31=self.dm2_31, angles=self.angles, **tensor_kwargs
        )
        return a**2 * vac

    def c_w(self, a: float):
        return 4.0 * self.GF / (math.sqrt(2.0) * M_W**2) / a**4


def h_eff(y, vac, rho_e_plus_p_e, c_w, y_min):
    """H_eff(y) = vac/(2y) - c_w*y*(rho_e+P_e)*Pi_e (eq. 100), real and symmetric.

    The nu self-potential is dropped as in FPV 2008.01074 §4.1 (~identity at zero asymmetry).
    """
    y = y.clamp(min=y_min)
    pi_e = torch.diag(vac.new_tensor([1.0, 0.0, 0.0]))
    matter = (c_w * rho_e_plus_p_e.to(dtype=vac.dtype, device=vac.device))[..., None, None]
    return (0.5 / y)[..., None, None] * vac - y[..., None, None] * (matter * pi_e)


# nu-e vertex per flavour (eqs. 109/110), Bennett 2012.02726 Table 1 in eq. A.7's structure;
# g_L^e carries the CC piece
G_L = (0.727, -0.273, -0.273)
G_R = (0.233, 0.233, 0.233)


class WeakCouplings:
    """Flavour-diagonal G_L = diag(g_L), G_R = diag(g_R) of the nu-e vertex (eqs. 109/110)."""

    def __init__(self, g_l, g_r):
        self.g_l = tuple(float(v) for v in g_l)
        self.g_r = tuple(float(v) for v in g_r)
        assert len(self.g_l) == len(self.g_r) == N_FLAVOURS
        self._cache = {}

    def bilinears(self, flavours):
        """(L_aL_a, R_aR_a, L_aR_a + R_aL_a) of a species bundling `flavours` behind one f."""
        idx = tuple(flavours)
        assert idx and all(0 <= a < N_FLAVOURS for a in idx), f"flavours={flavours!r}"
        a = idx[0]
        assert all(self.g_l[b] == self.g_l[a] and self.g_r[b] == self.g_r[a] for b in idx), (
            f"flavours={flavours!r} do not share a vertex, so one shared f cannot carry them"
        )
        return (self.g_l[a] ** 2, self.g_r[a] ** 2, 2.0 * self.g_l[a] * self.g_r[a])

    def matrices(self, dtype=None, device=None):
        """(L_a L_b, R_a R_b, L_a R_b + R_a L_b), each (3, 3).

        Cached per (dtype, device): a torch.tensor inside a kernel is a blocking host->device copy.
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


WEAK = WeakCouplings(G_L, G_R)


def nu_electron_weight(s, t, u, me2, gf2, ll, rr, lr):
    """nu_alpha e^-/e^+ -> nu_alpha e^-/e^+ elastic, both targets summed.

    Merging 5.1.1 and 5.1.2 is exact at zero lepton asymmetry: the maps differ by G_L <-> G_R.
    """
    return 32.0 * gf2 * ((ll + rr) * ((s - me2) ** 2 + (u - me2) ** 2) + 2.0 * lr * (me2 * t))


def nu_annihilation_weight(s, t, u, me2, gf2, ll, rr, lr):
    """nu_alpha nubar_beta -> e^- e^+ (eq. 138), the s/u crossing of `nu_electron_weight`."""
    return 32.0 * gf2 * (ll * (u - me2) ** 2 + rr * (t - me2) ** 2 + lr * (me2 * s))


def flavour_map(weight, s, t, u, me2, gf2, weak: WeakCouplings):
    """(..., 3, 3) w_ab of the elementwise W map W[Y]_ab = w_ab * Y_ab."""
    ll, rr, lr = weak.matrices(dtype=s.dtype, device=s.device)
    s, t, u, me2 = (v[..., None, None] if torch.is_tensor(v) else v for v in (s, t, u, me2))
    return weight(s, t, u, me2, gf2, ll, rr, lr)


def _trace_map(Y):
    """T[Y] = Y + Tr[Y]*1 (eqs. 145/152)."""
    eye = torch.eye(N_FLAVOURS, dtype=Y.dtype, device=Y.device)
    tr = Y.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None]
    return Y + tr * eye


@torch.compile
def kernels_nu_electron(F3, f2, f4, w):
    """(K_G, K_L) of the merged nu_alpha e^pm elastic (5.1.1 + 5.1.2), eqs. 124/125."""
    gain = ((1.0 - f2) * f4)[..., None, None] * w
    loss = (f2 * (1.0 - f4))[..., None, None] * w
    return gain * F3, loss * tilde(F3)


@torch.compile
def kernels_nu_annihilation(F2, f3, f4, w):
    """(K_G, K_L) of nu nubar -> e^- e^+ (5.1.3), eqs. 139/140; the leg-2 transpose is F2^T = F2."""
    gain = (f3 * f4)[..., None, None] * w
    loss = ((1.0 - f3) * (1.0 - f4))[..., None, None] * w
    return gain * tilde(F2), loss * F2


def _self_kernel(F2, F3, F4, pref):
    # 8 G_F^2 s^2 (F3 T[F2 F4] + F4 T[F2 F3]), eqs. 146/147
    a, b = _trace_map(matmul_small(F2, F4)), _trace_map(matmul_small(F2, F3))
    return pref[..., None, None] * (matmul_small(F3, a) + matmul_small(F4, b))


def _pair_kernel(F2, F3, F4, pref):
    # 8 G_F^2 u^2 (T[F2^T F4^T] F3 + T[F3 F4^T] F2^T), eqs. 153/154; the antineutrino legs 2 and 4
    # enter transposed, which is the identity on a symmetric F
    a, b = _trace_map(matmul_small(F2, F4)), _trace_map(matmul_small(F3, F4))
    return pref[..., None, None] * (matmul_small(a, F3) + matmul_small(b, F2))


def _nu_nu_kernels(kernel, F2, F3, F4, pref):
    """(K_G, K_L): gain tildes leg 2, loss tildes legs 3 and 4."""
    return kernel(tilde(F2), F3, F4, pref), kernel(F2, tilde(F3), tilde(F4), pref)


@torch.compile
def kernels_nu_self(F2, F3, F4, pref):
    """nu nu -> nu nu (5.1.4), pref = 8 G_F^2 s^2; symmetry factor S = 1/2 lives in multiplicity."""
    return _nu_nu_kernels(_self_kernel, F2, F3, F4, pref)


@torch.compile
def kernels_nu_pair(F2, F3, F4, pref):
    """nu nubar -> nu nubar (5.1.5), pref = 8 G_F^2 u^2; symmetry factor S = 1."""
    return _nu_nu_kernels(_pair_kernel, F2, F3, F4, pref)


def collision_gain_loss(k_g, k_l, F1):
    """(1/2 {K_G, Ftilde_1}, 1/2 {K_L, F_1}); gain - loss is eqs. 116/117 without 1/(2E1), S^(p)."""
    F1t = tilde(F1)
    gain = matmul_small(k_g, F1t) + matmul_small(F1t, k_g)
    loss = matmul_small(k_l, F1) + matmul_small(F1, k_l)
    return 0.5 * gain, 0.5 * loss
