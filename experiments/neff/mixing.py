"""Three-flavour neutrino mixing (QKEs), Sec. 5.1 of solving_boltzmann_ml-80.pdf (eqs. 98-154).

The state is the Hermitian 3x3 flavour matrix F = R + i*I. Only its THREE DIAGONALS are marched
(as ordinary species); the six off-diagonals are derived, slaved to the analytic quasi-static
attractor of the damped oscillation balance (NEFF_MIXING_PLAN.md V6). This module owns the flavour
algebra: the component layout, the PMNS/vacuum matrices, the effective Hamiltonian (eq. 100), the
oscillation term with its exact relaxation matrix Omega (eqs. 114/115), the four process kernels
(eqs. 121-154), and the adiabatic closure that replaces the marched off-diagonals.

Flavour index order is (e, mu, tau); all quantities are COMOVING (y = a*p_phys, a = x/mass0), so
every dimensionful constant carries its own a-power (see `Couplings`).
"""

import math

import torch

from beans.bath import CollisionTerm
from beans.kinematics import minkowski_inner

# --- component layout (eq. 111) ------------------------------------------------------------------

FLAVOURS = ("e", "mu", "tau")
# (alpha, beta, part): R is symmetric, I antisymmetric with zero diagonal (eq. 112)
COMPONENTS = (
    (0, 0, "R"),
    (1, 1, "R"),
    (2, 2, "R"),
    (0, 1, "R"),
    (0, 2, "R"),
    (1, 2, "R"),
    (0, 1, "I"),
    (0, 2, "I"),
    (1, 2, "I"),
)
N_COMPONENTS = len(COMPONENTS)
DIAG_COMPONENTS = (0, 1, 2)  # the only components carrying physical n/rho (Hubble, N_eff, EM flux)
OFFDIAG_COMPONENTS = tuple(k for k in range(N_COMPONENTS) if k not in DIAG_COMPONENTS)


def component_name(k: int) -> str:
    a, b, part = COMPONENTS[k]
    return f"{part}_{FLAVOURS[a]}{FLAVOURS[b]}"


COMPONENT_NAMES = tuple(component_name(k) for k in range(N_COMPONENTS))

# Trace-inner-product scaling: Tr[F^dag F] = sum_a R_aa^2 + 2 sum_{a<b} (R_ab^2 + I_ab^2), so the
# off-diagonal components carry weight sqrt(2). Omega is exactly antisymmetric in this basis (§4.2).
TRACE_SCALE = (1.0, 1.0, 1.0, math.sqrt(2.0)) + (math.sqrt(2.0),) * 5


# --- oscillation constants (NuFIT normal ordering, delta_CP = 0; MeV) ----------------------------

SIN2_TH12 = 0.307
SIN2_TH13 = 0.0220
SIN2_TH23 = 0.546  # upper octant
DM2_21 = 7.42e-17  # 7.42e-5 eV^2
DM2_31 = 2.51e-15  # 2.51e-3 eV^2
M_W = 80379.0
M_Z = 91187.6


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


# --- packing between the 9-vector and (R, I) matrices --------------------------------------------


def to_matrices(g: torch.Tensor):
    """(..., 9) -> (R, I), each (..., 3, 3); R symmetric, I antisymmetric (eq. 112)."""
    ree, rmm, rtt, rem, ret, rmt, iem, iet, imt = g.unbind(dim=-1)
    zero = torch.zeros_like(ree)
    rows_r = (
        torch.stack([ree, rem, ret], dim=-1),
        torch.stack([rem, rmm, rmt], dim=-1),
        torch.stack([ret, rmt, rtt], dim=-1),
    )
    rows_i = (
        torch.stack([zero, iem, iet], dim=-1),
        torch.stack([-iem, zero, imt], dim=-1),
        torch.stack([-iet, -imt, zero], dim=-1),
    )
    return torch.stack(rows_r, dim=-2), torch.stack(rows_i, dim=-2)


def from_matrices(real: torch.Tensor, imag: torch.Tensor):
    """Inverse of `to_matrices`; lossless for symmetric R / antisymmetric I."""
    return torch.stack(
        [
            real[..., 0, 0],
            real[..., 1, 1],
            real[..., 2, 2],
            real[..., 0, 1],
            real[..., 0, 2],
            real[..., 1, 2],
            imag[..., 0, 1],
            imag[..., 0, 2],
            imag[..., 1, 2],
        ],
        dim=-1,
    )


def tilde(real: torch.Tensor, imag: torch.Tensor):
    """Fermionic tilded matrices (eq. 113, lower sign): Rt = 1 - R, It = -I."""
    eye = torch.eye(3, dtype=real.dtype, device=real.device).expand_as(real)
    return eye - real, -imag


def commutator(A: torch.Tensor, B: torch.Tensor):
    return A @ B - B @ A


def anticommutator(A: torch.Tensor, B: torch.Tensor):
    return A @ B + B @ A


# --- effective Hamiltonian (eqs. 100-102) --------------------------------------------------------

PI_E = (1.0, 0.0, 0.0)  # Pi_e = diag(1, 0, 0)


class Couplings:
    """Comoving oscillation couplings at one control point.

    `a = x/mass0` is the scale factor; the vacuum term carries a^2 (dM^2 is a mass^2) and both
    thermal potentials carry a^-4 (G_F/m_V^2), so H_eff itself scales as a^1 -- the same power the
    comoving Hubble rate carries, leaving H_eff/H exactly a-invariant.
    """

    def __init__(self, GF, m_W=M_W, m_Z=M_Z, dm2_21=DM2_21, dm2_31=DM2_31, osc_scale=1.0, **angles):
        self.GF = GF
        self.m_W2 = m_W**2
        self.m_Z2 = m_Z**2
        self.dm2_21 = dm2_21
        self.dm2_31 = dm2_31
        self.osc_scale = float(osc_scale)
        self.angles = angles

    def vacuum(self, a: float, **tensor_kwargs):
        vac = vacuum_matrix(
            dm2_21=self.dm2_21, dm2_31=self.dm2_31, angles=self.angles, **tensor_kwargs
        )
        return (self.osc_scale * a**2) * vac

    def c_w(self, a: float):
        return 4.0 * self.GF / (math.sqrt(2.0) * self.m_W2) / a**4

    def c_z(self, a: float):
        return 8.0 * math.sqrt(2.0) * self.GF / (3.0 * self.m_Z2) / a**4


def h_eff(y, vac, rho_e_plus_p_e, rho_nu, c_w, c_z, y_min=1e-30):
    """H_eff(y) = vac/(2y) - c_w*y*(rho_e+P_e)*Pi_e - c_z*y*rho_nu (eq. 100), REAL and symmetric.

    rho_nu is the eq. 101 matrix 2*int d^3p/(2pi)^3 p Re[F] -- built from the R components ONLY.
    Feeding it full-F moments would silently generate the [i*H_I, .] terms the theory does not have.
    """
    y = y.clamp(min=y_min)
    inv_2p = (0.5 / y)[..., None, None]
    yy = y[..., None, None]
    pi_e = torch.diag(vac.new_tensor(PI_E))
    matter = c_w * torch.as_tensor(rho_e_plus_p_e, dtype=vac.dtype, device=vac.device)
    if matter.ndim:
        matter = matter.reshape(*matter.shape, 1, 1)
    return inv_2p * vac - yy * (matter * pi_e + c_z * rho_nu)


def osc_step(g: torch.Tensor, H: torch.Tensor, hubble: torch.Tensor):
    """The oscillation RHS d g/dlnx = ([H_eff, I], -[H_eff, R])/H, (..., 9) (eqs. 114/115).

    Acts identically on f and on g = y^2 f: the common y^2 commutes with the flavour algebra.
    """
    real, imag = to_matrices(g)
    return from_matrices(commutator(H, imag), -commutator(H, real)) / hubble[..., None]


def omega_matrix(H: torch.Tensor, hubble: torch.Tensor):
    """Omega = -d(osc RHS)/dg at fixed H_eff, (..., 9, 9) -- the exact rotational part of K (§4.1).

    Built by applying the (linear, momentum-local) map to the 9 basis vectors; the space is closed
    because [H, I] is symmetric and [H, R] antisymmetric for symmetric H.
    """
    basis = torch.eye(N_COMPONENTS, dtype=H.dtype, device=H.device)
    shape = H.shape[:-2]
    cols = [
        -osc_step(basis[k].expand(*shape, N_COMPONENTS), H, hubble) for k in range(N_COMPONENTS)
    ]
    return torch.stack(cols, dim=-1)


def h_eff_gap(H: torch.Tensor):
    """Smallest eigenvalue gap of H_eff -- the adiabaticity meter of §4.4."""
    ev = torch.linalg.eigvalsh(H)
    return (ev[..., 1:] - ev[..., :-1]).abs().amin(dim=-1)


# --- process weight matrices (eqs. 123, 130, 138) ------------------------------------------------


def _gl_gr(sin2w, dtype=None, device=None):
    # G_L = g_L*1 + Pi_e (entries L_alpha), G_R = g_R*1 (eqs. 109/110)
    g_l = -0.5 + sin2w
    g_r = sin2w
    L = torch.tensor([g_l + 1.0, g_l, g_l], dtype=dtype, device=device)
    return L, g_r


def _outer_sum(L):
    return L[:, None] + L[None, :]


def _outer_prod(L):
    return L[:, None] * L[None, :]


def w_nu_electron(s, t, u, me2, gf2, sin2w):
    """Elementwise W-map weight for nu_alpha e^- AND nu_alpha e^+ elastic scattering, merged.

    W[Y]_ab = w_ab * Y_ab. Merging 5.1.1 (eq. 123) and 5.1.2 (eq. 130) is EXACT: with no lepton
    asymmetry f^(e) = f^(ebar), the two processes share the Mandelstam definitions and their W maps
    are the same expression with G_L <-> G_R, so they simply add.
    """
    L, g_r = _gl_gr(sin2w, dtype=s.dtype, device=s.device)
    ll, ls = _outer_prod(L), _outer_sum(L)
    sq = ((s - me2) ** 2 + (u - me2) ** 2)[..., None, None]
    cross = (me2 * t)[..., None, None]
    return 32.0 * gf2[..., None, None] * ((ll + g_r**2) * sq + 2.0 * g_r * ls * cross)


def w_nu_annihilation(s, t, u, me2, gf2, sin2w):
    """Elementwise W-map weight for nu_alpha nubar_beta -> e^- e^+ (eq. 138)."""
    L, g_r = _gl_gr(sin2w, dtype=s.dtype, device=s.device)
    ll, ls = _outer_prod(L), _outer_sum(L)
    return (
        32.0
        * gf2[..., None, None]
        * (
            ll * ((u - me2) ** 2)[..., None, None]
            + g_r**2 * ((t - me2) ** 2)[..., None, None]
            + g_r * ls * (me2 * s)[..., None, None]
        )
    )


# --- complex reference kernels (tests only; the production real split lives below) ---------------


def _trace_map(Y):
    """T[Y] = Y + Tr[Y]*1 (eqs. 145/152)."""
    eye = torch.eye(3, dtype=Y.dtype, device=Y.device)
    tr = Y.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None]
    return Y + tr * eye


def _tilde_complex(F):
    eye = torch.eye(3, dtype=F.dtype, device=F.device)
    return eye - F


def kernels_nu_electron_complex(F3, f2, f4, w):
    """Gain/loss kernels of the merged nu e^pm elastic process (eqs. 121/122, 128/129)."""
    wY = lambda Y: w.to(Y.dtype) * Y  # noqa: E731 -- the W map is elementwise
    k_g = ((1.0 - f2) * f4)[..., None, None] * wY(F3)
    k_l = (f2 * (1.0 - f4))[..., None, None] * wY(_tilde_complex(F3))
    return k_g, k_l


def kernels_nu_annihilation_complex(F2, f3, f4, w):
    """nu nubar -> e^- e^+ (eqs. 135/136); the transposes carry the antineutrino leg (eq. 137)."""
    wY = lambda Y: w.to(Y.dtype) * Y  # noqa: E731
    tr = lambda Y: Y.transpose(-1, -2)  # noqa: E731
    k_g = (f3 * f4)[..., None, None] * wY(tr(_tilde_complex(F2)))
    k_l = ((1.0 - f3) * (1.0 - f4))[..., None, None] * wY(tr(F2))
    return k_g, k_l


def kernels_nu_self_complex(F2, F3, F4, pref):
    """nu nu -> nu nu (eqs. 143/144), pref = 8 G_F^2 s^2."""
    p = pref[..., None, None].to(F2.dtype)
    F2t, F3t, F4t = (_tilde_complex(X) for X in (F2, F3, F4))
    k_g = p * (F3 @ _trace_map(F2t @ F4) + F4 @ _trace_map(F2t @ F3))
    k_l = p * (F3t @ _trace_map(F2 @ F4t) + F4t @ _trace_map(F2 @ F3t))
    return k_g, k_l


def kernels_nu_pair_complex(F2, F3, F4, pref):
    """nu nubar -> nu nubar (eqs. 150/151), pref = 8 G_F^2 u^2; legs 2 and 4 are antineutrinos."""
    p = pref[..., None, None].to(F2.dtype)
    tr = lambda Y: Y.transpose(-1, -2)  # noqa: E731
    F2t, F3t, F4t = (_tilde_complex(X) for X in (F2, F3, F4))
    k_g = p * (_trace_map(tr(F2t) @ tr(F4)) @ F3 + _trace_map(F3 @ tr(F4)) @ tr(F2t))
    k_l = p * (_trace_map(tr(F2) @ tr(F4t)) @ F3t + _trace_map(F3t @ tr(F4t)) @ tr(F2))
    return k_g, k_l


def collision_complex(k_g, k_l, F1):
    """C = 1/2 {K_G, Ftilde_1} - 1/2 {K_L, F_1} (eq. 103, without the 1/(2E1) and S^(p))."""
    return 0.5 * (anticommutator(k_g, _tilde_complex(F1)) - anticommutator(k_l, F1))


# --- production kernels: the real/imaginary split (eqs. 124/125, 131/132, 139/140, 146/147,
# 153/154). Every entry point returns (Re[K_G], Im[K_G], Re[K_L], Im[K_L]) as real (..., 3, 3).


def kernels_nu_electron(R3, I3, f2, f4, w):
    """Merged nu_alpha e^pm elastic (5.1.1 + 5.1.2), eqs. 124/125 with the summed W of eq. 123+130."""
    R3t, I3t = tilde(R3, I3)
    gain = ((1.0 - f2) * f4)[..., None, None]
    loss = (f2 * (1.0 - f4))[..., None, None]
    return gain * w * R3, gain * w * I3, loss * w * R3t, loss * w * I3t


def kernels_nu_annihilation(R2, I2, f3, f4, w):
    """nu nubar -> e^- e^+ (5.1.3), eqs. 139/140; the leg-2 transpose is folded via R^T = R,
    I^T = -I, so the printed Itilde entries appear with an explicit minus."""
    R2t, I2t = tilde(R2, I2)
    gain = (f3 * f4)[..., None, None]
    loss = ((1.0 - f3) * (1.0 - f4))[..., None, None]
    return gain * w * R2t, -gain * w * I2t, loss * w * R2, -loss * w * I2


def _self_kernel(R2s, I2s, R3s, I3s, R4s, I4s, pref):
    # 8 G_F^2 s^2 (F3 T[F2 F4] + F4 T[F2 F3]) split by eqs. 146/147. The "s" slots carry the tilde
    # pattern: gain = (F2t, F3, F4), loss = (F2, F3t, F4t).
    a_re = _trace_map(R2s @ R4s - I2s @ I4s)
    a_im = _trace_map(I2s @ R4s + R2s @ I4s)
    b_re = _trace_map(R2s @ R3s - I2s @ I3s)
    b_im = _trace_map(I2s @ R3s + R2s @ I3s)
    p = pref[..., None, None]
    re = p * (R3s @ a_re + R4s @ b_re - I3s @ a_im - I4s @ b_im)
    im = p * (I3s @ a_re + I4s @ b_re + R3s @ a_im + R4s @ b_im)
    return re, im


def kernels_nu_self(R2, I2, R3, I3, R4, I4, pref):
    """nu nu -> nu nu (5.1.4), pref = 8 G_F^2 s^2; symmetry factor S = 1/2 lives in multiplicity."""
    R2t, I2t = tilde(R2, I2)
    R3t, I3t = tilde(R3, I3)
    R4t, I4t = tilde(R4, I4)
    re_g, im_g = _self_kernel(R2t, I2t, R3, I3, R4, I4, pref)
    re_l, im_l = _self_kernel(R2, I2, R3t, I3t, R4t, I4t, pref)
    return re_g, im_g, re_l, im_l


def _pair_kernel(R2s, I2s, R3s, I3s, R4s, I4s, pref):
    # 8 G_F^2 u^2 (T[F2^T F4^T] F3 + T[F3 F4^T] F2^T) split by eqs. 153/154; legs 2 and 4 are the
    # antineutrinos, whose transposes are folded via R^T = R, I^T = -I.
    a_re = _trace_map(R2s @ R4s - I2s @ I4s)
    a_im = -_trace_map(R2s @ I4s + I2s @ R4s)
    b_re = _trace_map(R3s @ R4s + I3s @ I4s)
    b_im = _trace_map(I3s @ R4s - R3s @ I4s)
    p = pref[..., None, None]
    re = p * (a_re @ R3s - a_im @ I3s + b_re @ R2s + b_im @ I2s)
    im = p * (a_re @ I3s + a_im @ R3s - b_re @ I2s + b_im @ R2s)
    return re, im


def kernels_nu_pair(R2, I2, R3, I3, R4, I4, pref):
    """nu nubar -> nu nubar (5.1.5), pref = 8 G_F^2 u^2; symmetry factor S = 1."""
    R2t, I2t = tilde(R2, I2)
    R3t, I3t = tilde(R3, I3)
    R4t, I4t = tilde(R4, I4)
    re_g, im_g = _pair_kernel(R2t, I2t, R3, I3, R4, I4, pref)
    re_l, im_l = _pair_kernel(R2, I2, R3t, I3t, R4t, I4t, pref)
    return re_g, im_g, re_l, im_l


def collision_gain_loss_re(re_kg, im_kg, re_kl, im_kl, R1, I1):
    """Re[1/2 {K_G, Ftilde_1}] and Re[1/2 {K_L, F_1}] separately -- their difference is
    `collision_re_im`'s real part. Diagnostic path only (`breakdown=True`): a matrix state has no
    scalar gain/loss, but the two anticommutator halves ARE the gain and loss rates of the observed
    diagonal, so the eval page can show a real split instead of a zeroed loss channel."""
    R1t, I1t = tilde(R1, I1)
    gain = 0.5 * (anticommutator(re_kg, R1t) - anticommutator(im_kg, I1t))
    loss = 0.5 * (anticommutator(re_kl, R1) - anticommutator(im_kl, I1))
    return gain, loss


def collision_re_im(re_kg, im_kg, re_kl, im_kl, R1, I1):
    """Re/Im of the collision integrand (eqs. 116/117), without 1/(2E1) and S^(p)."""
    R1t, I1t = tilde(R1, I1)
    re = 0.5 * (
        anticommutator(re_kg, R1t)
        - anticommutator(im_kg, I1t)
        - anticommutator(re_kl, R1)
        + anticommutator(im_kl, I1)
    )
    im = 0.5 * (
        anticommutator(re_kg, I1t)
        + anticommutator(im_kg, R1t)
        - anticommutator(re_kl, I1)
        - anticommutator(im_kl, R1)
    )
    return re, im


def kappa_components(re_kg, re_kl):
    """Own-component collision damping -d(C_ab)/d(F_ab) = 1/2 (A_aa + A_bb), A = Re[K_G + K_L].

    The R and I species of a pair share it (§1.4); the R/I cross-terms and the flavour off-diagonal
    Jacobian entries are the deliberately-neglected cross-couplings of §4.3.
    """
    d = (re_kg + re_kl).diagonal(dim1=-2, dim2=-1)
    return torch.stack([0.5 * (d[..., a] + d[..., b]) for a, b, _ in COMPONENTS], dim=-1)


# --- the adiabatic closure: derived off-diagonals (V6) --------------------------------------------


def damping_matrix(kappa: torch.Tensor):
    """(..., 9) `kappa_components` -> (..., 3, 3) symmetric pair damping D_ab, zero diagonal.

    D_ab is the off-diagonal collision damping of the damping approximation C_ab = -D_ab F_ab; the
    R and I species of a pair share it (§1.4), so the R component of each pair carries it.
    """
    zero = torch.zeros_like(kappa[..., 0])
    rows = [[zero, zero, zero] for _ in range(3)]
    for k, (a, b, part) in enumerate(COMPONENTS):
        if a == b or part != "R":
            continue
        rows[a][b] = rows[b][a] = kappa[..., k]
    return torch.stack([torch.stack(r, dim=-1) for r in rows], dim=-2)


def _pair_terms(Hh: torch.Tensor, f_diag: torch.Tensor):
    # h_ab (off-diagonal H_eff), Delta_ab = H_aa - H_bb, dF_ab = f_bb - f_aa; all (..., 3, 3)
    d = Hh.diagonal(dim1=-2, dim2=-1)
    delta = d.unsqueeze(-1) - d.unsqueeze(-2)
    dF = f_diag.unsqueeze(-2) - f_diag.unsqueeze(-1)
    h = Hh - torch.diag_embed(d)
    return h, delta, dF


def attractor(Hh: torch.Tensor, f_diag: torch.Tensor, D: torch.Tensor | None = None):
    """(R*, I*) of the quasi-static off-diagonal balance, from the DIAGONALS alone.

    Setting dF_ab/dlnx = -i(Delta F_ab + h dF) - D F_ab = 0 (the 2x2 restriction of the QKE with the
    damping-form off-diagonal collision) gives F*_ab = -i h dF / (D + i Delta), i.e.

        R*_ab = -h dF Delta / (D^2 + Delta^2),   I*_ab = -h dF D / (D^2 + Delta^2).

    `Hh` MUST already be H_eff divided by the Hubble rate: H_eff is a rate in MeV while D is per
    dlnx, and combining them in different clocks is the units trap of `mixing_dictionary_driver`.

    `D=None` selects the Delta >> D limit (R* = -h dF / Delta, I* = 0), used wherever D is not
    available -- inside the kernels, where the damping only exists after the inner-MC average. The
    R error is O((D/Delta)^2) and the dropped I* is O(D/Delta) of R*; measured gap/H >= 2.1e3
    against D/H = O(1..10) makes both far below the sector budget (see `AdiabaticClosure`).
    """
    h, delta, dF = _pair_terms(Hh, f_diag)
    tiny = torch.finfo(Hh.dtype).tiny
    den = (delta * delta if D is None else delta * delta + D * D).clamp(min=tiny)
    real = -h * dF * delta / den
    imag = torch.zeros_like(real) if D is None else -h * dF * D / den
    eye = torch.eye(3, dtype=Hh.dtype, device=Hh.device)
    return real * (1.0 - eye), imag * (1.0 - eye)


def osc_pair_rate(Hh: torch.Tensor, f_diag: torch.Tensor, D: torch.Tensor):
    """(..., 3, 3) w_ab = 2 h_ab^2 D_ab / (D_ab^2 + Delta_ab^2), symmetric with zero diagonal.

    The rate at which the closure exchanges occupancy between flavours a and b: S_a = sum_b w_ab
    dF_ab, so w is both the source's kernel and (row-summed) its own-f slope. In the Delta >> D
    limit w_ab -> 2 (h/Delta)^2 D_ab -- i.e. the collision damping AMPLIFIED by the squared mixing
    strength, which for the mu-tau pair is |tan 2*theta23|^2/2 ~ 64 (NEFF_MIXING_PLAN.md §0.7 F-S2).
    """
    h, delta, _ = _pair_terms(Hh, f_diag)
    tiny = torch.finfo(Hh.dtype).tiny
    return 2.0 * h * h * D / (D * D + delta * delta).clamp(min=tiny)


def osc_source(Hh: torch.Tensor, f_diag: torch.Tensor, D: torch.Tensor):
    """(..., 3) the oscillation source on the diagonals, S_a = dR_aa/dlnx, at the attractor.

    With H_eff symmetric and I antisymmetric, [H_eff, I]_aa = -2 sum_b h_ab I_ab, so at F = F*

        S_a = 2 sum_{b != a} h_ab^2 dF_ab D_ab / (D_ab^2 + Delta_ab^2) = sum_b w_ab dF_ab.

    The pair term is ANTISYMMETRIC in a <-> b (h and D symmetric, dF and the sum antisymmetric), so
    sum_a S_a vanishes at roundoff for ONE EVALUATION, i.e. one shared y and one shared D. In the
    march each diagonal calls this on its own outer draw with its own MC estimate of D, so the
    bath-level trace residual is statistical (and (h/Delta)^2-small), not roundoff: the exact
    cancellation is a property of the expression, and only the shared-grid telemetry measures it.
    Sign: b fuller (dF > 0) feeds a.
    """
    _, _, dF = _pair_terms(Hh, f_diag)
    pair = osc_pair_rate(Hh, f_diag, D) * dF
    pair = 0.5 * (pair - pair.transpose(-1, -2))  # exact antisymmetry, so the trace cancels
    return pair.sum(dim=-1)


def osc_slope(Hh: torch.Tensor, f_diag: torch.Tensor, D: torch.Tensor):
    """(..., 3) -dS_a/df_a = sum_b w_ab -- the source's own-f relaxation rate.

    S is NOT a slow source: on the mu-tau pair this is ~64 times the collision damping, so leaving
    it outside the Patankar rate makes the mu-tau difference mode explode at the march's own step
    floor (§0.7 F-S2). It is a genuine damping (positive, toward flavour equality), so it belongs in
    `CollisionStepTerm.kappa`; the residual cross term sum_b w_ab f_b stays explicit and the
    difference mode then contracts as (1 - h w)/(1 + h w) at every step size.
    """
    return osc_pair_rate(Hh, f_diag, D).sum(dim=-1)


# --- the EXACT quasi-static generator (V8): no pairwise split, no h/Delta expansion ---------------


def exact_generator(Hh: torch.Tensor, D: torch.Tensor, floor: float = 1e-8):
    """(..., 3, 3) W with S = W @ f_diag -- the flavour generator with NOTHING expanded.

    `osc_source`/`osc_slope` reduce the quasi-static balance one PAIR at a time, which drops the
    coupling between different pairs' coherences. That coupling is not small: h_mutau is the LARGEST
    off-diagonal of H_eff, so it mixes the e-mu and e-tau coherences strongly, and the pairwise form
    mis-states the observable e<->x transfer by up to 7.5x with a factor-12 error in its y-shape
    (NEFF_MIXING_PLAN.md §0.11). The exact reduction costs one 6x6 solve per node.

    The linearised QKE on g = (3 diagonals; 6 off-diagonals) is `dg/dlnx = [[A, B], [C, E]] g` with
    the rotational part from `omega_matrix` and the damping-approximation collision `-D_ab` on the
    off-diagonals only. Eliminating the off-diagonals on the slow manifold (they relax at
    |D + i*Delta|, the diagonals at |W| -- margin measured in §0.11 (c)) gives the Schur complement

        W = A - B E^-1 C            (A == 0 here: diagonals never feed diagonals directly)

    Properties, all tested: W is symmetric, its ROWS and COLUMNS sum to zero (so it conserves the
    flavour trace exactly and equal occupancies are a fixed point), its spectrum is <= 0, and in the
    |h/Delta| << 1 limit it reduces entrywise to `osc_pair_rate`. `-W_aa` is the own-f relaxation
    rate the Patankar solver needs, and it is >= 0.

    `Hh` MUST be H_eff already divided by the Hubble rate (same clock as D), exactly as `attractor`
    requires. The damping is the ONLY regulator: at D = 0 the off-diagonals never relax and there is
    no quasi-static limit, so E goes singular. `floor` lifts each node's dampings to a fraction of
    that node's own largest one (never to E's scale -- |E| runs ~1e10 above D late in the march, so
    an E-relative ridge would act as a huge spurious damping); a node with NO damping at all is
    collisionless, which means no collision-driven flavour transfer, and returns exactly zero.
    """
    hub = Hh.new_ones(())
    J = -omega_matrix(Hh, hub)  # dg/dlnx = -Omega g
    d_idx = torch.tensor(DIAG_COMPONENTS, device=Hh.device)
    o_idx = torch.tensor(OFFDIAG_COMPONENTS, device=Hh.device)
    pair_of = [(a, b) for a, b, _ in (COMPONENTS[k] for k in OFFDIAG_COMPONENTS)]
    damp = torch.stack([D[..., a, b] for a, b in pair_of], dim=-1)  # (..., 6)
    d_max = damp.abs().amax(dim=-1, keepdim=True)
    dead = d_max <= 0.0
    damp = torch.where(dead, torch.ones_like(damp), damp.clamp(min=floor * d_max))
    damp9 = torch.zeros_like(J[..., 0, :]).index_copy(-1, o_idx, damp)  # (..., 9)
    J = J - torch.diag_embed(damp9)
    Jd, Jo = J.index_select(-2, d_idx), J.index_select(-2, o_idx)
    A, B = Jd.index_select(-1, d_idx), Jd.index_select(-1, o_idx)
    C, E = Jo.index_select(-1, d_idx), Jo.index_select(-1, o_idx)
    W = A - B @ torch.linalg.solve(E, C)
    return torch.where(dead.unsqueeze(-1), torch.zeros_like(W), W)


def generator_source(W: torch.Tensor, f_diag: torch.Tensor):
    """((..., n), (..., n)) the source S = W f and its own-f relaxation rate -W_aa, from `W`.

    Drop-in replacement for the (source, slope) pair of `osc_source`/`osc_slope`. Because W's rows
    sum to zero, S depends on f only through the flavour DIFFERENCES -- a uniform shift of f_diag
    moves nothing -- and because its columns sum to zero, `sum_a S_a == 0` at roundoff for one
    evaluation, exactly as `osc_source`'s pairwise antisymmetry gave.

    Takes the SPECIES-space generator when flavours are merged (see `reduce_generator`); at one
    flavour per species that is `exact_generator`'s output unchanged.

    Spelled on the DIFFERENCES, `S_a = sum_b W_ab (f_b - f_a)`, which is algebraically `W f` by the
    zero row sum but makes degenerate flavours an EXACT zero rather than a cancellation of entries up
    to |W| ~ 1e3 -- the same reason `osc_source` antisymmetrizes its pair term.
    """
    df = f_diag.unsqueeze(-2) - f_diag.unsqueeze(-1)  # (..., a, b) = f_b - f_a
    return (W * df).sum(dim=-1), -W.diagonal(dim1=-2, dim2=-1)


def reduce_generator(W: torch.Tensor, slots):
    """(..., 3, 3) flavour W -> (..., n, n) SPECIES generator, for a bath that merges flavours.

    `slots[i]` are the flavour indices species i carries (`((0,), (1, 2))` for the two-state
    (nu_e, nu_x) bath, `((0,), (1,), (2,))` for three separate diagonals). A merged species marches
    ONE occupancy for all its flavours, so its row is the AVERAGE over its own slots (a per-mode
    rate) while its columns are SUMMED over the source species' slots (all of them carry that same
    occupancy):

        What_ij = (1/|slots_i|) sum_{a in slots_i} sum_{b in slots_j} W_ab

    Rows still sum to zero, and the DOF-weighted columns vanish whenever dofs_i is proportional to
    |slots_i| -- which is the exact energy/number conservation of the merged march.

    Reducing HERE, on the matrix, is not the same as reducing the source and slope vectors
    separately, and the difference is the whole point. `-What_xx` is the merged species' own-f rate,
    R_ex/2 <= 0.72*D; the slot-average of `-W_aa` is ~59*D, because that carries the mu-tau
    DIFFERENCE mode -- which acts on f_mu - f_tau == 0 and must cancel, and only does so once the
    off-diagonal mu-tau entry is summed back in (NEFF_MIXING_PLAN.md §0.15).
    """
    n = len(slots)
    if all(len(s) == 1 for s in slots) and n == W.shape[-1]:
        return W  # one flavour per species: the reduction is the identity
    rows = []
    for si in slots:
        cols = [sum(W[..., a, b] for a in si for b in sj) / len(si) for sj in slots]
        rows.append(torch.stack(cols, dim=-1))
    return torch.stack(rows, dim=-2)


def psd_clamp(
    real: torch.Tensor,
    imag: torch.Tensor,
    f_diag: torch.Tensor,
    cap: float = 1.0,
    with_frac: bool = False,
):
    """Clamp the off-diagonal attractor to a PHYSICAL state; returns (R, I, clamped fraction).

    Two bounds, both applied as a symmetric rescale of the off-diagonal block:

    - pairwise Cauchy-Schwarz, |F_ab| <= cap*sqrt(f_a f_b). NECESSARY (F's eigenvalues live in
      [0, 1]) but NOT sufficient: f = (.4, .4, .4) with all three pairs on the bound and signs
      (+, +, -) has eigenvalue -0.4 while no single pair violates anything (§0.7 F-S4).
    - Gershgorin, sum_{b!=a} |F_ab| <= cap*min(f_a, 1-f_a) per row. SUFFICIENT for both F >= 0 and
      1 - F >= 0, and O(1) on a 3x3 -- an eigendecomposition in `matrices` would run per leg per
      process per chunk. Conservative by construction; `diagnostics` reports the eigenvalue itself
      so the headroom stays visible.

    The pairwise attractor is perturbative in h/Delta and overshoots in the large-mixing window, so
    this is a guard on a known-invalid state, not a physics adjustment (and `osc_source` is computed
    from its own expression, so trace conservation is untouched). A clamped fraction that is not ~0
    is the signal to move to the ATAO closure (NEFF_MIXING_PLAN.md §v6.5).

    `with_frac` is opt-in because reading the fraction is a device sync, and the kernels' entry point
    (`AdiabaticClosure.matrices`) runs per leg per process per chunk; only telemetry asks for it.
    """
    tiny = torch.finfo(real.dtype).tiny
    d = f_diag.clamp(min=0.0, max=1.0)
    mag = (real * real + imag * imag).sqrt()
    bound = cap * (d.unsqueeze(-1) * d.unsqueeze(-2)).sqrt()
    scale = (bound / mag.clamp(min=tiny)).clamp(max=1.0)
    room = cap * torch.minimum(d, 1.0 - d)  # (..., 3): what row a can carry and stay physical
    row = (room / mag.sum(dim=-1).clamp(min=tiny)).clamp(max=1.0)
    # min over the two rows keeps the block symmetric AND still bounds each row sum: scaling row a
    # by min(s_a, s_b) <= s_a can only shrink it further.
    scale = scale * torch.minimum(row.unsqueeze(-1), row.unsqueeze(-2))
    frac = None
    if with_frac:
        n = real.shape[-1]
        off = 1.0 - torch.eye(n, dtype=real.dtype, device=real.device)  # diagonal carries no state
        frac = float(((scale < 1.0).to(real.dtype) * off).sum()) / (
            scale[..., 0, 0].numel() * n * (n - 1)
        )
    return real * scale, imag * scale, frac


class AdiabaticClosure:
    """The three flavour diagonals plus the derived off-diagonals (NEFF_MIXING_PLAN.md V6/V8).

    `particles` and `bath_ips` are PER FLAVOUR SLOT, in flavour order (e, mu, tau), and may repeat:
    a bath that merges mu and tau into one marched nu_x passes `bath_ips = [1, 2, 2]` with nu_x
    twice. The closure then still works in the full 3x3 flavour space (H_eff, the attractor, the
    kernels) while the source and the Patankar rate are reduced to species space
    (`reduce_generator`). The object is self-contained -- it rebuilds H_eff from the live states --
    so the collision kernels can ask for the full flavour matrix at any leg momentum.
    """

    def __init__(
        self,
        particles,
        bath_ips,
        electron,
        couplings: Couplings,
        hubble,
        psd_cap: float = 1.0,
        kernel_offdiag: bool = True,
    ):
        assert len(particles) == len(DIAG_COMPONENTS) == len(bath_ips)
        self.particles = list(particles)
        self.bath_ips = list(bath_ips)
        # distinct marched species, in bath order, and the flavour slots each one carries
        self.species_ips = list(dict.fromkeys(self.bath_ips))
        self.slots = tuple(
            tuple(k for k, i in enumerate(self.bath_ips) if i == ip) for ip in self.species_ips
        )
        for ip, slots in zip(self.species_ips, self.slots, strict=True):
            p = self.particles[slots[0]]
            assert all(self.particles[k] is p for k in slots), f"bath ip {ip} spans two particles"
            # 2 dofs per flavour (nu + nubar). This is what makes the dof-weighted column sums of
            # `reduce_generator` vanish, i.e. what makes the merged march conservative.
            assert p.dofs == 2 * len(slots), (
                f"bath ip {ip} carries {len(slots)} flavour(s), so it needs dofs="
                f"{2 * len(slots)}, not {p.dofs}"
            )
        self.electron = electron
        self.couplings = couplings
        self.hubble = hubble
        self.psd_cap = float(psd_cap)
        # feed the closure to the collision kernels? Bennett et al. 2012.02726 measured the
        # diagonal-only-rho variant of {I_nunu}_aa at |dNeff| ~ 2e-4, twice our target, so ON by
        # default; the switch keeps the cost/effect A/B available.
        self.kernel_offdiag = bool(kernel_offdiag)
        self._vac = None
        self._vac_key = None

    def index_of(self, ip: int):
        """The flavour SLOTS bath particle `ip` carries -- `(1, 2)` for a merged nu_x."""
        return self.slots[self.species_ips.index(ip)]

    def species_index(self, ip: int) -> int:
        """`ip`'s position in the reduced species space (`reduce_generator`'s row/column index)."""
        return self.species_ips.index(ip)

    def occupancies(self, y: torch.Tensor):
        """(..., 3) the diagonal occupancies f_aa at `y`, one per flavour SLOT.

        A merged species repeats: the two-state bath returns (f_e, f_x, f_x), which is exactly the
        `f_mu = f_tau` reduction -- it also empties the mu-tau coherence (dF_mutau == 0, so
        `attractor` returns F*_mutau == 0) without any special case downstream.
        """
        return torch.stack([p.get_f(y) for p in self.particles], dim=-1)

    def rho_nu(self):
        """The eq. 101 matrix rho_nu = 2 int d^3p/(2pi)^3 p Re[F], DIAGONAL under v6.

        PER FLAVOUR: `get_energy_density` carries the particle's dofs, so a species merging several
        flavours must be divided by how many it carries, else its H_eff entries -- and with them the
        splittings Delta_eb the whole closure turns on -- come out scaled by that count.

        The off-diagonal entries would be a moment of R*, second order in the flavour structure and
        ~1% of h_ab at worst (NEFF_MIXING_PLAN.md §v6.5); they are dropped, as §4.3's neglected
        blocks are.
        """
        per_slot = [1.0 / len(self.index_of(ip)) for ip in self.bath_ips]
        e = [
            w * p.get_energy_density().detach().reshape(-1).mean()
            for w, p in zip(per_slot, self.particles, strict=True)
        ]
        return torch.diag(torch.stack(e))

    def _scale_factor(self):
        return math.exp(self.electron._logx) / self.electron.mass0

    def _vacuum(self, a, y):
        key = (a, y.dtype, y.device)
        if self._vac_key != key:
            self._vac = self.couplings.vacuum(a, dtype=y.dtype, device=y.device)
            self._vac_key = key
        return self._vac

    def h_eff_over_hubble(self, y: torch.Tensor):
        """(..., 3, 3) H_eff(y) in the march's own dlnx clock -- the only form the closure uses.

        Symmetrized explicitly: the vacuum matrix U dM^2 U^T is only symmetric to roundoff, and the
        exactness of `osc_source`'s trace cancellation rests on h_ab == h_ba.
        """
        e = self.electron
        a = self._scale_factor()
        H = h_eff(
            y,
            self._vacuum(a, y),
            float(e.get_energy_density().mean()) + float(e.get_pressure_density().mean()),
            self.rho_nu(),
            self.couplings.c_w(a),
            self.couplings.c_z(a),
            y_min=e.tiny,
        )
        H = 0.5 * (H + H.transpose(-1, -2))
        # the Hubble rate is BATCH-CONSTANT: every conditioning row of rho is an identical copy, so
        # each particle's energy density -- and hence H -- repeats across the prepared batch. Taking
        # the scalar keeps `y` free to carry any leg shape ((Ns, N) inside the kernels, (N,) on a
        # telemetry grid) instead of having to line up with the prepared batch. `diagnostics` checks
        # the invariant once per step; doing it here would sync the device per leg per process.
        return H / self.hubble().reshape(-1)[0]

    def matrices(self, y: torch.Tensor):
        """(R, I) the full flavour matrix at `y`: marched diagonals + the closure's off-diagonals.

        Evaluated in the Delta >> D limit (see `attractor`) because D only exists after the
        inner-MC average, and PSD-clamped.
        """
        f = self.occupancies(y)
        R = torch.diag_embed(f)
        if not self.kernel_offdiag or not self.couplings.osc_scale:
            return R, torch.zeros_like(R)
        Rs, Is, _ = psd_clamp(*attractor(self.h_eff_over_hubble(y), f), f, self.psd_cap)
        return R + Rs, Is

    def osc_source_at(self, y: torch.Tensor, kappa: torch.Tensor):
        """((..., n), (..., n)) per SPECIES: the source S_i and its own-f slope, f-units per dlnx.

        The EXACT quasi-static generator (`exact_generator`), reduced to species space
        (`reduce_generator`) -- no pairwise split and no h/Delta expansion, so this carries the
        coupling between different pairs' coherences that the observable e<->x transfer turns on
        (§0.11 (b) measures the pairwise form 7.5x too slow below 2 MeV).

        The slope is the reduced own-species rate `-What_ii`. On the two-state bath that is R_ex for
        nu_e and R_ex/2 per nu_x mode, both <= 1.43*D -- so unlike the pairwise mu-tau slope (~64*D)
        it does NOT have to ride in the Patankar rate, which is what lets the committed exchange stay
        zero-sum (NEFF_MIXING_PLAN.md v8.1 (C)). The caller decides; see `NeffMixing.osc_implicit`.
        """
        zero = torch.zeros_like(kappa[..., : len(self.slots)])
        if not self.couplings.osc_scale:
            return zero, zero
        f = self.occupancies(y)
        W = exact_generator(self.h_eff_over_hubble(y), damping_matrix(kappa))
        return generator_source(reduce_generator(W, self.slots), self.species_f(f))

    def species_f(self, f_slots: torch.Tensor):
        """(..., n) one occupancy per species, from the (..., 3) per-slot stack."""
        return torch.stack([f_slots[..., s[0]] for s in self.slots], dim=-1)

    def damping_margin(self, y: torch.Tensor, kappa: torch.Tensor):
        """max_ab |D_ab / Delta_ab| at `y` -- the Delta >> D margin the kernels' closure rests on.

        Split out from `diagnostics` so the march can feed it the (Ns, 9) damping the step term
        already computed, instead of paying for a shadow draw (`NeffMixing.mixing_diagnostics`).
        """
        _, delta, _ = _pair_terms(self.h_eff_over_hubble(y), self.occupancies(y))
        D = damping_matrix(kappa)
        eye = torch.eye(3, dtype=D.dtype, device=D.device)
        return float(
            (D.abs() / delta.abs().clamp(min=torch.finfo(D.dtype).tiny) * (1.0 - eye)).max()
        )

    def diagnostics(self, y: torch.Tensor, kappa: torch.Tensor | None = None):
        """Per-step meters: the adiabaticity margin, the PSD guard and the closure's own validity.

        `y` follows the ordinary particle broadcasting rule, since the meters read the marched
        occupancies: the prepared batch must be 1 or len(y). The march's telemetry grid is read
        after the step loop re-prepares at B=1, which is why any grid size works there.
        """
        Hh = self.h_eff_over_hubble(y)
        f = self.occupancies(y)
        Rs, Is = attractor(Hh, f)
        Rc, Ic, frac = psd_clamp(Rs, Is, f, self.psd_cap, with_frac=True)
        d = f.clamp(min=0.0)
        bound = (d.unsqueeze(-1) * d.unsqueeze(-2)).sqrt()
        mag = (Rs * Rs + Is * Is).sqrt()
        ratio = mag / bound.clamp(min=torch.finfo(mag.dtype).tiny)
        h, delta, dF = _pair_terms(Hh, f)
        eye = torch.eye(3, dtype=Hh.dtype, device=Hh.device)
        hub = self.hubble().reshape(-1)
        tiny = torch.finfo(h.dtype).tiny
        hd = h.abs() / delta.abs().clamp(min=tiny) * (1.0 - eye)
        # The mu-tau pair sits at |h/Delta| ~ 5.7 for every (x, y) -- a PMNS constant, since the
        # matter potential is flavour-blind between mu and tau -- so a raw threshold fires on every
        # run (§0.7 F-S1). What a threshold can sensibly go on is the OBSERVABLE part: Pi_e is the
        # only thing distinguishing flavours downstream, so mu and tau are interchangeable, and a
        # closure error in their mutual transfer moves neither the trace, nor N_eff, nor the EM flux
        # (only the collision operator's mild non-linearity sees it, at O((f_mu - f_tau)^2)).
        # Within the observable pairs the error still scales with what they transfer, i.e. with dF;
        # the share is normalised GLOBALLY over the grid so a y where dF happens to cross zero
        # cannot promote local noise back to 1.
        pi = Hh.new_tensor(PI_E)
        obs = (pi.unsqueeze(-1) - pi.unsqueeze(-2)).abs()  # 1 on the e-mu / e-tau pairs, else 0
        share = obs * dF.abs() / dF.abs().max().clamp(min=tiny)
        # the honest PSD guard: the pairwise/Gershgorin bounds are what `psd_clamp` can enforce
        # cheaply, this is what they are trying to achieve (I* == 0 here, so F is real symmetric)
        ev = torch.linalg.eigvalsh(torch.diag_embed(f) + Rc)
        out = {
            "gap_over_H": float(h_eff_gap(Hh).min()),
            "psd_violation": float((ratio - 1.0).clamp(min=0.0).max()),
            # ...and the same restricted to the OBSERVABLE pairs (`obs` below): it decides whether
            # the clamp is protecting physics or only absorbing mu-tau tail noise
            "psd_violation_obs": float(((ratio - 1.0).clamp(min=0.0) * obs).max()),
            "psd_clamped": frac,
            "min_eig_F": float(ev.min()),
            "max_eig_F": float(ev.max()),
            "max_offdiag": float(mag.max()),
            # the closure's TRUE expansion parameter (D/Delta only bounds the dropped I* branch).
            # ~1e-5 under matter domination; 0.21-0.23 on the electron pairs once the vacuum term
            # wins, and a fixed ~5.7 on mu-tau -- where the pairwise attractor and the flavour-basis
            # diagonals both stop meaning anything. The trace, and so N_eff, survives; per-flavour
            # spectra there are basis artifacts.
            "max_h_over_delta": float(hd.max()),
            "h_over_delta_weighted": float((hd * share).max()),
        }
        # the batch-constancy `h_eff_over_hubble` assumes, checked on the once-per-step path
        assert float((hub - hub[0]).abs().max()) <= 1e-10 * float(hub[0].abs()), (
            "Hubble is not batch-constant: the closure divides H_eff by a scalar rate"
        )
        if kappa is not None:
            out["max_D_over_gap"] = self.damping_margin(y, kappa)
        return out


# --- Bennett et al. 2012.02726 reference damping (literature benchmark) ---------------------------

_DFIT_D0, _DFIT_DINF = 129.875, 100.999
_DFIT_A = (90.7332, -48.4473, 20.1219)
_DFIT_B = (-0.529157, 0.20649)


def bennett_dfit(s):
    """d(s = y/z) of Bennett et al. 2012.02726 eq. (B.11), their fit to the exact (B.9) integral.

    The nu-nu off-diagonal damping coefficient in the damping approximation is
    D_nunu(y, z) = 2 G_F^2 y z^4 d(y/z) / (2 pi)^3 (their eqs. 3.2 / B.10), derived by linear
    response at m_e = 0 with relativistic Fermi-Dirac statistics and Pauli blocking. The fit is
    accurate to 0.25% on s in [1e-4, 1e3]. Used by scripts/mixing_damping_benchmark.py.
    """
    s = torch.as_tensor(s)
    ls = s.clamp(min=1e-30).log()
    a0, a1, a2 = _DFIT_A
    b1, b2 = _DFIT_B
    e_slow, e_fast = (-0.01 * s).exp(), (-1.01 * s).exp()
    ratio = (a0 + a1 * ls + a2 * ls**2) / (1.0 + b1 * ls + b2 * ls**2)
    return _DFIT_D0 * e_fast + _DFIT_DINF * (1.0 - e_slow) + (e_slow - e_fast) * ratio


# --- collision terms: one phase-space draw -> the observed diagonal + all 9 dampings ---------------


class MixingCollisionTerm(CollisionTerm):
    """A QKE process for ONE marched flavour diagonal, on that species' own outer draw.

    ``collision_contribution`` emits the observed diagonal's ``(Ns, N)`` integrand -- the standard
    per-species contract -- plus an ``(Ns, 9, N)`` kappa twin, because the same matrix kernels give
    the off-diagonal dampings D_ab the closure needs at exactly these nodes, for free.
    """

    def __init__(self, *args, closure: AdiabaticClosure, me, GF, sin2w=0.23871, **kwargs):
        super().__init__(*args, **kwargs)
        self.closure = closure
        # the OBSERVED leg is always leg 1; its bath index names the flavour SLOTS this term evolves
        # (several, for a species merging flavours -- see `_observed`)
        self.flavour = closure.index_of(self.idxs_in[0])
        self.me = me
        self.GF = GF
        self.sin2w = sin2w

    def _comoving_couplings(self):
        # comoving rule (see NeffCollisionTerm): GF^2 -> GF^2/a^4, me^2 -> a^2 me^2
        e = self.particles[0]
        a = math.exp(e._logx) / e.mass0
        return self.GF**2 / a**4, (a * self.me) ** 2

    def _leg_momenta(self, p):
        ys = p[..., 1:].square().sum(dim=-1).clamp(min=self.tiny).sqrt()
        return ys.clamp(min=self.f_eval_floor).unbind(dim=-1)

    def kernels(self, p, ys):
        """(Re[K_G], Im[K_G], Re[K_L], Im[K_L]) for this process, each (..., 3, 3)."""
        raise NotImplementedError

    def _observed(self, m: torch.Tensor):
        """The observed diagonal of a (..., 3, 3) flavour matrix: the MEAN over this species' slots.

        One slot is the plain entry. Several (a merged nu_x) marches one occupancy for all of them,
        so its rate is the per-mode average; with f_mu = f_tau the mu-mu and tau-tau entries differ
        only through F*_emu vs F*_etau, and the mean is that mode's actual rate, not a shortcut.
        """
        return sum(m[..., a, a] for a in self.flavour) / len(self.flavour)

    def collision_contribution(
        self, nsamples, y1, breakdown=True, for_training=True, with_kappa=False
    ):
        p, det = self.sample_phase_space(nsamples, y1=y1, for_training=for_training)
        ys = self._leg_momenta(p)
        re_g, im_g, re_l, im_l = self.kernels(p, ys)
        R1, I1 = self.closure.matrices(ys[0])
        re, _ = collision_re_im(re_g, im_g, re_l, im_l, R1, I1)
        self.results = {"integrand": self.multiplicity * self._observed(re) * det}
        if with_kappa:  # ALL nine dampings, at this species' nodes: D_ab is what the closure needs
            kappa = kappa_components(re_g, re_l)
            self.results["integrand_kappa"] = (
                self.multiplicity * kappa * det.unsqueeze(-1)
            ).movedim(-1, -2)
        if breakdown:  # the two anticommutator halves ARE this diagonal's gain and loss rates
            gain, loss = collision_gain_loss_re(re_g, im_g, re_l, im_l, R1, I1)
            self.results["integrand_pls"] = self.multiplicity * self._observed(gain) * det
            self.results["integrand_mns"] = self.multiplicity * self._observed(loss) * det
        if for_training:  # same MadNIS contract as the base term: leave a CONSUMABLE stash
            self._finish_train_stash(self.results["integrand"])


class MixingNuElectron(MixingCollisionTerm):
    """nu_alpha e^- -> nu_gamma e^-  PLUS  nu_alpha e^+ -> nu_gamma e^+ (5.1.1 + 5.1.2, S = 1).

    Legs: p1 = nu (observed), p2 = e in, p3 = nu out, p4 = e out. The merge is exact (see
    `w_nu_electron`), so this is one term with the summed W map."""

    def kernels(self, p, ys):
        p1, p2, p3, _ = p.unbind(dim=-2)
        gf2, me2 = self._comoving_couplings()
        s = me2 + 2.0 * minkowski_inner(p1, p2)
        t = -2.0 * minkowski_inner(p1, p3)
        u = 2.0 * me2 - s - t
        gf2 = torch.as_tensor(gf2, dtype=s.dtype, device=s.device).expand_as(s)
        me2_t = torch.as_tensor(me2, dtype=s.dtype, device=s.device).expand_as(s)
        w = w_nu_electron(s, t, u, me2_t, gf2, self.sin2w)
        electron = self.particles[self.idxs_in[1]]
        f2, f4 = electron.get_f(ys[1]), electron.get_f(ys[3])
        R3, I3 = self.closure.matrices(ys[2])
        return kernels_nu_electron(R3, I3, f2, f4, w)


class MixingNuAnnihilation(MixingCollisionTerm):
    """nu_alpha nubar_beta -> e^- e^+ (5.1.3, S = 1). Legs: p1, p2 = nu; p3, p4 = e."""

    def kernels(self, p, ys):
        p1, p2, p3, _ = p.unbind(dim=-2)
        gf2, me2 = self._comoving_couplings()
        s = 2.0 * minkowski_inner(p1, p2)
        t = me2 - 2.0 * minkowski_inner(p1, p3)
        u = 2.0 * me2 - s - t
        gf2 = torch.as_tensor(gf2, dtype=s.dtype, device=s.device).expand_as(s)
        me2_t = torch.as_tensor(me2, dtype=s.dtype, device=s.device).expand_as(s)
        w = w_nu_annihilation(s, t, u, me2_t, gf2, self.sin2w)
        electron = self.particles[self.idxs_out[0]]
        f3, f4 = electron.get_f(ys[2]), electron.get_f(ys[3])
        R2, I2 = self.closure.matrices(ys[1])
        return kernels_nu_annihilation(R2, I2, f3, f4, w)


class _MixingNuNu(MixingCollisionTerm):
    # shared kinematics of the two all-neutrino processes (every leg massless)
    def _mandelstam(self, p):
        p1, p2, p3, _ = p.unbind(dim=-2)
        s = 2.0 * minkowski_inner(p1, p2)
        t = -2.0 * minkowski_inner(p1, p3)
        gf2, _ = self._comoving_couplings()
        return gf2, s, -(s + t)

    def _legs(self, ys):
        return (
            *self.closure.matrices(ys[1]),
            *self.closure.matrices(ys[2]),
            *self.closure.matrices(ys[3]),
        )


class MixingNuSelf(_MixingNuNu):
    """nu_alpha nu_beta -> nu_gamma nu_delta (5.1.4); S = 1/2 rides in `multiplicity`."""

    def kernels(self, p, ys):
        gf2, s, _ = self._mandelstam(p)
        return kernels_nu_self(*self._legs(ys), 8.0 * gf2 * s**2)


class MixingNuPair(_MixingNuNu):
    """nu_alpha nubar_beta -> nu_gamma nubar_delta (5.1.5, S = 1); legs 2 and 4 are antineutrinos."""

    def kernels(self, p, ys):
        gf2, _, u = self._mandelstam(p)
        return kernels_nu_pair(*self._legs(ys), 8.0 * gf2 * u**2)
