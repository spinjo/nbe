"""Three-flavour neutrino mixing (QKEs), Sec. 5.1 of solving_boltzmann_ml-80.pdf (eqs. 98-154).

The flavour algebra alone: the component layout, the PMNS/vacuum matrices, the effective
Hamiltonian (eq. 100) and the four process kernels (eqs. 121-154) for the Hermitian 3x3 flavour
matrix F = R + i*I. Which state is marched and how F is assembled from it is the scheme's business
-- see `experiments/neff/atao.py` -- so this module has no dependency of its own beyond torch.

Flavour index order is (e, mu, tau); all quantities are COMOVING (y = a*p_phys, a = x/mass0), so
every dimensionful constant carries its own a-power (see `Couplings`).
"""

import math

import torch

from beans.linalg import matmul_small


def _tiny_like(t):
    # clamp floor at the TENSOR's own dtype: a float64 tiny rounds to exactly 0 in float32, which
    # turns the clamp into a no-op (and log(0) into -inf)
    return torch.finfo(t.dtype).tiny


def as_field(value, like):
    """Broadcast a coupling over `like`. A Python scalar goes through full_like (a fill kernel), not
    torch.as_tensor(..., device=cuda), which is a blocking host->device copy."""
    if torch.is_tensor(value):
        return value.to(dtype=like.dtype, device=like.device).expand_as(like)
    return torch.full_like(like, value)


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
    """Fermionic tilded matrices (eq. 113, lower sign): Rt = 1 - R, It = -I.

    An imaginary part given as None means IDENTICALLY zero -- the delta_CP = 0 state, where U,
    H_eff and hence F are all real -- and every kernel below carries that None through instead of
    running the Im half against zeros. That is where the bulk of the matrix algebra sits: it
    turns the nu-nu kernels from 16 3x3 products into 4 and the anticommutator pair from 8 into 4,
    at no cost to the general path, which is entered by passing a real Im tensor as before.
    """
    eye = torch.eye(3, dtype=real.dtype, device=real.device).expand_as(real)
    return eye - real, None if imag is None else -imag


def _scaled(w, m):
    """w * m, propagating an identically-zero (None) matrix."""
    return None if m is None else w * m


def commutator(A: torch.Tensor, B: torch.Tensor):
    return matmul_small(A, B) - matmul_small(B, A)


def anticommutator(A: torch.Tensor, B: torch.Tensor):
    return matmul_small(A, B) + matmul_small(B, A)


# --- effective Hamiltonian (eqs. 100-102) --------------------------------------------------------

PI_E = (1.0, 0.0, 0.0)  # Pi_e = diag(1, 0, 0)


class Couplings:
    """Comoving oscillation couplings at one control point.

    `a = x/mass0` is the scale factor; the vacuum term carries a^2 (dM^2 is a mass^2) and both
    thermal potentials carry a^-4 (G_F/m_V^2), so H_eff itself scales as a^1 -- the same power the
    comoving Hubble rate carries, leaving H_eff/H exactly a-invariant.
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


def h_eff(y, vac, rho_e_plus_p_e, rho_nu, c_w, c_z, y_min=None):
    """H_eff(y) = vac/(2y) - c_w*y*(rho_e+P_e)*Pi_e - c_z*y*rho_nu (eq. 100), REAL and symmetric.

    rho_nu is the eq. 101 matrix 2*int d^3p/(2pi)^3 p Re[F] -- built from the R components ONLY.
    Feeding it full-F moments would silently generate the [i*H_I, .] terms the theory does not have.
    """
    y = y.clamp(min=_tiny_like(y) if y_min is None else y_min)
    inv_2p = (0.5 / y)[..., None, None]
    yy = y[..., None, None]
    pi_e = torch.diag(vac.new_tensor(PI_E))
    if not torch.is_tensor(rho_e_plus_p_e):  # new_full fills on device; as_tensor would copy H2D
        rho_e_plus_p_e = vac.new_full((), rho_e_plus_p_e)
    matter = c_w * rho_e_plus_p_e.to(dtype=vac.dtype, device=vac.device)
    if matter.ndim:
        matter = matter.reshape(*matter.shape, 1, 1)
    return inv_2p * vac - yy * (matter * pi_e + c_z * rho_nu)


def arrowhead_reduction(vac: torch.Tensor):
    """(R, head, z, s): 2y*H_eff = vac - sigma*Pi_e written as an ARROWHEAD in a fixed frame.

    Pi_e = diag(1, 0, 0) is rank one, and the whole y- and x-dependence of H_eff sits in the single
    scalar `sigma = 2 y^2 (c_w (rho_e+P_e) + ...)`. So one Jacobi rotation in the (mu, tau) plane --
    which commutes with Pi_e, hence leaves the matter term untouched -- diagonalises the mu-tau
    block of `vac` once and for all and turns the entire family into

        R^T (2y H_eff) R = [[head - sigma, z1, z2], [z1, s1, 0], [z2, 0, s2]] ,   s1 <= s2

    with R, head, z, s constant over the batch. `beans.linalg.arrowhead_eigh` then solves it in
    closed form: no `eigh`, no per-matrix workspace, and better conditioned (see that module).

    Only valid while the matter matrix is proportional to Pi_e, i.e. with the nu self-potential
    dropped -- `MatterFrame` keeps the general solver for the other case.
    """
    b11, b12, b22 = vac[1, 1], vac[1, 2], vac[2, 2]
    # the |theta| <= pi/4 branch of the Jacobi angle, so an already-diagonal block (the null-mixing
    # arm) leaves R at exactly the identity rather than at a signed permutation
    flat = b12 == 0
    tau = (b22 - b11) / torch.where(flat, torch.ones_like(b12), 2.0 * b12)
    sgn = torch.where(tau < 0, -torch.ones_like(tau), torch.ones_like(tau))
    t = torch.where(flat, torch.zeros_like(tau), sgn / (tau.abs() + (1.0 + tau * tau).sqrt()))
    c = 1.0 / (1.0 + t * t).sqrt()
    sn = t * c
    R = torch.eye(3, dtype=vac.dtype, device=vac.device).clone()
    R[1, 1], R[1, 2], R[2, 1], R[2, 2] = c, sn, -sn, c
    arrow = R.mT @ vac @ R
    s = torch.stack([arrow[1, 1], arrow[2, 2]])
    z = torch.stack([arrow[0, 1], arrow[0, 2]])
    swap = s[0] > s[1]  # the poles must ascend for the secular interlacing to hold
    kept = vac.new_tensor([0, 1, 2], dtype=torch.long)
    order = torch.where(swap, vac.new_tensor([0, 2, 1], dtype=torch.long), kept)
    z, s = torch.where(swap, z.flip(0), z), torch.where(swap, s.flip(0), s)
    return R[:, order], arrow[0, 0], z, s


def h_eff_gap(H: torch.Tensor):
    """Smallest eigenvalue gap of H_eff -- the adiabaticity meter."""
    ev = torch.linalg.eigvalsh(H)
    return (ev[..., 1:] - ev[..., :-1]).abs().amin(dim=-1)


# --- process weight matrices (eqs. 123, 130, 138) ------------------------------------------------


def _gl_gr(gV, gA, dtype=None, device=None):
    # G_L = g_L*1 + Pi_e (entries L_alpha), G_R = g_R*1 (eqs. 109/110), from the electron's effective
    # NC couplings (gV, gA): g_L = (gV + gA)/2, g_R = (gV - gA)/2
    g_l = 0.5 * (gV + gA)
    g_r = 0.5 * (gV - gA)
    L = torch.tensor([g_l + 1.0, g_l, g_l], dtype=dtype, device=device)
    return L, g_r


def _outer_sum(L):
    return L[:, None] + L[None, :]


def _outer_prod(L):
    return L[:, None] * L[None, :]


def w_nu_electron(s, t, u, me2, gf2, gV, gA):
    """Elementwise W-map weight for nu_alpha e^- AND nu_alpha e^+ elastic scattering, merged.

    W[Y]_ab = w_ab * Y_ab. Merging 5.1.1 (eq. 123) and 5.1.2 (eq. 130) is EXACT: with no lepton
    asymmetry f^(e) = f^(ebar), the two processes share the Mandelstam definitions and their W maps
    are the same expression with G_L <-> G_R, so they simply add.
    """
    L, g_r = _gl_gr(gV, gA, dtype=s.dtype, device=s.device)
    ll, ls = _outer_prod(L), _outer_sum(L)
    sq = ((s - me2) ** 2 + (u - me2) ** 2)[..., None, None]
    cross = (me2 * t)[..., None, None]
    return 32.0 * gf2[..., None, None] * ((ll + g_r**2) * sq + 2.0 * g_r * ls * cross)


def w_nu_annihilation(s, t, u, me2, gf2, gV, gA):
    """Elementwise W-map weight for nu_alpha nubar_beta -> e^- e^+ (eq. 138)."""
    L, g_r = _gl_gr(gV, gA, dtype=s.dtype, device=s.device)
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


# --- production kernels: the real/imaginary split (eqs. 124/125, 131/132, 139/140, 146/147,
# 153/154). Every entry point returns (Re[K_G], Im[K_G], Re[K_L], Im[K_L]) as real (..., 3, 3).


def _trace_map(Y):
    """T[Y] = Y + Tr[Y]*1 (eqs. 145/152)."""
    eye = torch.eye(3, dtype=Y.dtype, device=Y.device)
    tr = Y.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None]
    return Y + tr * eye


def kernels_nu_electron(R3, I3, f2, f4, w):
    """Merged nu_alpha e^pm elastic (5.1.1 + 5.1.2), eqs. 124/125 with the summed W of eq. 123+130."""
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


def _self_kernel(R2s, I2s, R3s, I3s, R4s, I4s, pref):
    # 8 G_F^2 s^2 (F3 T[F2 F4] + F4 T[F2 F3]) split by eqs. 146/147. The "s" slots carry the tilde
    # pattern: gain = (F2t, F3, F4), loss = (F2, F3t, F4t).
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
    R2t, I2t = tilde(R2, I2)
    R3t, I3t = tilde(R3, I3)
    R4t, I4t = tilde(R4, I4)
    re_g, im_g = _self_kernel(R2t, I2t, R3, I3, R4, I4, pref)
    re_l, im_l = _self_kernel(R2, I2, R3t, I3t, R4t, I4t, pref)
    return re_g, im_g, re_l, im_l


def _pair_kernel(R2s, I2s, R3s, I3s, R4s, I4s, pref):
    # 8 G_F^2 u^2 (T[F2^T F4^T] F3 + T[F3 F4^T] F2^T) split by eqs. 153/154; legs 2 and 4 are the
    # antineutrinos, whose transposes are folded via R^T = R, I^T = -I.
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
    if im_kg is None:  # real state: nothing to subtract
        return 0.5 * anticommutator(re_kg, R1t), 0.5 * anticommutator(re_kl, R1)
    gain = 0.5 * (anticommutator(re_kg, R1t) - anticommutator(im_kg, I1t))
    loss = 0.5 * (anticommutator(re_kl, R1) - anticommutator(im_kl, I1))
    return gain, loss


def collision_re_im(re_kg, im_kg, re_kl, im_kl, R1, I1):
    """Re/Im of the collision integrand (eqs. 116/117), without 1/(2E1) and S^(p)."""
    R1t, I1t = tilde(R1, I1)
    if im_kg is None:  # real state: the three zero terms drop and Im[C] vanishes identically
        return 0.5 * (anticommutator(re_kg, R1t) - anticommutator(re_kl, R1)), None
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


# --- Bennett et al. 2012.02726 reference damping (literature benchmark) ---------------------------

_DFIT_D0, _DFIT_DINF = 129.875, 100.999
_DFIT_A = (90.7332, -48.4473, 20.1219)
_DFIT_B = (-0.529157, 0.20649)


def bennett_dfit(s):
    """d(s = y/z) of Bennett et al. 2012.02726 eq. (B.11), their fit to the exact (B.9) integral.

    The nu-nu off-diagonal damping coefficient in the damping approximation is
    D_nunu(y, z) = 2 G_F^2 y z^4 d(y/z) / (2 pi)^3 (their eqs. 3.2 / B.10), derived by linear
    response at m_e = 0 with relativistic Fermi-Dirac statistics and Pauli blocking. The fit is
    accurate to 0.25% on s in [1e-4, 1e3]. Kernel-validation reference only.
    """
    s = torch.as_tensor(s)
    ls = s.clamp(min=_tiny_like(s)).log()
    a0, a1, a2 = _DFIT_A
    b1, b2 = _DFIT_B
    e_slow, e_fast = (-0.01 * s).exp(), (-1.01 * s).exp()
    ratio = (a0 + a1 * ls + a2 * ls**2) / (1.0 + b1 * ls + b2 * ls**2)
    return _DFIT_D0 * e_fast + _DFIT_DINF * (1.0 - e_slow) + (e_slow - e_fast) * ratio
