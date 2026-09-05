"""The real/imaginary-split QKE kernels against a slow complex reference of eqs. (121)-(154),
plus the flavour algebra (layout, H_eff, Omega)."""

import math

import pytest
import torch

from experiments.neff import mixing as mx
from tests.experiments import mixing_complex_oracle as oracle


def _random_state(batch=7, seed=0):
    """Physical-looking F: Hermitian, positive-semidefinite, eigenvalues in [0, 1)."""
    gen = torch.Generator().manual_seed(seed)
    a = torch.randn(batch, 3, 3, generator=gen, dtype=torch.float64)
    b = torch.randn(batch, 3, 3, generator=gen, dtype=torch.float64)
    M = torch.complex(a, b)
    F = M @ M.conj().transpose(-1, -2)
    F = F / (4.0 * torch.linalg.eigvalsh(F).amax(dim=-1)[..., None, None])
    return F


def _split(F):
    F = F if F.is_complex() else F.to(torch.complex128)
    return F.real.clone(), F.imag.clone()


def _pack_unpack_roundtrip(F):
    g = mx.from_matrices(*_split(F))
    return mx.to_matrices(g)


# --- layout / algebra ---------------------------------------------------------------------------


def test_pack_roundtrip_is_lossless_for_hermitian_states():
    F = _random_state()
    real, imag = _pack_unpack_roundtrip(F)
    assert torch.allclose(real, F.real)
    assert torch.allclose(imag, F.imag)
    assert torch.allclose(real, real.transpose(-1, -2))
    assert torch.allclose(imag, -imag.transpose(-1, -2))


def test_component_names_and_diagonals():
    assert mx.N_COMPONENTS == 9
    assert mx.COMPONENT_NAMES[:3] == ("R_ee", "R_mumu", "R_tautau")
    assert mx.DIAG_COMPONENTS == (0, 1, 2)
    assert len(mx.OFFDIAG_COMPONENTS) == 6


def test_pmns_is_orthogonal_and_matches_pdg_entries():
    u = mx.pmns_matrix(**{"dtype": torch.float64})
    assert torch.allclose(u @ u.T, torch.eye(3, dtype=torch.float64), atol=1e-14)
    s12, s13, s23 = (math.sqrt(v) for v in (mx.SIN2_TH12, mx.SIN2_TH13, mx.SIN2_TH23))
    c12, c13, c23 = (math.sqrt(1 - v) for v in (mx.SIN2_TH12, mx.SIN2_TH13, mx.SIN2_TH23))
    assert u[0, 0].item() == pytest.approx(c12 * c13, rel=1e-12)
    assert u[0, 2].item() == pytest.approx(s13, rel=1e-12)
    assert u[1, 2].item() == pytest.approx(s23 * c13, rel=1e-12)
    assert u[2, 2].item() == pytest.approx(c23 * c13, rel=1e-12)


def test_vacuum_matrix_has_the_nufit_offdiagonal_scale():
    # §3's sign analysis quotes these entries in eV^2; the module works in MeV^2 (1 eV^2 = 1e-12
    # MeV^2). Values at the NuFIT 6.1 defaults; §3 was written at 0.307/0.0220/0.546, whose
    # upper-octant theta23 puts (0, 2) at 2.21e-4 instead. The 5 % window is the point -- these
    # are the SCALES the sign analysis rests on, not a fit.
    vac = mx.vacuum_matrix(dtype=torch.float64) * 1e12
    assert torch.allclose(vac, vac.T, atol=1e-18)
    assert vac[0, 1].item() == pytest.approx(2.79e-4, rel=0.05)
    assert vac[0, 2].item() == pytest.approx(2.46e-4, rel=0.05)
    assert vac[1, 2].item() == pytest.approx(1.20e-3, rel=0.05)


def test_h_eff_is_real_symmetric():
    y = torch.linspace(0.1, 8.0, 5, dtype=torch.float64)
    vac = mx.vacuum_matrix(dtype=torch.float64) * 1e10
    F = _random_state(batch=5, seed=3)
    rho_nu = 2.0 * F.real
    H = mx.h_eff(y, vac, 1.3, rho_nu, c_w=1e-6, c_z=2e-6)
    assert torch.allclose(H, H.transpose(-1, -2))


# --- kernels: real split vs the complex reference (T1) -------------------------------------------


def _mandelstams(batch, seed):
    gen = torch.Generator().manual_seed(seed)
    s = 3.0 + torch.rand(batch, generator=gen, dtype=torch.float64)
    t = -torch.rand(batch, generator=gen, dtype=torch.float64)
    me2 = torch.full((batch,), 0.26, dtype=torch.float64)
    u = 2 * me2 - s - t
    gf2 = torch.full((batch,), 1.36e-22, dtype=torch.float64)
    return s, t, u, me2, gf2


def _assert_kernels_match(re_g, im_g, re_l, im_l, k_g_ref, k_l_ref):
    for real, ref in (
        (re_g, k_g_ref.real),
        (im_g, k_g_ref.imag),
        (re_l, k_l_ref.real),
        (im_l, k_l_ref.imag),
    ):
        assert torch.allclose(real, ref, atol=1e-14 * ref.abs().max().clamp(min=1e-30))


def test_nu_electron_kernels_match_the_complex_reference():
    B = 6
    s, t, u, me2, gf2 = _mandelstams(B, seed=11)
    w = mx.w_nu_electron(s, t, u, me2, gf2, mx.WeakCouplings.from_gv_ga(-0.5 + 2.0 * 0.231, -0.5))
    F3 = _random_state(B, seed=1)
    gen = torch.Generator().manual_seed(2)
    f2, f4 = (torch.rand(B, generator=gen, dtype=torch.float64) * 0.8 for _ in range(2))
    got = mx.kernels_nu_electron(*_split(F3), f2, f4, w)
    ref = oracle.kernels_nu_electron_complex(F3, f2, f4, w)
    _assert_kernels_match(*got, *ref)


def test_nu_annihilation_kernels_match_the_complex_reference():
    B = 6
    s, t, u, me2, gf2 = _mandelstams(B, seed=12)
    w = mx.w_nu_annihilation(
        s, t, u, me2, gf2, mx.WeakCouplings.from_gv_ga(-0.5 + 2.0 * 0.231, -0.5)
    )
    F2 = _random_state(B, seed=4)
    gen = torch.Generator().manual_seed(5)
    f3, f4 = (torch.rand(B, generator=gen, dtype=torch.float64) * 0.8 for _ in range(2))
    got = mx.kernels_nu_annihilation(*_split(F2), f3, f4, w)
    ref = oracle.kernels_nu_annihilation_complex(F2, f3, f4, w)
    _assert_kernels_match(*got, *ref)


def test_nu_self_kernels_match_the_complex_reference():
    B = 6
    F2, F3, F4 = (_random_state(B, seed=s) for s in (6, 7, 8))
    pref = torch.rand(B, dtype=torch.float64) + 0.5
    got = mx.kernels_nu_self(*_split(F2), *_split(F3), *_split(F4), pref)
    ref = oracle.kernels_nu_self_complex(F2, F3, F4, pref)
    _assert_kernels_match(*got, *ref)


def test_nu_pair_kernels_match_the_complex_reference():
    B = 6
    F2, F3, F4 = (_random_state(B, seed=s) for s in (9, 10, 11))
    pref = torch.rand(B, dtype=torch.float64) + 0.5
    got = mx.kernels_nu_pair(*_split(F2), *_split(F3), *_split(F4), pref)
    ref = oracle.kernels_nu_pair_complex(F2, F3, F4, pref)
    _assert_kernels_match(*got, *ref)


def test_collision_split_matches_the_complex_assembly_and_is_hermitian():
    B = 6
    F1, F2, F3, F4 = (_random_state(B, seed=s) for s in (12, 13, 14, 15))
    pref = torch.rand(B, dtype=torch.float64) + 0.5
    re_g, im_g, re_l, im_l = mx.kernels_nu_self(*_split(F2), *_split(F3), *_split(F4), pref)
    re, im = mx.collision_re_im(re_g, im_g, re_l, im_l, *_split(F1))
    k_g, k_l = oracle.kernels_nu_self_complex(F2, F3, F4, pref)
    ref = oracle.collision_complex(k_g, k_l, F1)
    scale = ref.abs().max()
    assert torch.allclose(re, ref.real, atol=1e-13 * scale)
    assert torch.allclose(im, ref.imag, atol=1e-13 * scale)
    # C is Hermitian, i.e. exactly representable in the 9-component layout
    assert torch.allclose(re, re.transpose(-1, -2), atol=1e-13 * scale)
    assert torch.allclose(im, -im.transpose(-1, -2), atol=1e-13 * scale)


# --- diagonal limit vs the validated no-mixing operator ------------------------------------------


def test_nu_electron_weight_reproduces_the_scalar_scattering_amplitude():
    # w_aa must equal NeutrinoElectronScattering.get_amplitude's C_alpha form (already validated
    # against BEST/FortEPiaNO), for both the CC-enhanced (e) and NC-only (mu, tau) flavours.
    B = 5
    s, t, u, me2, gf2 = _mandelstams(B, seed=21)
    gV, gA = -0.5 + 2.0 * 0.231, -0.5
    w = mx.w_nu_electron(s, t, u, me2, gf2, mx.WeakCouplings.from_gv_ga(gV, gA))
    ge1, gt1, ge2 = gV + gA, gV - gA, gV**2 + gA**2
    for a, delta in ((0, 1.0), (1, 0.0), (2, 0.0)):
        C = ge2 + 2.0 * delta * (1.0 + ge1)
        want = (
            16.0
            * gf2
            * (C * ((s - me2) ** 2 + (u - me2) ** 2) + 2.0 * (ge1 + 2.0 * delta) * gt1 * me2 * t)
        )
        assert torch.allclose(w[..., a, a], want, rtol=1e-13)


def test_nu_annihilation_weight_reproduces_the_scalar_annihilation_amplitude():
    B = 5
    s, t, u, me2, gf2 = _mandelstams(B, seed=22)
    gV, gA = -0.5 + 2.0 * 0.231, -0.5
    w = mx.w_nu_annihilation(s, t, u, me2, gf2, mx.WeakCouplings.from_gv_ga(gV, gA))
    ge1, gt1 = gV + gA, gV - gA
    for a, delta in ((0, 1.0), (1, 0.0), (2, 0.0)):
        cL, cR = ge1 + 2.0 * delta, gt1
        want = (
            8.0 * gf2 * (cL**2 * (u - me2) ** 2 + cR**2 * (t - me2) ** 2 + 2.0 * me2 * cL * cR * s)
        )
        assert torch.allclose(w[..., a, a], want, rtol=1e-13)


def test_nu_nu_sector_diagonal_limit_matches_the_scalar_mode_counting():
    """P3 (S=1/2, s^2) + P4 (S=1, u^2) at equal flavours must reproduce the no-mixing operator's
    8 G^2 (a_s s^2 + a_u u^2) with the per-flavour totals (a_s, a_u) = (4, 8) -- i.e. today's
    self + cross + flavour-changing-annihilation bookkeeping (NeffNoMixing.__init__'s weight table).
    """
    B, gf2 = 4, 1.36e-22
    gen = torch.Generator().manual_seed(31)
    f = torch.rand(B, 4, generator=gen, dtype=torch.float64) * 0.7
    eye = torch.eye(3, dtype=torch.float64)
    F = [fi[:, None, None] * eye for fi in f.unbind(dim=-1)]
    s2 = torch.rand(B, dtype=torch.float64) + 1.0
    u2 = torch.rand(B, dtype=torch.float64) + 1.0

    got = 0.0
    for mult, pref, builder in (
        (0.5, 8.0 * gf2 * s2, mx.kernels_nu_self),
        (1.0, 8.0 * gf2 * u2, mx.kernels_nu_pair),
    ):
        re_g, im_g, re_l, im_l = builder(*_split(F[1]), *_split(F[2]), *_split(F[3]), pref)
        re, _ = mx.collision_re_im(re_g, im_g, re_l, im_l, *_split(F[0]))
        got = got + mult * re

    f1, f2, f3, f4 = f.unbind(dim=-1)
    gain = f3 * f4 * (1 - f1) * (1 - f2)
    loss = f1 * f2 * (1 - f3) * (1 - f4)
    want = 8.0 * gf2 * (4.0 * s2 + 8.0 * u2) * (gain - loss)
    for a in range(3):
        assert torch.allclose(got[..., a, a], want, rtol=1e-12)
    assert torch.allclose(  # equal flavours -> no off-diagonal collision source
        got - torch.diag_embed(got.diagonal(dim1=-2, dim2=-1)),
        torch.zeros_like(got),
        atol=1e-12 * got.abs().max(),
    )


@pytest.mark.parametrize("process", ["electron", "annihilation", "self", "pair"])
def test_detailed_balance_kills_every_kernel_at_a_common_temperature(process):
    # Fermi-Dirac at one T with E1+E2 = E3+E4 makes gain == loss exactly, for any prefactor. This
    # pins the tilde conventions (eq. 113) and the gain/loss assignment independently of the PDF.
    B = 6
    gen = torch.Generator().manual_seed(41)
    E12 = torch.rand(B, 2, generator=gen, dtype=torch.float64) * 4.0 + 0.5
    total = E12.sum(dim=-1)
    E3 = total * (0.1 + 0.8 * torch.rand(B, generator=gen, dtype=torch.float64))
    energies = torch.stack([E12[:, 0], E12[:, 1], E3, total - E3], dim=-1)
    f = torch.sigmoid(-energies / 1.3)
    eye = torch.eye(3, dtype=torch.float64)
    F = [fi[:, None, None] * eye for fi in f.unbind(dim=-1)]
    pref = torch.rand(B, dtype=torch.float64) + 0.5
    w = pref[..., None, None] * (1.0 + 0.1 * torch.arange(9, dtype=torch.float64).reshape(3, 3))
    w = 0.5 * (w + w.transpose(-1, -2))

    if process == "electron":
        ks = mx.kernels_nu_electron(*_split(F[2]), f[:, 1], f[:, 3], w)
    elif process == "annihilation":
        ks = mx.kernels_nu_annihilation(*_split(F[1]), f[:, 2], f[:, 3], w)
    elif process == "self":
        ks = mx.kernels_nu_self(*_split(F[1]), *_split(F[2]), *_split(F[3]), pref)
    else:
        ks = mx.kernels_nu_pair(*_split(F[1]), *_split(F[2]), *_split(F[3]), pref)
    re, im = mx.collision_re_im(*ks, *_split(F[0]))
    # the cancellation is between the gain and loss kernels, so measure it against THEIR scale
    scale = max(float(k.abs().max()) for k in ks)
    assert float(re.abs().max()) < 1e-14 * scale
    assert float(im.abs().max()) < 1e-14 * scale


# --- the real (delta_CP = 0) short circuit ---------------------------------------------------------


def _real_state(batch, seed):
    """A PSD real-symmetric F, i.e. what ATAO's V diag(f) V^T always is."""
    gen = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(batch, 3, 3, generator=gen, dtype=torch.float64))
    f = torch.rand(batch, 3, generator=gen, dtype=torch.float64)
    return q @ torch.diag_embed(f) @ q.mT


@pytest.mark.parametrize("process", ["electron", "annihilation", "self", "pair"])
def test_a_none_imaginary_part_is_the_same_answer_as_an_explicit_zero_one(process):
    """ATAO runs at delta_CP = 0, where F is real symmetric at every leg and every Im matrix in
    eqs. (124)-(154) is IDENTICALLY zero. Passing None instead of a zero tensor must change the
    answer by nothing at all -- it only stops the kernels from multiplying zeros, which is most of
    the 3x3 algebra in the nu-nu processes."""
    B = 9
    F = [_real_state(B, seed=60 + k) for k in range(4)]
    zero = [torch.zeros_like(F[0]) for _ in range(4)]
    gen = torch.Generator().manual_seed(61)
    f = torch.rand(B, 4, generator=gen, dtype=torch.float64)
    pref = torch.rand(B, generator=gen, dtype=torch.float64) + 0.5
    w = pref[..., None, None] * (1.0 + 0.1 * torch.arange(9, dtype=torch.float64).reshape(3, 3))
    w = 0.5 * (w + w.mT)

    def kernels(imag):
        if process == "electron":
            return mx.kernels_nu_electron(F[2], imag[2], f[:, 1], f[:, 3], w)
        if process == "annihilation":
            return mx.kernels_nu_annihilation(F[1], imag[1], f[:, 2], f[:, 3], w)
        fn = mx.kernels_nu_self if process == "self" else mx.kernels_nu_pair
        return fn(F[1], imag[1], F[2], imag[2], F[3], imag[3], pref)

    fast = kernels([None] * 4)
    want = kernels(zero)
    assert all(k is None for k in fast[1::2])  # Im[K_G], Im[K_L] carried through as None
    for got, ref in zip(fast[::2], want[::2], strict=True):
        assert torch.allclose(got, ref, rtol=0, atol=1e-15 * float(ref.abs().max()))

    re, im = mx.collision_re_im(*fast, F[0], None)
    re_ref, _ = mx.collision_re_im(*want, F[0], zero[0])
    assert im is None
    assert torch.allclose(re, re_ref, rtol=0, atol=1e-15 * float(re_ref.abs().max()))

    for got, ref in zip(
        mx.collision_gain_loss_re(*fast, F[0], None),
        mx.collision_gain_loss_re(*want, F[0], zero[0]),
        strict=True,
    ):
        assert torch.allclose(got, ref, rtol=0, atol=1e-15 * float(ref.abs().max()))


def test_the_arrowhead_reduction_is_a_similarity_that_fixes_the_matter_axis():
    """`arrowhead_reduction` is what lets the frame skip `eigh` entirely: it must (i) be an exact
    orthogonal similarity of the vacuum term, (ii) leave Pi_e = diag(1,0,0) alone, so the matter
    potential still only moves the head, and (iii) come back with ASCENDING poles."""
    for angles, dm in (
        ({}, {}),
        (dict(sin2_th12=0.0, sin2_th13=0.0, sin2_th23=0.0), {}),
        ({}, dict(dm2_31=-2.49e-15)),
    ):
        vac = mx.vacuum_matrix(angles=angles or None, **dm, dtype=torch.float64)
        R, head, z, s = mx.arrowhead_reduction(vac)
        arrow = R.mT @ vac @ R
        assert torch.allclose(R.mT @ R, torch.eye(3, dtype=torch.float64), atol=1e-15)
        assert torch.allclose(R[0], torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64), atol=0)
        assert torch.allclose(R[:, 0], torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64), atol=0)
        scale = float(vac.abs().max())
        assert abs(float(arrow[1, 2])) < 1e-15 * scale  # the mu-tau block is diagonal
        assert float(s[0]) <= float(s[1])
        assert abs(float(head) - float(arrow[0, 0])) == 0.0
        assert torch.allclose(z, torch.stack([arrow[0, 1], arrow[0, 2]]), atol=0)


# --- inputs: mass ordering and the weak-coupling schemes -----------------------------------------


def test_the_mass_ordering_follows_nufits_dm2_3l_convention():
    """NuFIT quotes ONE splitting per ordering: Dm2_31 for NO, Dm2_32 for IO. The vacuum matrix
    wants m3^2 - m1^2 in both cases, so IO has to pick up dm2_21."""
    assert mx.dm2_31(False) == mx.DM2_3L_NO
    assert mx.dm2_31(True) == pytest.approx(mx.DM2_3L_IO + mx.DM2_21, rel=1e-15)
    assert mx.dm2_31(True) < 0.0 < mx.dm2_31(False)
    with pytest.raises(AssertionError, match="inverted_ordering"):
        mx.dm2_31("inverted")  # a truthy STRING would silently select IO
    # the ordering is the only thing that flips the sign of the (0,2)/(1,2) vacuum structure
    no = mx.vacuum_matrix(dm2_31=mx.dm2_31(False), dtype=torch.float64)
    io = mx.vacuum_matrix(dm2_31=mx.dm2_31(True), dtype=torch.float64)
    assert float(no[2, 2]) > 0.0 > float(io[2, 2])


def test_b21_scheme_reproduces_the_archived_scalar_couplings_exactly():
    """The archived arm is model.gV = -0.040, gA = -0.506, i.e. one flavour-blind NC pair with the
    CC +1 on nu_e. `b21` is the same three digits per flavour, so switching a run to the scheme key
    must not move a single number."""
    legacy = mx.WeakCouplings.from_gv_ga(-0.040, -0.506)
    b21 = mx.WeakCouplings.from_scheme("b21")
    assert legacy.g_l == pytest.approx(b21.g_l, abs=1e-15)
    assert legacy.g_r == pytest.approx(b21.g_r, abs=1e-15)


def test_the_hill_tomalak_running_moves_nu_e_alone():
    """m_mu -> m_e is the electron-loop running of the VECTOR coupling, so it shifts each flavour by
    its own g_V: -0.0040 on both nu_e coefficients, and nothing measurable on nu_mu/nu_tau, whose
    g_V ~ -0.04 is 25x smaller. That is -1.3 % on the nu_e rate (-1.2 % measured from B21's rounded
    values), the LO scheme ambiguity: roughly 1e-4 on N_eff, not rounding."""
    mmu, me = (mx.WeakCouplings.from_scheme(s) for s in ("ht_mmu", "ht_me"))
    assert me.g_l[0] - mmu.g_l[0] == pytest.approx(-0.0040, abs=1e-6)
    assert me.g_r[0] - mmu.g_r[0] == pytest.approx(-0.0040, abs=1e-6)
    for a in (1, 2):
        assert abs(me.g_l[a] - mmu.g_l[a]) < 3e-4 and abs(me.g_r[a] - mmu.g_r[a]) < 3e-4
    rate_mmu, rate_me = mmu.rate_factor(), me.rate_factor()
    assert rate_me[0] / rate_mmu[0] - 1.0 == pytest.approx(-0.0131, abs=5e-4)
    assert rate_me[1] / rate_mmu[1] - 1.0 == pytest.approx(0.0, abs=1e-3)  # 0.05 %


def test_the_hadronic_shift_is_one_common_move_of_all_six_coefficients():
    """HT's uncertainty is a gamma-Z hadronic input, i.e. one shift of sin^2 th_W(0), which enters
    g_L = -1/2 + s^2 and g_R = s^2 identically; `shift` is that delta s^2 in absolute units. At HT's
    own 1 sigma, JL24 eq. 4.28 turn it into +0.2976 % on the nu_e energy-transfer rate and ~0.03 %
    on nu_mu,tau -- the asymmetry this test pins."""
    base = mx.WeakCouplings.from_scheme("ht_me")
    up = mx.WeakCouplings.from_scheme("ht_me", shift=mx.HT_HADRONIC_SIGMA)
    for a in range(3):
        assert up.g_l[a] - base.g_l[a] == pytest.approx(mx.HT_HADRONIC_SIGMA, abs=1e-12)
        assert up.g_r[a] - base.g_r[a] == pytest.approx(mx.HT_HADRONIC_SIGMA, abs=1e-12)
    rate = [u / b - 1.0 for u, b in zip(up.rate_factor(), base.rate_factor(), strict=True)]
    assert rate[0] == pytest.approx(0.0030, abs=3e-4)
    assert abs(rate[1]) < 1e-3 and rate[1] < 0.0  # nu_mu moves the other way, and far less


def test_a_flavour_dependent_g_r_is_what_the_general_w_map_adds():
    """The old form assumed one scalar g_R (it wrote R_a R_b as g_R^2 and L_a R_b + R_a L_b as
    g_R (L_a + L_b)). Hill-Tomalak's nu_tau row breaks that, so the W map must see a per-flavour
    G_R -- otherwise the nu_tau rate silently inherits nu_mu's."""
    s, t, u, me2, gf2 = _mandelstams(4, seed=31)
    w = mx.w_nu_electron(s, t, u, me2, gf2, mx.WeakCouplings.from_scheme("ht_me"))
    # atol=0: the weights are O(1e-20), so the default absolute tolerance would pass anything
    assert not torch.allclose(w[..., 1, 1], w[..., 2, 2], rtol=1e-6, atol=0.0)
    assert torch.allclose(w[..., 1, 1], w[..., 2, 2], rtol=5e-3)  # ... but only by 0.1 %
    flat = mx.w_nu_electron(s, t, u, me2, gf2, mx.WeakCouplings.from_scheme("b21"))
    assert torch.allclose(flat[..., 1, 1], flat[..., 2, 2], rtol=1e-14, atol=0.0)
