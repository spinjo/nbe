"""The measured neutrino and weak inputs behind the QKE: PMNS angles, mass ordering, couplings."""

import math

import pytest
import torch

from experiments.neff import mixing as mx


def _mandelstams(batch, seed):
    gen = torch.Generator().manual_seed(seed)
    s = 3.0 + torch.rand(batch, generator=gen, dtype=torch.float64)
    t = -torch.rand(batch, generator=gen, dtype=torch.float64)
    me2, gf2 = 0.26, 1.36e-22  # the W maps take the comoving scalars, not batched fields
    u = 2 * me2 - s - t
    return s, t, u, me2, gf2


def test_pmns_is_orthogonal_and_matches_pdg_entries():
    """The PMNS matrix is orthogonal and its entries follow the PDG parametrisation."""
    u = mx.pmns_matrix(**{"dtype": torch.float64})
    assert torch.allclose(u @ u.T, torch.eye(3, dtype=torch.float64), atol=1e-14)
    s12, s13, s23 = (math.sqrt(v) for v in (mx.SIN2_TH12, mx.SIN2_TH13, mx.SIN2_TH23))
    c12, c13, c23 = (math.sqrt(1 - v) for v in (mx.SIN2_TH12, mx.SIN2_TH13, mx.SIN2_TH23))
    assert u[0, 0].item() == pytest.approx(c12 * c13, rel=1e-12)
    assert u[0, 2].item() == pytest.approx(s13, rel=1e-12)
    assert u[1, 2].item() == pytest.approx(s23 * c13, rel=1e-12)
    assert u[2, 2].item() == pytest.approx(c23 * c13, rel=1e-12)


def test_vacuum_matrix_has_the_nufit_offdiagonal_scale():
    """The vacuum term is symmetric and its off-diagonal entries sit at the NuFIT scales."""
    # quoted in eV^2 while the module works in MeV^2; the 5% window is a scale, not a fit
    vac = mx.vacuum_matrix(dtype=torch.float64) * 1e12
    assert torch.allclose(vac, vac.T, atol=1e-18)
    assert vac[0, 1].item() == pytest.approx(2.79e-4, rel=0.05)
    assert vac[0, 2].item() == pytest.approx(2.46e-4, rel=0.05)
    assert vac[1, 2].item() == pytest.approx(1.20e-3, rel=0.05)


def test_the_mass_ordering_follows_nufits_dm2_3l_convention():
    """The ordering flag has to be a bool, and it flips the sign of the m3 vacuum entries."""
    with pytest.raises(AssertionError, match="inverted_ordering"):
        mx.dm2_31("inverted")  # a truthy string would otherwise select the inverted ordering
    assert mx.dm2_31(True) < 0.0 < mx.dm2_31(False)
    no = mx.vacuum_matrix(dm2_31=mx.dm2_31(False), dtype=torch.float64)
    io = mx.vacuum_matrix(dm2_31=mx.dm2_31(True), dtype=torch.float64)
    assert float(no[2, 2]) > 0.0 > float(io[2, 2])


def test_the_couplings_are_bennetts_table_1_with_the_cc_term_on_nu_e():
    """The hardcoded vertex is what the retired scalar (gV, gA) = (-0.040, -0.506) path expressed:
    one NC pair for every flavour, g_L = (gV + gA)/2 and g_R = (gV - gA)/2, plus the charged
    current on nu_e. Three decimals, as Bennett 2012.02726 Table 1 quotes them."""
    g_l, g_r = 0.5 * (-0.040 + -0.506), 0.5 * (-0.040 - -0.506)
    assert mx.WEAK.g_l == pytest.approx((g_l + 1.0, g_l, g_l), abs=1e-15)
    assert mx.WEAK.g_r == pytest.approx((g_r, g_r, g_r), abs=1e-15)
    # and as printed: Table 1's g_L, g~_L, g_R in eq. A.7's diag(g_L, g~_L, g~_L), g_R * 1
    assert (mx.G_L, mx.G_R) == ((0.727, -0.273, -0.273), (0.233, 0.233, 0.233))


def test_a_merged_species_needs_its_flavours_to_share_a_vertex():
    """nu_x bundles nu_mu and nu_tau behind one f, which is only the same physics if their vertex
    is the same -- so the bundle asserts degeneracy instead of averaging over it."""
    ll, rr, lr = mx.WEAK.bilinears((1, 2))
    assert (ll, rr, lr) == pytest.approx(mx.WEAK.bilinears((1,)), rel=1e-15)
    # every bundle is a diagonal cell of the (3, 3) maps the matrix path uses
    maps = mx.WEAK.matrices(dtype=torch.float64)
    for a in range(3):
        got = mx.WEAK.bilinears((a,))
        assert got == pytest.approx(tuple(float(m[a, a]) for m in maps), rel=1e-15)
    split = mx.WeakCouplings((0.72, -0.27, -0.26), (0.23, 0.23, 0.24))
    with pytest.raises(AssertionError, match="share a vertex"):
        split.bilinears((1, 2))


def test_the_w_map_carries_a_per_flavour_coupling():
    """The (3, 3) W map reads g_L, g_R per flavour, so a swapped flavour index would show up. The
    shipped vertex is flavour-blind for mu/tau, which is why the split case is built by hand."""
    s, t, u, me2, gf2 = _mandelstams(4, seed=31)
    split = mx.WeakCouplings((0.72, -0.27, -0.26), (0.23, 0.23, 0.24))
    w = mx.w_nu_electron(s, t, u, me2, gf2, split)
    # atol=0: the weights are O(1e-20), so the default absolute tolerance would pass anything
    assert not torch.allclose(w[..., 1, 1], w[..., 2, 2], rtol=1e-6, atol=0.0)
    assert torch.allclose(w[..., 1, 1], w[..., 2, 2], rtol=5e-2)  # but the two stay close
    flat = mx.w_nu_electron(s, t, u, me2, gf2, mx.WEAK)
    assert torch.allclose(flat[..., 1, 1], flat[..., 2, 2], rtol=1e-14, atol=0.0)
