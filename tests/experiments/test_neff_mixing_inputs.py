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


def test_b21_scheme_reproduces_the_archived_scalar_couplings_exactly():
    """The b21 scheme is the flavour-blind (gV, gA) pair with the CC term on nu_e, exactly."""
    legacy = mx.WeakCouplings.from_gv_ga(-0.040, -0.506)
    b21 = mx.WeakCouplings.from_scheme("b21")
    assert legacy.g_l == pytest.approx(b21.g_l, abs=1e-15)
    assert legacy.g_r == pytest.approx(b21.g_r, abs=1e-15)


def test_the_hill_tomalak_running_moves_nu_e_alone():
    """Running the vector coupling from m_mu to m_e shifts nu_e down and leaves the rest put."""
    mmu, me = (mx.WeakCouplings.from_scheme(s) for s in ("ht_mmu", "ht_me"))
    assert me.g_l[0] - mmu.g_l[0] < 0.0
    assert me.g_r[0] - mmu.g_r[0] < 0.0
    assert me.g_l[0] - mmu.g_l[0] == pytest.approx(me.g_r[0] - mmu.g_r[0], rel=1e-12)
    for a in (1, 2):
        assert abs(me.g_l[a] - mmu.g_l[a]) < 3e-4 and abs(me.g_r[a] - mmu.g_r[a]) < 3e-4


def test_the_hadronic_shift_is_one_common_move_of_all_six_coefficients():
    """The hadronic uncertainty is one shift of sin^2 th_W(0): all six coefficients move alike."""
    base = mx.WeakCouplings.from_scheme("ht_me")
    up = mx.WeakCouplings.from_scheme("ht_me", shift=mx.HT_HADRONIC_SIGMA)
    for a in range(3):
        assert up.g_l[a] - base.g_l[a] == pytest.approx(mx.HT_HADRONIC_SIGMA, abs=1e-12)
        assert up.g_r[a] - base.g_r[a] == pytest.approx(mx.HT_HADRONIC_SIGMA, abs=1e-12)

    def rate(c, a):  # the m_e -> 0 rate weight of flavour a
        return c.g_l[a] ** 2 + c.g_r[a] ** 2

    assert rate(up, 0) > rate(base, 0)  # the two flavours respond with opposite sign
    assert rate(up, 1) < rate(base, 1)


def test_a_flavour_dependent_g_r_is_what_the_general_w_map_adds():
    """The W map carries a per-flavour g_R, so nu_tau does not inherit nu_mu's rate."""
    s, t, u, me2, gf2 = _mandelstams(4, seed=31)
    w = mx.w_nu_electron(s, t, u, me2, gf2, mx.WeakCouplings.from_scheme("ht_me"))
    # atol=0: the weights are O(1e-20), so the default absolute tolerance would pass anything
    assert not torch.allclose(w[..., 1, 1], w[..., 2, 2], rtol=1e-6, atol=0.0)
    assert torch.allclose(w[..., 1, 1], w[..., 2, 2], rtol=5e-3)  # but the two stay close
    flat = mx.w_nu_electron(s, t, u, me2, gf2, mx.WeakCouplings.from_scheme("b21"))
    assert torch.allclose(flat[..., 1, 1], flat[..., 2, 2], rtol=1e-14, atol=0.0)
