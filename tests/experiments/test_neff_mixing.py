"""experiments/neff/mixing.py: the measured inputs and the QKE collision kernels."""

import math

import pytest
import torch

from experiments.neff import mixing as mx
from tests.experiments import mixing_oracle as oracle
from tests.experiments.conftest import mandelstams, random_density


def test_pmns_orthogonal_with_pdg_entries():
    u = mx.pmns_matrix(dtype=torch.float64)
    assert torch.allclose(u @ u.T, torch.eye(3, dtype=torch.float64), atol=1e-14)
    s12, s13, s23 = (math.sqrt(v) for v in (mx.SIN2_TH12, mx.SIN2_TH13, mx.SIN2_TH23))
    c12, c13, c23 = (math.sqrt(1 - v) for v in (mx.SIN2_TH12, mx.SIN2_TH13, mx.SIN2_TH23))
    assert u[0, 0].item() == pytest.approx(c12 * c13, rel=1e-12)
    assert u[0, 2].item() == pytest.approx(s13, rel=1e-12)
    assert u[1, 2].item() == pytest.approx(s23 * c13, rel=1e-12)
    assert u[2, 2].item() == pytest.approx(c23 * c13, rel=1e-12)


def test_couplings_are_bennett_table_1():
    """(gV, gA) = (-0.040, -0.506) for every flavour, plus the charged current on nu_e."""
    g_l, g_r = 0.5 * (-0.040 + -0.506), 0.5 * (-0.040 - -0.506)
    assert mx.WEAK.g_l == pytest.approx((g_l + 1.0, g_l, g_l), abs=1e-15)
    assert mx.WEAK.g_r == pytest.approx((g_r, g_r, g_r), abs=1e-15)
    assert (mx.G_L, mx.G_R) == ((0.727, -0.273, -0.273), (0.233, 0.233, 0.233))


def test_species_bilinears_are_flavour_map_diagonal():
    """nu_x bundles mu and tau, which is only one species if they share a vertex."""
    ll, rr, lr = mx.WEAK.bilinears((1, 2))
    assert (ll, rr, lr) == pytest.approx(mx.WEAK.bilinears((1,)), rel=1e-15)
    maps = mx.WEAK.matrices(dtype=torch.float64)
    for a in range(3):
        got = mx.WEAK.bilinears((a,))
        assert got == pytest.approx(tuple(float(m[a, a]) for m in maps), rel=1e-15)


def test_w_map_carries_per_flavour_coupling():
    """The shipped vertex is mu/tau-blind, so a split one is built by hand."""
    s, t, u, me2, gf2 = mandelstams(4, seed=31)
    split = mx.WeakCouplings((0.72, -0.27, -0.26), (0.23, 0.23, 0.24))
    w = mx.flavour_map(mx.nu_electron_weight, s, t, u, me2, gf2, split)
    # atol=0: the weights are O(1e-20), so the default absolute tolerance would pass anything
    assert not torch.allclose(w[..., 1, 1], w[..., 2, 2], rtol=1e-6, atol=0.0)
    assert torch.allclose(w[..., 1, 1], w[..., 2, 2], rtol=5e-2)
    flat = mx.flavour_map(mx.nu_electron_weight, s, t, u, me2, gf2, mx.WEAK)
    assert torch.allclose(flat[..., 1, 1], flat[..., 2, 2], rtol=1e-14, atol=0.0)


PROCESSES = ["electron", "annihilation", "self", "pair"]


def _collision(k_g, k_l, F1):
    gain, loss = mx.collision_gain_loss(k_g, k_l, F1)
    return gain - loss


def _kernel_inputs(process, B=6):
    if process in ("self", "pair"):
        F2, F3, F4 = (random_density(B, seed=s) for s in (6, 7, 8))
        return (F2, F3, F4, torch.rand(B, dtype=torch.float64) + 0.5)
    weight, seeds = {
        "electron": (mx.nu_electron_weight, (11, 1, 2)),
        "annihilation": (mx.nu_annihilation_weight, (12, 4, 5)),
    }[process]
    w = mx.flavour_map(weight, *mandelstams(B, seed=seeds[0]), mx.WEAK)
    F = random_density(B, seed=seeds[1])
    gen = torch.Generator().manual_seed(seeds[2])
    fa, fb = (torch.rand(B, generator=gen, dtype=torch.float64) * 0.8 for _ in range(2))
    return (F, fa, fb, w)


@pytest.mark.parametrize("process", PROCESSES)
def test_kernels_and_collision_match_printed_equations(process):
    args = _kernel_inputs(process)
    name = f"kernels_nu_{process}"
    got, ref = getattr(mx, name)(*args), getattr(oracle, name)(*args)
    for k, k_ref in zip(got, ref, strict=True):
        assert torch.allclose(k, k_ref, atol=1e-14 * k_ref.abs().max().clamp(min=1e-30))
    F1 = random_density(6, seed=12)
    C, C_ref = _collision(*got, F1), oracle.collision(*ref, F1)
    scale = C_ref.abs().max()
    assert torch.allclose(C, C_ref, atol=1e-13 * scale)
    assert torch.allclose(C, C.mT, atol=1e-13 * scale)


@pytest.mark.parametrize("process", PROCESSES)
def test_detailed_balance_at_common_temperature(process):
    """Pins the tilde conventions and the gain/loss assignment independently of the paper."""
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

    ks = {
        "electron": lambda: mx.kernels_nu_electron(F[2], f[:, 1], f[:, 3], w),
        "annihilation": lambda: mx.kernels_nu_annihilation(F[1], f[:, 2], f[:, 3], w),
        "self": lambda: mx.kernels_nu_self(F[1], F[2], F[3], pref),
        "pair": lambda: mx.kernels_nu_pair(F[1], F[2], F[3], pref),
    }[process]()
    # the cancellation is between gain and loss, so measure it against their scale
    scale = max(float(k.abs().max()) for k in ks)
    assert float(_collision(*ks, F[0]).abs().max()) < 1e-14 * scale
