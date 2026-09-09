"""The real/imaginary-split QKE collision kernels against a slow complex reference."""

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


def _collision(*kernels_and_state):
    """Re/Im of the collision integrand: the gain/loss split differenced (eqs. 116/117)."""
    re_g, im_g, re_l, im_l = mx.collision_gain_loss(*kernels_and_state)
    return re_g - re_l, None if im_g is None else im_g - im_l


def _split(F):
    F = F if F.is_complex() else F.to(torch.complex128)
    return F.real.clone(), F.imag.clone()


def _mandelstams(batch, seed):
    gen = torch.Generator().manual_seed(seed)
    s = 3.0 + torch.rand(batch, generator=gen, dtype=torch.float64)
    t = -torch.rand(batch, generator=gen, dtype=torch.float64)
    me2, gf2 = 0.26, 1.36e-22  # the W maps take the comoving scalars, not batched fields
    u = 2 * me2 - s - t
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
    """The split nu e^pm elastic kernels reproduce the unsplit complex reference."""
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
    """The split nu nubar -> e^- e^+ kernels reproduce the unsplit complex reference."""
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
    """The split nu nu -> nu nu kernels reproduce the unsplit complex reference."""
    B = 6
    F2, F3, F4 = (_random_state(B, seed=s) for s in (6, 7, 8))
    pref = torch.rand(B, dtype=torch.float64) + 0.5
    got = mx.kernels_nu_self(*_split(F2), *_split(F3), *_split(F4), pref)
    ref = oracle.kernels_nu_self_complex(F2, F3, F4, pref)
    _assert_kernels_match(*got, *ref)


def test_nu_pair_kernels_match_the_complex_reference():
    """The split nu nubar -> nu nubar kernels reproduce the unsplit complex reference."""
    B = 6
    F2, F3, F4 = (_random_state(B, seed=s) for s in (9, 10, 11))
    pref = torch.rand(B, dtype=torch.float64) + 0.5
    got = mx.kernels_nu_pair(*_split(F2), *_split(F3), *_split(F4), pref)
    ref = oracle.kernels_nu_pair_complex(F2, F3, F4, pref)
    _assert_kernels_match(*got, *ref)


def test_collision_split_matches_the_complex_assembly_and_is_hermitian():
    """The assembled collision term matches the complex assembly and comes back Hermitian."""
    B = 6
    F1, F2, F3, F4 = (_random_state(B, seed=s) for s in (12, 13, 14, 15))
    pref = torch.rand(B, dtype=torch.float64) + 0.5
    re_g, im_g, re_l, im_l = mx.kernels_nu_self(*_split(F2), *_split(F3), *_split(F4), pref)
    re, im = _collision(re_g, im_g, re_l, im_l, *_split(F1))
    k_g, k_l = oracle.kernels_nu_self_complex(F2, F3, F4, pref)
    ref = oracle.collision_complex(k_g, k_l, F1)
    scale = ref.abs().max()
    assert torch.allclose(re, ref.real, atol=1e-13 * scale)
    assert torch.allclose(im, ref.imag, atol=1e-13 * scale)
    # Hermitian, i.e. exactly representable in the 9-component layout
    assert torch.allclose(re, re.transpose(-1, -2), atol=1e-13 * scale)
    assert torch.allclose(im, -im.transpose(-1, -2), atol=1e-13 * scale)


@pytest.mark.parametrize("process", ["electron", "annihilation", "self", "pair"])
def test_detailed_balance_kills_every_kernel_at_a_common_temperature(process):
    """Fermi-Dirac at one temperature with E1+E2 = E3+E4 makes gain and loss cancel exactly."""
    # this pins the tilde conventions and the gain/loss assignment independently of the pdf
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
    re, im = _collision(*ks, *_split(F[0]))
    # the cancellation is between the gain and loss kernels, so measure it against their scale
    scale = max(float(k.abs().max()) for k in ks)
    assert float(re.abs().max()) < 1e-14 * scale
    assert float(im.abs().max()) < 1e-14 * scale


def _real_state(batch, seed):
    """A PSD real-symmetric F, i.e. what ATAO's V diag(f) V^T always is."""
    gen = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(batch, 3, 3, generator=gen, dtype=torch.float64))
    f = torch.rand(batch, 3, generator=gen, dtype=torch.float64)
    return q @ torch.diag_embed(f) @ q.mT


@pytest.mark.parametrize("process", ["electron", "annihilation", "self", "pair"])
def test_none_imaginary_part_matches_an_explicit_zero(process):
    """Passing None for the imaginary part changes no answer; it only skips multiplying zeros."""
    # ATAO runs at delta_CP = 0, where every leg's F is real symmetric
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

    re, im = _collision(*fast, F[0], None)
    re_ref, _ = _collision(*want, F[0], zero[0])
    assert im is None
    assert torch.allclose(re, re_ref, rtol=0, atol=1e-15 * float(re_ref.abs().max()))

    split = mx.collision_gain_loss(*fast, F[0], None)
    split_ref = mx.collision_gain_loss(*want, F[0], zero[0])
    assert split[1] is None and split[3] is None  # Im[gain], Im[loss] carried through as None
    for got, ref in zip(split[::2], split_ref[::2], strict=True):
        assert torch.allclose(got, ref, rtol=0, atol=1e-15 * float(ref.abs().max()))
