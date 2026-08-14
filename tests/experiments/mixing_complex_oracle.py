"""Complex-valued reference kernels for the neutrino QKE collision terms.

An independent, unsplit implementation of the same equations `experiments/neff/mixing.py` evaluates
in its real/imaginary split. Test-only: nothing in beans/ or experiments/ imports it.
"""

import torch

from experiments.neff.mixing import _trace_map, anticommutator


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
