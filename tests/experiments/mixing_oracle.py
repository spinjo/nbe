"""Reference QKE collision kernels transcribed from the printed equations, for the tests."""

import torch


def _trace_map(Y):
    """T[Y] = Y + Tr[Y]*1 (eqs. 145/152)."""
    return Y + Y.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None] * torch.eye(3, dtype=Y.dtype)


def _anticommutator(A, B):
    return A @ B + B @ A


def _tilde(F):
    return torch.eye(3, dtype=F.dtype, device=F.device) - F


def _tr(Y):
    return Y.transpose(-1, -2)


def kernels_nu_electron(F3, f2, f4, w):
    """Gain/loss kernels of the merged nu e^pm elastic process (eqs. 121/122, 128/129)."""
    k_g = ((1.0 - f2) * f4)[..., None, None] * (w * F3)
    k_l = (f2 * (1.0 - f4))[..., None, None] * (w * _tilde(F3))
    return k_g, k_l


def kernels_nu_annihilation(F2, f3, f4, w):
    """nu nubar -> e^- e^+ (eqs. 135/136); the transposes carry the antineutrino leg (eq. 137)."""
    k_g = (f3 * f4)[..., None, None] * (w * _tr(_tilde(F2)))
    k_l = ((1.0 - f3) * (1.0 - f4))[..., None, None] * (w * _tr(F2))
    return k_g, k_l


def kernels_nu_self(F2, F3, F4, pref):
    """nu nu -> nu nu (eqs. 143/144), pref = 8 G_F^2 s^2."""
    p = pref[..., None, None]
    F2t, F3t, F4t = (_tilde(X) for X in (F2, F3, F4))
    k_g = p * (F3 @ _trace_map(F2t @ F4) + F4 @ _trace_map(F2t @ F3))
    k_l = p * (F3t @ _trace_map(F2 @ F4t) + F4t @ _trace_map(F2 @ F3t))
    return k_g, k_l


def kernels_nu_pair(F2, F3, F4, pref):
    """nu nubar -> nu nubar (eqs. 150/151), pref = 8 G_F^2 u^2; legs 2 and 4 are antineutrinos."""
    p = pref[..., None, None]
    F2t, F3t, F4t = (_tilde(X) for X in (F2, F3, F4))
    k_g = p * (_trace_map(_tr(F2t) @ _tr(F4)) @ F3 + _trace_map(F3 @ _tr(F4)) @ _tr(F2t))
    k_l = p * (_trace_map(_tr(F2) @ _tr(F4t)) @ F3t + _trace_map(F3t @ _tr(F4t)) @ _tr(F2))
    return k_g, k_l


def collision(k_g, k_l, F1):
    """C = 1/2 {K_G, Ftilde_1} - 1/2 {K_L, F_1} (eq. 103, without the 1/(2E1) and S^(p))."""
    return 0.5 * (_anticommutator(k_g, _tilde(F1)) - _anticommutator(k_l, F1))
