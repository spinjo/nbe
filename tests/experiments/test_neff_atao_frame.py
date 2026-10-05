"""MatterFrame and its closed-form arrowhead eigensolver."""

import math

import pytest
import torch

from experiments.neff import mixing as mx
from experiments.neff.adiabatic_mixing import (
    MatterFrame,
    arrowhead_eigh,
    arrowhead_reduction,
    scale_factor,
)
from tests.experiments.conftest import GF, ME, NULL_ANGLES


class _Electron:
    """The only thing MatterFrame asks of the electron: the clock and the ideal rho_e + P_e."""

    mass0 = ME

    def __init__(self, rho_ep, logx=0.0):
        self.ideal_rho_plus_P = torch.tensor([rho_ep])
        self.logx = logx
        self.tiny = torch.finfo(torch.get_default_dtype()).tiny


def _frame(rho_ep, logx=0.0, **angles):
    return MatterFrame(_Electron(rho_ep, logx), mx.Couplings(GF, **angles))


def _h_eff(frame, y):
    e = frame.electron
    a = scale_factor(e)
    vac = frame.couplings.vacuum(a, dtype=torch.float64, device=y.device)
    H = mx.h_eff(y.double(), vac, e.ideal_rho_plus_P.double(), frame.couplings.c_w(a), y_min=e.tiny)
    return 0.5 * (H + H.mH)


def _align(V, ref):
    """eigh fixes each column only up to a sign; flip to the reference before differencing."""
    return torch.where((V * ref).sum(dim=-2, keepdim=True) < 0, -V, V)


def test_vacuum_limit_is_pmns():
    lam, V = _frame(0.0).frame(torch.linspace(0.1, 20.0, 7))
    assert torch.allclose(V.abs(), mx.pmns_matrix().abs().expand_as(V), atol=1e-12)


def test_matter_limit_pins_lowest_state_on_nu_e():
    """Checks the sign of h_eff's Pi_e term."""
    lam, V = _frame(1e12).frame(torch.tensor([5.0]))
    assert float(V[0, :, 0].abs()[0]) > 1 - 1e-12
    assert float(lam[0, 0]) < 0.0
    assert float(lam[0, 0]) < -1e3 * float(lam[0, 2].abs())


def test_matter_to_vacuum_sweep_is_continuous_and_uncrossed():
    """No label crossing (min gap = vacuum 1-2), no jump in V, Hellmann-Feynman monotone fall."""
    y = torch.tensor([5.0])
    frames = [_frame(float(r)).frame(y) for r in torch.logspace(-12, 12, 600)]
    lams = torch.stack([lam[0] for lam, _ in frames])
    Vs = [V[0] for _, V in frames]

    w31_vac = float(mx.DM2_31 * (math.exp(0.0) / ME) ** 2 / (2 * y))
    gaps = (lams[:, 1:] - lams[:, :-1]).amin(dim=-1)
    assert float(gaps.min()) / w31_vac == pytest.approx(mx.DM2_21 / mx.DM2_31, rel=1e-3)
    assert bool((lams[1:] <= lams[:-1] + 1e-30).all())
    steps = [float((_align(b, a) - a).abs().max()) for a, b in zip(Vs[:-1], Vs[1:], strict=True)]
    assert max(steps) < 0.05

    V = _frame(1e-3).frame(torch.logspace(-2, 2, 600))[1]
    steps_y = (_align(V[1:], V[:-1]) - V[:-1]).abs().amax(dim=(-1, -2))
    assert float(steps_y.max()) < 0.05


@pytest.mark.parametrize("inverted", [False, True], ids=["normal", "inverted"])
def test_transfer_function_matter_and_vacuum_limits(inverted):
    """Matter: T(e->b) = |U_b l|^2 for the lowest state l (nu_3 under IO); vacuum: stochastic."""
    y = torch.tensor([5.0])
    io = dict(dm2_31=-mx.DM2_31 + mx.DM2_21) if inverted else {}
    U2 = mx.pmns_matrix().square()
    lowest = 2 if inverted else 0
    assert torch.allclose(_frame(1e12, **io).transfer(y)[0, 0], U2[:, lowest], atol=1e-9)
    T = _frame(0.0, **io).transfer(y)[0]
    assert float(T[0, 0]) == pytest.approx(0.55, abs=5e-3)
    assert torch.allclose(T.sum(dim=-1), torch.ones(3), atol=1e-12)
    assert torch.allclose(T, T.mT, atol=1e-12)


def test_zero_angles_leave_frame_at_identity():
    y = torch.linspace(0.1, 20.0, 9)
    for rho in (0.0, 1e-3, 1e6):
        lam, V = _frame(rho, **NULL_ANGLES).frame(y)
        assert torch.equal(V, torch.eye(3).expand_as(V))


def test_closed_form_frame_matches_eigh():
    """Compared projector by projector, since column signs are conventional."""
    f = _frame(1.53)  # rho_e + P_e at T ~ 50 MeV
    for logx in (-4.605, -3.0, -2.0, 0.0, 2.0):
        f.electron.logx = logx
        y = torch.logspace(-3.0, 2.0, 41, dtype=torch.float64)
        lam, V = f.frame(y)
        H = _h_eff(f, y)
        ref_lam, ref_V = torch.linalg.eigh(H)
        scale = H.abs().amax(dim=(-2, -1))
        assert float(((lam - ref_lam) / scale[..., None]).abs().max()) < 1e-13
        P = V.mT.unsqueeze(-1) * V.mT.unsqueeze(-2)
        Q = ref_V.mT.unsqueeze(-1) * ref_V.mT.unsqueeze(-2)
        assert float((P - Q).abs().max()) < 1e-9


def test_arrowhead_reduction_fixes_matter_axis():
    """Leaving Pi_e alone is what lets the frame skip eigh: matter only moves the head."""
    for angles, dm in (
        ({}, {}),
        (NULL_ANGLES, {}),
        ({}, dict(dm2_31=-2.49e-15)),
    ):
        vac = mx.vacuum_matrix(angles=angles or None, **dm, dtype=torch.float64)
        R, head, z, s = arrowhead_reduction(vac)
        arrow = R.mT @ vac @ R
        assert torch.allclose(R.mT @ R, torch.eye(3, dtype=torch.float64), atol=1e-15)
        assert torch.allclose(R[0], torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64), atol=0)
        assert torch.allclose(R[:, 0], torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64), atol=0)
        scale = float(vac.abs().max())
        assert abs(float(arrow[1, 2])) < 1e-15 * scale
        assert float(s[0]) <= float(s[1])
        assert abs(float(head) - float(arrow[0, 0])) == 0.0
        assert torch.allclose(z, torch.stack([arrow[0, 1], arrow[0, 2]]), atol=0)


def _arrowhead(a, z, s):
    a, z, s = (torch.as_tensor(t, dtype=torch.float64) for t in (a, z, s))
    z, s = z.expand(*a.shape, 2), s.expand(*a.shape, 2)
    zero = torch.zeros_like(a)
    return torch.stack(
        [
            torch.stack([a, z[..., 0], z[..., 1]], dim=-1),
            torch.stack([z[..., 0], s[..., 0], zero], dim=-1),
            torch.stack([z[..., 1], zero, s[..., 1]], dim=-1),
        ],
        dim=-2,
    )


def _f64(*values):
    return torch.tensor(values, dtype=torch.float64)


def _randn(n, seed):
    return torch.randn(n, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


# built at import time, so the dtype is spelled out: the fp64 fixture has not run yet
Z, S = _f64(0.7, -0.4), _f64(-0.3, 1.9)


@pytest.mark.parametrize(
    "head, z, s, tol",
    [
        (_randn(500, 0), Z, S, 1e-14),
        (-torch.logspace(0, 14, 500, dtype=torch.float64), Z, S, 1e-14),
        (torch.full((5,), -0.3, dtype=torch.float64), Z, S, 1e-14),  # head exactly on a pole
        (torch.zeros(3, dtype=torch.float64), Z, S, 1e-14),
        (_randn(200, 3), _f64(0.0, -0.4), S, 1e-10),  # half-deflated
        (_randn(200, 3), _f64(0.7, 0.0), S, 1e-10),
        (_randn(200, 4), Z, _f64(1.0, 1.0), 1e-14),  # a repeated pole, not a repeated eigenvalue
    ],
)
def test_arrowhead_eigh_solves_eigenproblem(head, z, s, tol):
    mu, V = arrowhead_eigh(head, z, s)
    M = _arrowhead(head, z, s)
    scale = M.abs().amax(dim=(-2, -1)).clamp(min=1e-300)
    res = (M @ V - V * mu.unsqueeze(-2)).abs().amax(dim=(-2, -1)) / scale
    orth = (V.mT @ V - torch.eye(3, dtype=M.dtype)).abs().amax(dim=(-2, -1))
    assert float(res.max()) < tol and float(orth.max()) < tol
    assert bool((mu[..., 1:] >= mu[..., :-1]).all())


def test_deflated_arrowhead_returns_identity():
    head = -torch.rand(9, dtype=torch.float64) * 10.0
    mu, V = arrowhead_eigh(head, _f64(0.0, 0.0), _f64(1.0, 2.0))
    assert torch.equal(V, torch.eye(3, dtype=torch.float64).expand_as(V))
    assert torch.allclose(
        mu, torch.stack([head, torch.ones_like(head), 2 * torch.ones_like(head)], -1)
    )


def test_column_signs_never_flip_over_matter_sweep():
    """The frame-rate finite difference must never see a sign flip."""
    head = -torch.logspace(-6, 12, 400, dtype=torch.float64)
    _, V = arrowhead_eigh(head, Z, S)
    assert bool((V[:, 0, :].sign() == 1.0).all())
    assert float((V[1:] - V[:-1]).abs().max()) < 0.5
