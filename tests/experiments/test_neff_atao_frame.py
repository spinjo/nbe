"""MatterFrame: the closed-form eigenframe V(x, y) that carries oscillations into the march."""

import math

import pytest
import torch

from experiments.neff import mixing as mx
from experiments.neff.atao import MatterFrame

ME = 0.51099895
GF = 1.1663787e-11
NULL_ANGLES = {"sin2_th12": 0.0, "sin2_th13": 0.0, "sin2_th23": 0.0}


class _Electron:
    """The only thing MatterFrame asks of the electron: the clock and the ideal rho_e + P_e."""

    mass0 = ME

    def __init__(self, rho_ep, logx=0.0):
        self.ideal_rho_plus_P = torch.tensor([rho_ep])
        self.logx = logx
        self.tiny = torch.finfo(torch.get_default_dtype()).tiny


def _frame(rho_ep, logx=0.0, **angles):
    return MatterFrame(_Electron(rho_ep, logx), mx.Couplings(GF, **angles))


def _align(V, ref):
    """eigh fixes each column only up to a sign; flip to the reference before differencing."""
    return torch.where((V * ref).sum(dim=-2, keepdim=True) < 0, -V, V)


def test_frame_is_orthogonal_with_ascending_eigenvalues():
    """V is orthonormal and its columns are labelled by ascending eigenvalue."""
    y = torch.linspace(0.1, 20.0, 9)
    lam, V = _frame(1e-3).frame(y)
    eye = torch.eye(3).expand_as(V)
    assert torch.allclose(V.mT @ V, eye, atol=1e-12)
    assert bool((lam[..., 1:] >= lam[..., :-1]).all())


def test_the_eigenproblem_is_solved_in_float64_under_a_float32_default():
    """Eigenvector error goes as eps_mach*||H||/gap, so the frame promotes and casts back."""
    y64 = torch.linspace(0.5, 10.0, 5, dtype=torch.float64)
    want = _frame(1e-3).frame(y64)[1]
    try:
        torch.set_default_dtype(torch.float32)
        f = _frame(1e-3)
        y32 = y64.float()
        assert f.h_eff(y32).dtype == torch.float64
        lam, V = f.frame(y32)
        assert V.dtype == torch.float32
        assert torch.allclose(_align(V.double(), want), want, atol=1e-6)
    finally:
        torch.set_default_dtype(torch.float64)


def test_the_vacuum_limit_is_the_pmns_matrix():
    """At kappa -> 0 the frame is the PMNS matrix, up to column signs."""
    lam, V = _frame(0.0).frame(torch.linspace(0.1, 20.0, 7))
    assert torch.allclose(V.abs(), mx.pmns_matrix().abs().expand_as(V), atol=1e-12)


def test_the_matter_limit_pins_the_lowest_state_on_the_electron_flavour():
    """The sign of h_eff's Pi_e term: matter drags the e-like state to the lowest eigenvalue."""
    lam, V = _frame(1e12).frame(torch.tensor([5.0]))
    assert float(V[0, :, 0].abs()[0]) > 1 - 1e-12  # |V_e1| -> 1
    assert float(lam[0, 0]) < 0.0
    assert float(lam[0, 0]) < -1e3 * float(lam[0, 2].abs())  # ... by the whole matter potential


def test_sorted_labels_never_cross_over_the_whole_matter_to_vacuum_sweep():
    """No level crossings: the smallest sorted gap over the sweep is the vacuum 1-2 splitting."""
    y = torch.tensor([5.0])
    a = math.exp(0.0) / ME
    w31_vac = float(mx.DM2_31 * a**2 / (2 * y))
    rhos = torch.logspace(-12, 12, 300)
    gaps = torch.stack(
        [
            (lambda lam: (lam[..., 1:] - lam[..., :-1]).amin())(_frame(float(r)).frame(y)[0])
            for r in rhos
        ]
    )
    assert float(gaps.min()) / w31_vac == pytest.approx(mx.DM2_21 / mx.DM2_31, rel=1e-3)


def test_the_frame_turns_continuously_in_both_x_and_y():
    """A fine sweep of either the matter potential or the momentum must not make V jump."""
    y = torch.tensor([5.0])
    Vs = [_frame(float(r)).frame(y)[1][0] for r in torch.logspace(-12, 12, 600)]
    steps = [float((_align(b, a) - a).abs().max()) for a, b in zip(Vs[:-1], Vs[1:], strict=True)]
    assert max(steps) < 0.05

    ys = torch.logspace(-2, 2, 600)
    V = _frame(1e-3).frame(ys)[1]
    steps_y = (_align(V[1:], V[:-1]) - V[:-1]).abs().amax(dim=(-1, -2))
    assert float(steps_y.max()) < 0.05


def test_hellmann_feynman_every_eigenvalue_falls_with_the_matter_potential():
    """Hellmann-Feynman gives dlam_i/d(rho_e + P_e) = -y |V_ei|^2 <= 0: the spectrum falls."""
    y = torch.tensor([5.0])
    lams = torch.stack([_frame(float(r)).frame(y)[0][0] for r in torch.logspace(-12, 12, 300)])
    assert bool((lams[1:] <= lams[:-1] + 1e-30).all())


def test_the_transfer_function_reaches_the_pmns_asymptote():
    """T(a->b) = sum_i |V_ai|^2 |U_bi|^2 runs from |U_b1|^2 in matter to a symmetric stochastic
    matrix at vacuum."""
    y = torch.tensor([5.0])
    U2 = mx.pmns_matrix().square()
    assert torch.allclose(_frame(1e12).transfer(y)[0, 0], U2[:, 0], atol=1e-10)
    T = _frame(0.0).transfer(y)[0]
    assert float(T[0, 0]) == pytest.approx(0.55, abs=5e-3)
    assert torch.allclose(T.sum(dim=-1), torch.ones(3), atol=1e-12)  # a probability
    assert torch.allclose(T, T.mT, atol=1e-12)  # ... symmetric, since V = U at vacuum


def test_the_transfer_function_uses_sorted_vacuum_states_under_inverted_ordering():
    """Under inverted ordering the lowest eigenstate ends on nu_3, so T(e->e) -> |U_e3|^2 in matter
    while the vacuum asymptote stays ordering-independent."""
    y = torch.tensor([5.0])
    io = dict(dm2_31=-mx.DM2_31 + mx.DM2_21)
    U2 = mx.pmns_matrix().square()
    assert float(_frame(1e12, **io).transfer(y)[0, 0, 0]) == pytest.approx(
        float(U2[0, 2]), abs=1e-9
    )
    T = _frame(0.0, **io).transfer(y)[0]
    assert float(T[0, 0]) == pytest.approx(0.55, abs=5e-3)
    assert torch.allclose(T.sum(dim=-1), torch.ones(3), atol=1e-12)


def test_zero_mixing_angles_leave_the_frame_at_the_identity():
    """With U = 1 the matter term only pushes the e entry down, so V is the identity with no
    permutation and the three species march as independent flavours."""
    y = torch.linspace(0.1, 20.0, 9)
    for rho in (0.0, 1e-3, 1e6):
        lam, V = _frame(rho, **NULL_ANGLES).frame(y)
        assert torch.equal(V, torch.eye(3).expand_as(V))


def test_the_closed_form_frame_reproduces_eigh_over_the_whole_matter_sweep():
    """The arrowhead solve is an exact rewrite of eigh(h_eff), compared projector by projector
    because column signs are conventional."""
    f = _frame(1.53)  # rho_e + P_e at T ~ 50 MeV, in the comoving units MatterFrame reads
    for logx in (-4.605, -3.0, -2.0, 0.0, 2.0):
        f.electron.logx = logx
        y = torch.logspace(-3.0, 2.0, 41, dtype=torch.float64)
        lam, V = f.frame(y)
        ref_lam, ref_V = torch.linalg.eigh(f.h_eff(y))
        scale = f.h_eff(y).abs().amax(dim=(-2, -1))
        assert float(((lam - ref_lam) / scale[..., None]).abs().max()) < 1e-13
        P = V.mT.unsqueeze(-1) * V.mT.unsqueeze(-2)
        Q = ref_V.mT.unsqueeze(-1) * ref_V.mT.unsqueeze(-2)
        assert float((P - Q).abs().max()) < 1e-9


@pytest.mark.parametrize("scale", [1e-3, 1.0])
def test_the_self_potential_keeps_the_arrowhead_path(scale):
    """rho_nu breaks the rank-one structure, and the per-y mu-tau rotation restores it exactly --
    at a self-term worth a thousandth of the matter term and at one worth all of it."""
    torch.manual_seed(3)
    y = torch.logspace(-1.0, 1.0, 32, dtype=torch.float64)
    m = torch.randn(3, 3, dtype=torch.float64)
    rho_nu = scale * 1e-3 * (m + m.T) / (m + m.T).norm()
    f = MatterFrame(_Electron(1e-3, 0.0), mx.Couplings(GF), rho_nu_fn=lambda: rho_nu[None])
    f.refresh_rho_nu()
    lam, V = f.frame(y)
    ref_lam, ref_V = torch.linalg.eigh(f.h_eff(y))
    assert torch.allclose(lam, ref_lam, rtol=1e-12)
    # projectors, so the column-sign convention is not part of the comparison
    P = torch.einsum("...ai,...bi->...iab", V, V)
    Q = torch.einsum("...ai,...bi->...iab", ref_V, ref_V)
    assert float((P - Q).abs().max()) < 1e-12
    # ... and the potential is actually felt: dropping it moves the spectrum
    plain, _ = MatterFrame(_Electron(1e-3, 0.0), mx.Couplings(GF)).frame(y)
    assert float((plain - lam).abs().max()) > 0.0


@pytest.mark.parametrize("n", [1, 64])
def test_the_self_potential_broadcasts_over_any_momentum_grid(n):
    """The cached rho_nu is one matrix and the per-y rotation carries the y-dependence, so no
    momentum-grid length is special."""
    rho_nu = 1e-4 * torch.tensor([[2.0, 1.0, -0.5], [1.0, -1.0, 0.3], [-0.5, 0.3, -1.0]])
    f = MatterFrame(_Electron(1e-3, 0.0), mx.Couplings(GF), rho_nu_fn=lambda: rho_nu[None])
    f.refresh_rho_nu()
    y = torch.logspace(-1.0, 1.0, n, dtype=torch.float64)
    lam, V = f.frame(y)
    assert lam.shape == (n, 3) and V.shape == (n, 3, 3)
    assert torch.allclose(lam, torch.linalg.eigvalsh(f.h_eff(y)), rtol=1e-12)


def test_the_self_potential_is_traceless_and_gated_below_the_floor():
    """Only the traceless part of rho_nu acts, and below rho_nu_floor even that is dropped."""
    y = torch.logspace(-1.0, 1.0, 16, dtype=torch.float64)
    pure_trace = 3.7 * torch.eye(3, dtype=torch.float64)
    f = MatterFrame(_Electron(1e-3, 0.0), mx.Couplings(GF), rho_nu_fn=lambda: pure_trace[None])
    f.refresh_rho_nu()
    assert f.rho_nu_split == pytest.approx(0.0, abs=1e-15)
    plain, _ = MatterFrame(_Electron(1e-3, 0.0), mx.Couplings(GF)).frame(y)
    assert torch.allclose(f.frame(y)[0], plain, rtol=1e-14)
    tilt = pure_trace + 1e-8 * torch.diag(torch.tensor([1.0, -1.0, 0.0], dtype=torch.float64))
    gated = MatterFrame(
        _Electron(1e-3, 0.0), mx.Couplings(GF), rho_nu_fn=lambda: tilt[None], rho_nu_floor=1e-6
    )
    gated.refresh_rho_nu()
    assert gated._rho_nu is None  # 1.3e-9 of the trace: below the floor
    live = MatterFrame(
        _Electron(1e-3, 0.0), mx.Couplings(GF), rho_nu_fn=lambda: tilt[None], rho_nu_floor=1e-12
    )
    live.refresh_rho_nu()
    assert live._rho_nu is not None
    # the trace is gone: what is left is roundoff on the 3.7 that went in
    assert float(live._rho_nu.diagonal(dim1=-2, dim2=-1).sum().abs()) < 1e-14
    assert float((live.frame(y)[0] - gated.frame(y)[0]).abs().max()) > 0.0


def test_the_arrowhead_reduction_is_a_similarity_that_fixes_the_matter_axis():
    """The reduction is an orthogonal similarity that leaves Pi_e alone and sorts the poles."""
    # that is what lets the frame skip eigh: the matter potential still only moves the head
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
