"""The ATAO frame V(x, y) -- the ONE place oscillations and matter effects enter the march.

No Monte Carlo here: V is a closed-form function of H_eff, so every claim about it (limits,
continuity, no level crossings, the transfer function) is a cheap exact check.
The vacuum transfer asymptote is also the sign/normalisation test on `mx.h_eff`.
"""

import math

import pytest
import torch

from experiments.neff import atao
from experiments.neff import mixing as mx
from experiments.neff.atao import MatterFrame

ME = 0.51099895
GF = 1.1663787e-11
NULL_ANGLES = {"sin2_th12": 0.0, "sin2_th13": 0.0, "sin2_th23": 0.0}


class _Electron:
    """The only thing MatterFrame asks of the electron: the clock and rho_e + P_e."""

    mass0 = ME

    def __init__(self, rho_ep, logx=0.0):
        self.rho_ep = rho_ep
        self.logx = logx
        self.tiny = torch.finfo(torch.get_default_dtype()).tiny

    def get_energy_density(self):
        return torch.tensor([self.rho_ep])

    def get_pressure_density(self):
        return torch.zeros(1)


def _frame(rho_ep, logx=0.0, **angles):
    return MatterFrame(_Electron(rho_ep, logx), mx.Couplings(GF, **angles))


def _align(V, ref):
    """eigh fixes each column only up to a sign; flip to the reference before differencing."""
    return torch.where((V * ref).sum(dim=-2, keepdim=True) < 0, -V, V)


def test_frame_is_orthogonal_with_ascending_eigenvalues():
    y = torch.linspace(0.1, 20.0, 9)
    lam, V = _frame(1e-3).frame(y)
    eye = torch.eye(3).expand_as(V)
    assert torch.allclose(V.mT @ V, eye, atol=1e-12)
    assert bool((lam[..., 1:] >= lam[..., :-1]).all())


def test_the_eigenproblem_is_solved_in_float64_under_a_float32_default():
    """Eigenvector error is eps_mach*||H||/gap and the spectrum spans ~1e6 gaps at decoupling, so
    fp32 would be O(1) wrong. The frame promotes internally and casts back."""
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
    # kappa -> 0 (late times, low y): H_eff = U dM^2 U^T / 2y, so V = U up to column signs
    lam, V = _frame(0.0).frame(torch.linspace(0.1, 20.0, 7))
    assert torch.allclose(V.abs(), mx.pmns_matrix().abs().expand_as(V), atol=1e-12)


def test_the_matter_limit_pins_the_lowest_state_on_the_electron_flavour():
    # kappa -> infinity (early, high y): the matter term drags the e-like state DOWN, so it is the
    # LOWEST eigenvalue. This is the sign test on h_eff's Pi_e term (eq. 19 has it negative).
    lam, V = _frame(1e12).frame(torch.tensor([5.0]))
    assert float(V[0, :, 0].abs()[0]) > 1 - 1e-12  # |V_e1| -> 1
    assert float(lam[0, 0]) < 0.0
    assert float(lam[0, 0]) < -1e3 * float(lam[0, 2].abs())  # ... by the whole matter potential


def test_sorted_labels_never_cross_over_the_whole_matter_to_vacuum_sweep():
    """No level crossings: the minimum sorted gap over the whole sweep is the vacuum 1-2 splitting
    dm2_21, i.e. 0.0296 * omega_31 -- so an ascending-eigenvalue labelling is continuous and needs
    no tracking."""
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
    """V is a one-parameter family in kappa ~ (rho_e + P_e) y^2 / dm2 -- smooth in x through the
    matter potential and in y through the momentum. A fine sweep of either must not jump."""
    y = torch.tensor([5.0])
    Vs = [_frame(float(r)).frame(y)[1][0] for r in torch.logspace(-12, 12, 600)]
    steps = [float((_align(b, a) - a).abs().max()) for a, b in zip(Vs[:-1], Vs[1:], strict=True)]
    assert max(steps) < 0.05

    ys = torch.logspace(-2, 2, 600)
    V = _frame(1e-3).frame(ys)[1]
    steps_y = (_align(V[1:], V[:-1]) - V[:-1]).abs().amax(dim=(-1, -2))
    assert float(steps_y.max()) < 0.05


def test_hellmann_feynman_every_eigenvalue_falls_with_the_matter_potential():
    # dlam_i/d(rho_e + P_e) = -y |V_ei|^2 <= 0, so the whole spectrum is monotone in the potential
    y = torch.tensor([5.0])
    lams = torch.stack([_frame(float(r)).frame(y)[0][0] for r in torch.logspace(-12, 12, 300)])
    assert bool((lams[1:] <= lams[:-1] + 1e-30).all())


def test_the_transfer_function_reaches_the_pmns_asymptote():
    """T(a->b) = sum_i |V_ai|^2 |U_bi|^2 (FPV eq. 4.12): produce flavour a at (x, y), evolve
    adiabatically, measure flavour b once the frame has relaxed to vacuum. Matter-dominated the
    e-like state IS eigenstate 1, so T(e->b) = |U_b1|^2; at vacuum V = U and
    T(e->e) = sum_i |U_ei|^4 = 0.55 -- the two ends of FPV Fig. 5."""
    y = torch.tensor([5.0])
    U2 = mx.pmns_matrix().square()
    assert torch.allclose(_frame(1e12).transfer(y)[0, 0], U2[:, 0], atol=1e-10)
    T = _frame(0.0).transfer(y)[0]
    assert float(T[0, 0]) == pytest.approx(0.55, abs=5e-3)
    assert torch.allclose(T.sum(dim=-1), torch.ones(3), atol=1e-12)  # a probability
    assert torch.allclose(T, T.mT, atol=1e-12)  # ... symmetric, since V = U at vacuum


def test_the_transfer_function_follows_the_SORTED_vacuum_states_under_inverted_ordering():
    """Eigenstate labels are the ascending eigenvalue, so the vacuum end point has to be sorted the
    same way: for IO the lightest state is nu_3, and the matter-dominated (e-like, lowest) eigenstate
    ends on it -- T(e->e) -> |U_e3|^2 = s13^2, i.e. e -> mu, tau almost completely (FPV Fig. 5,
    right). Pairing the sorted frame with the mass-ordered PMNS columns instead would return 0.68
    there and break the vacuum asymptote, which is ordering-INDEPENDENT."""
    y = torch.tensor([5.0])
    io = dict(dm2_31=-mx.DM2_31 + mx.DM2_21)
    U2 = mx.pmns_matrix().square()
    assert float(_frame(1e12, **io).transfer(y)[0, 0, 0]) == pytest.approx(
        float(U2[0, 2]), abs=1e-9
    )
    T = _frame(0.0, **io).transfer(y)[0]
    assert float(T[0, 0]) == pytest.approx(0.55, abs=5e-3)
    assert torch.allclose(T.sum(dim=-1), torch.ones(3), atol=1e-12)


def test_the_eigenproblem_is_split_into_workspace_sized_chunks(monkeypatch):
    """The batched solver's workspace is ~8.5 KB per 3x3 matrix, and one leg of a production step
    carries ~2e6 momenta -- that OOMed scan40_quick's two production arms. Splitting the batch must
    change nothing: each matrix is solved independently either way."""
    H = torch.randn(37, 5, 3, 3, dtype=torch.float64)
    H = 0.5 * (H + H.mT)
    want = torch.linalg.eigh(H)
    monkeypatch.setattr(atao, "EIGH_CHUNK", 16)
    lam, V = atao.chunked_eigh(H)
    assert lam.shape == (37, 5, 3) and V.shape == H.shape
    assert torch.equal(lam, want[0]) and torch.equal(V, want[1])


def test_zero_mixing_angles_leave_the_frame_at_the_identity():
    """The null arm: U = 1 makes H_eff diagonal, and lam_e < lam_2 < lam_3 holds at every (x, y)
    because the matter term only ever pushes the e entry DOWN. So V = 1 exactly, with no
    permutation, and the three species march as independent no-mixing flavours."""
    y = torch.linspace(0.1, 20.0, 9)
    for rho in (0.0, 1e-3, 1e6):
        lam, V = _frame(rho, **NULL_ANGLES).frame(y)
        assert torch.equal(V, torch.eye(3).expand_as(V))


def test_the_closed_form_frame_reproduces_eigh_over_the_whole_matter_sweep():
    """The frame no longer builds or diagonalises H_eff: it solves the arrowhead the rank-one
    matter term collapses onto. That is an EXACT rewrite, so it has to agree with `eigh` on
    `h_eff` everywhere -- and it stays accurate where eigh's own dynamic range bites, out in the
    y-tail at the march start where ||H||/gap reaches ~1e9. Compared projector by projector,
    since column signs are conventional."""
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
    """rho_nu is not proportional to Pi_e, so it breaks the rank-one structure `arrowhead_reduction`
    rests on -- but not the one-parameter pencil, because rho_nu is momentum-integrated. One per-y
    mu-tau rotation (`mx.matter_arrowhead`) restores the shape, and it has to agree with `eigh` on
    BOTH the spectrum and the projectors, at a self-term worth 1e-3 of the matter term and at one
    worth all of it.

    `scale` is relative to rho_e + P_e: physically it is <= 1e-3, and the large arm is there to show
    the rotation, not a small perturbation, is what makes this exact."""
    torch.manual_seed(3)
    y = torch.logspace(-1.0, 1.0, 32, dtype=torch.float64)
    m = torch.randn(3, 3, dtype=torch.float64)
    rho_nu = scale * 1e-3 * (m + m.T) / (m + m.T).norm()
    f = MatterFrame(_Electron(1e-3, 0.0), mx.Couplings(GF), rho_nu_fn=lambda: rho_nu)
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


@pytest.mark.parametrize("n", [1, 5, 64])
def test_the_self_potential_broadcasts_over_any_momentum_grid(n):
    """One control point, any number of momenta: the cached rho_nu is a single matrix and the
    per-y rotation is what carries the y-dependence, so no grid length is special."""
    rho_nu = 1e-4 * torch.tensor([[2.0, 1.0, -0.5], [1.0, -1.0, 0.3], [-0.5, 0.3, -1.0]])
    f = MatterFrame(_Electron(1e-3, 0.0), mx.Couplings(GF), rho_nu_fn=lambda: rho_nu[None])
    f.refresh_rho_nu()
    y = torch.logspace(-1.0, 1.0, n, dtype=torch.float64)
    lam, V = f.frame(y)
    assert lam.shape == (n, 3) and V.shape == (n, 3, 3)
    assert torch.allclose(lam, torch.linalg.eigvalsh(f.h_eff(y)), rtol=1e-12)


def test_the_self_potential_is_traceless_and_gated_below_the_floor():
    """Only the traceless part acts, and below `rho_nu_floor` even that is dropped: at x_0 the
    three eigen-occupations are equal up to fit noise, so the traceless rho_nu there is noise."""
    y = torch.logspace(-1.0, 1.0, 16, dtype=torch.float64)
    pure_trace = 3.7 * torch.eye(3, dtype=torch.float64)
    f = MatterFrame(_Electron(1e-3, 0.0), mx.Couplings(GF), rho_nu_fn=lambda: pure_trace)
    f.refresh_rho_nu()
    assert f.rho_nu_split == pytest.approx(0.0, abs=1e-15)
    plain, _ = MatterFrame(_Electron(1e-3, 0.0), mx.Couplings(GF)).frame(y)
    assert torch.allclose(f.frame(y)[0], plain, rtol=1e-14)
    tilt = pure_trace + 1e-8 * torch.diag(torch.tensor([1.0, -1.0, 0.0], dtype=torch.float64))
    gated = MatterFrame(
        _Electron(1e-3, 0.0), mx.Couplings(GF), rho_nu_fn=lambda: tilt, rho_nu_floor=1e-6
    )
    gated.refresh_rho_nu()
    assert gated._rho_nu is None  # 1.3e-9 of the trace: below the floor
    live = MatterFrame(
        _Electron(1e-3, 0.0), mx.Couplings(GF), rho_nu_fn=lambda: tilt, rho_nu_floor=1e-12
    )
    live.refresh_rho_nu()
    assert live._rho_nu is not None
    # the trace is gone: what is left is roundoff on the 3.7 that went in
    assert float(live._rho_nu.diagonal().sum().abs()) < 1e-14
    assert float((live.frame(y)[0] - gated.frame(y)[0]).abs().max()) > 0.0
