"""The regularized pseudo-inverse solvers and their spectrum diagnostics."""

import pytest
import torch

from beans.natgrad import AssembledSVDSolver, GramEighSolver, NaiveEighSolver
from beans.natgrad.solvers import spectrum_diagnostics

CLASSES = [AssembledSVDSolver, GramEighSolver, NaiveEighSolver]


def _solve(solver, J, r, weights=None):
    """factorize + apply_pinv in one call."""
    solver.factorize(J, r, weights=weights)
    return solver.apply_pinv(solver.rhs)


def _diagnostics(solver):
    return spectrum_diagnostics(solver.spectrum.tolist())


def _solvers(rcond=1e-12, diag_shift=0.0):
    """One fresh instance of every solver at the same (rcond, diag_shift)."""
    return [cls(rcond=rcond, diag_shift=diag_shift) for cls in CLASSES]


@pytest.mark.parametrize("solver", _solvers())
def test_rank_deficient_finite_and_diagnostics(solver):
    """A duplicate column gives a finite step and rank, n_truncated and sigma extremes of J."""
    torch.manual_seed(0)
    J = torch.randn(6, 4)
    J[:, 3] = J[:, 2]
    dtheta = _solve(solver, J, torch.randn(6))
    d = _diagnostics(solver)
    assert torch.isfinite(dtheta).all()
    assert d["rank"] == 3
    assert d["n_truncated"] == 1  # min(Ns,Np)-rank, not the structural nullspace
    retained = torch.linalg.svdvals(J)[: d["rank"]]
    assert d["sigma_max"] == pytest.approx(float(retained[0]), rel=1e-6)
    assert d["sigma_min"] == pytest.approx(float(retained[-1]), rel=1e-6)


@pytest.mark.parametrize("solver", _solvers())
def test_zero_spectrum_stays_finite(solver):
    """An all-zero J: the emax clamp returns a finite zero step, not a 0/0 NaN."""
    dtheta = _solve(solver, torch.zeros(5, 3), torch.randn(5))
    torch.testing.assert_close(dtheta, torch.zeros(3))
    assert _diagnostics(solver)["rank"] == 0


@pytest.mark.parametrize("cls,shape", [(GramEighSolver, (6, 4)), (NaiveEighSolver, (4, 8))])
def test_rank_capped_at_structural_ceiling(cls, shape):
    """Extreme rcond keeps rank at min(Ns,Np), so n_truncated stays >= 0 on either side."""
    torch.manual_seed(0)
    solver = cls(rcond=1e-18)
    _solve(solver, torch.randn(*shape), torch.randn(shape[0]))
    assert _diagnostics(solver)["rank"] <= min(shape)
    assert _diagnostics(solver)["n_truncated"] >= 0


@pytest.mark.parametrize("diag_shift", [0.0, 1e-3])
@pytest.mark.parametrize("cls", CLASSES)
def test_damped_normal_equations(cls, diag_shift):
    """Every solver realises (J^T J + lambda I) dtheta = -J^T r with lambda = diag_shift*smax^2."""
    torch.manual_seed(0)
    J = torch.randn(10, 4)
    r = torch.randn(10)
    dtheta = _solve(cls(rcond=0.0, diag_shift=diag_shift), J, r)
    lam = diag_shift * float(torch.linalg.svdvals(J).max()) ** 2
    lhs = J.T @ J + lam * torch.eye(4)
    torch.testing.assert_close(lhs @ dtheta, -(J.T @ r), atol=1e-7, rtol=1e-7)


def test_eval_space_rcond_truncates_below_sqrt_rcond():
    """rcond is a sigma^2 threshold: sigma_i survives while sigma_i/sigma_max > sqrt(rcond)."""
    torch.manual_seed(3)
    U, _ = torch.linalg.qr(torch.randn(8, 4))
    V, _ = torch.linalg.qr(torch.randn(4, 4))
    J = U @ torch.diag(torch.tensor([1e6, 1e4, 1e2, 1e-5])) @ V.T  # sigma ratios down to 1e-11
    r = torch.randn(8)
    keep_all = AssembledSVDSolver(rcond=1e-30)
    assert torch.isfinite(_solve(keep_all, J, r)).all()
    assert _diagnostics(keep_all)["rank"] == 4
    drop_tiny = AssembledSVDSolver(rcond=1e-12)
    _solve(drop_tiny, J, r)
    assert _diagnostics(drop_tiny)["rank"] == 3


@pytest.mark.parametrize("solver", _solvers())
def test_weighting_applied_once(solver):
    """Weighted solve matches solving the explicitly pre-scaled system (weights folded in once)."""
    torch.manual_seed(2)
    J = torch.randn(9, 4)
    r = torch.randn(9)
    sw = (torch.rand(9) + 0.5).sqrt()
    weighted = _solve(solver, J, r, weights=sw**2)
    prescaled = _solve(solver, sw[:, None] * J, sw * r)
    torch.testing.assert_close(weighted, prescaled, atol=1e-8, rtol=1e-7)


@pytest.mark.parametrize("solver", _solvers())
def test_apply_pinv_columnwise_on_a_block_rhs(solver):
    """apply_pinv((Ns, m)) == the same inverse applied column by column, for every solver."""
    torch.manual_seed(4)
    solver.factorize(torch.randn(10, 6), torch.randn(10))
    for m in (3, 6, 10):  # m == min(Ns,Np) is the width that can broadcast against the spectrum
        rhs = torch.randn(10, m)
        cols = torch.stack([solver.apply_pinv(rhs[:, j]) for j in range(m)], dim=1)
        torch.testing.assert_close(solver.apply_pinv(rhs), cols, atol=1e-12, rtol=1e-10)


def test_damped_dof_tracks_diag_shift_where_rank_cannot():
    """At rcond=0 rank saturates whatever the damping; dof = sum eval/(eval+lambda) still moves."""
    torch.manual_seed(6)
    J = torch.randn(30, 8)
    weak = AssembledSVDSolver(rcond=0.0, diag_shift=1e-8)
    strong = AssembledSVDSolver(rcond=0.0, diag_shift=1e-1)
    _solve(weak, J, torch.randn(30))
    _solve(strong, J, torch.randn(30))
    w, s = _diagnostics(weak), _diagnostics(strong)
    assert w["rank"] == s["rank"] == 8 and w["n_truncated"] == s["n_truncated"] == 0
    assert s["dof"] < w["dof"] <= 8


@pytest.mark.parametrize("cls", CLASSES)
def test_diag_shift_override_matches_configured(cls):
    """factorize(diag_shift=s1) == a solver configured at s1, and leaves the configured shift."""
    torch.manual_seed(12)
    J = torch.randn(6, 9)
    r = torch.rand(6)
    s0, s1 = 1e-5, 1e-3
    a = cls(rcond=0.0, diag_shift=s0)
    a.factorize(J, r, diag_shift=s1)
    b = cls(rcond=0.0, diag_shift=s1)
    b.factorize(J, r)
    torch.testing.assert_close(a.apply_pinv(a.rhs), b.apply_pinv(b.rhs), rtol=1e-9, atol=1e-12)
    assert _diagnostics(a) == pytest.approx(_diagnostics(b), rel=1e-9)
    assert a.diag_shift == s0
