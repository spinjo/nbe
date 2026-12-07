"""The regularized pseudo-inverse solvers: damped normal equations, rcond and the adjoint."""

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


@pytest.mark.parametrize("shape", [(10, 6), (6, 10)])
@pytest.mark.parametrize("solver", _solvers(rcond=1e-6, diag_shift=1e-3))
def test_apply_pinv_adjoint_is_the_transpose(solver, shape):
    """u . apply_pinv(x) == apply_pinv_adjoint(u) . x on either side of Ns = Np."""
    torch.manual_seed(5)
    w = 0.5 + torch.rand(shape[0])
    solver.factorize(torch.randn(*shape), torch.randn(shape[0]), weights=w)
    x, u = torch.randn(shape[0]), torch.randn(shape[1])
    lhs, rhs = u @ solver.apply_pinv(x), solver.apply_pinv_adjoint(u) @ x
    torch.testing.assert_close(lhs, rhs, atol=1e-12, rtol=1e-10)
