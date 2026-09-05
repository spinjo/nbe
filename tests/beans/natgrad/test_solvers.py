import pytest
import torch

from beans.natgrad import (
    AssembledSVDSolver,
    GradientSolver,
    GramEighSolver,
    NaiveEighSolver,
)

from .conftest import DenseOp


def _solve(solver, J, r, weights=None):
    """factorize + apply_pinv in one call; production spells the two steps out itself."""
    solver.factorize(DenseOp(J), r, weights=weights)
    return solver.apply_pinv(solver.rhs)


def _solvers(rcond=1e-12, diag_shift=0.0, gradient=False):
    """One fresh instance of every solver at the same (rcond, diag_shift)."""
    classes = [AssembledSVDSolver, GramEighSolver, NaiveEighSolver]
    if gradient:
        classes.append(GradientSolver)
    return [cls(rcond=rcond, diag_shift=diag_shift) for cls in classes]


@pytest.mark.parametrize("solver", _solvers())
def test_unit_weights_equal_unweighted(solver):
    torch.manual_seed(0)
    J = torch.randn(8, 4)
    r = torch.randn(8)
    unweighted = _solve(solver, J, r, weights=None)
    weighted = _solve(solver, J, r, weights=torch.ones(8))
    torch.testing.assert_close(weighted, unweighted)


@pytest.mark.parametrize("solver", _solvers())
def test_rank_deficient_finite_and_diagnostics(solver):
    torch.manual_seed(0)
    J = torch.randn(6, 4)
    J[:, 3] = J[:, 2]  # duplicate column -> column rank 3
    dtheta = _solve(solver, J, torch.randn(6))
    assert torch.isfinite(dtheta).all()
    assert solver.rank == 3
    assert solver.n_truncated == 1  # min(Ns,Np)-rank, not the structural nullspace
    # retained extremes, not the Gram route's near-zero structural-nullspace sigma
    retained = torch.linalg.svdvals(J)[: solver.rank]
    assert solver.sigma_max == pytest.approx(float(retained[0]), rel=1e-6)
    assert solver.sigma_min == pytest.approx(float(retained[-1]), rel=1e-6)


@pytest.mark.parametrize("solver", _solvers())
def test_zero_spectrum_stays_finite(solver):
    """An all-zero J: the emax clamp returns a finite zero step, not a 0/0 NaN."""
    dtheta = _solve(solver, torch.zeros(5, 3), torch.randn(5))
    assert torch.isfinite(dtheta).all()
    torch.testing.assert_close(dtheta, torch.zeros(3))
    assert solver.rank == 0


@pytest.mark.parametrize("cls,shape", [(GramEighSolver, (6, 4)), (NaiveEighSolver, (4, 8))])
def test_rank_capped_at_structural_ceiling(cls, shape):
    """Extreme rcond keeps rank at min(Ns,Np), so n_truncated stays >= 0 on either side."""
    torch.manual_seed(0)
    J = torch.randn(*shape)
    solver = cls(rcond=1e-18)
    _solve(solver, J, torch.randn(shape[0]))
    assert solver.rank <= min(shape)
    assert solver.n_truncated >= 0


@pytest.mark.parametrize("solver", _solvers())
def test_solution_solves_normal_equations(solver):
    """For full-column-rank J, dtheta = J^+(-r) satisfies J^T(J dtheta + r) = 0."""
    torch.manual_seed(0)
    J = torch.randn(10, 4)
    r = torch.randn(10)
    dtheta = _solve(solver, J, r)
    torch.testing.assert_close(J.T @ (J @ dtheta + r), torch.zeros(4), atol=1e-7, rtol=0)


@pytest.mark.parametrize("diag_shift", [0.0, 1e-4])
def test_solvers_agree_on_a_well_conditioned_problem(diag_shift):
    """assembled, gram and naive give the same step at the same (rcond, diag_shift)."""
    torch.manual_seed(1)
    J = torch.randn(12, 5)
    r = torch.randn(12)
    assembled, gram, naive = (_solve(s, J, r) for s in _solvers(diag_shift=diag_shift))
    torch.testing.assert_close(assembled, gram, atol=1e-7, rtol=1e-7)
    torch.testing.assert_close(assembled, naive, atol=1e-7, rtol=1e-7)


def test_eval_space_rcond_truncates_below_sqrt_rcond():
    """rcond is a sigma^2 threshold: the SVD keeps sigma_i while sigma_i/sigma_max > sqrt(rcond),
    so the tiny direction drops at the default."""
    torch.manual_seed(3)
    U, _ = torch.linalg.qr(torch.randn(8, 4))
    V, _ = torch.linalg.qr(torch.randn(4, 4))
    J = U @ torch.diag(torch.tensor([1e6, 1e4, 1e2, 1e-5])) @ V.T  # sigma ratios down to 1e-11
    r = torch.randn(8)
    keep_all = AssembledSVDSolver(rcond=1e-30)  # below (1e-11)^2 -> keep all 4
    dtheta = _solve(keep_all, J, r)
    assert torch.isfinite(dtheta).all()
    assert keep_all.rank == 4
    drop_tiny = AssembledSVDSolver(rcond=1e-12)  # (1e-11)^2=1e-22 < 1e-12 -> tiny drops
    _solve(drop_tiny, J, r)
    assert drop_tiny.rank == 3


@pytest.mark.parametrize("solver", _solvers())
def test_weighting_applied_once(solver):
    """Weighted solve matches solving the explicitly pre-scaled system (weights folded in once)."""
    torch.manual_seed(2)
    J = torch.randn(9, 4)
    r = torch.randn(9)
    w = torch.rand(9) + 0.5
    sw = w.sqrt()
    weighted = _solve(solver, J, r, weights=w)
    prescaled = _solve(solver, sw[:, None] * J, sw * r)
    torch.testing.assert_close(weighted, prescaled, atol=1e-8, rtol=1e-7)


@pytest.mark.parametrize("solver", _solvers(rcond=0.0, diag_shift=1e-3))
def test_diag_shift_damped_normal_equations(solver):
    """Tikhonov damping lambda = diag_shift*sigma_max^2: every solver realises
    (J^T J + lambda I) dtheta = -J^T r."""
    torch.manual_seed(0)
    J = torch.randn(10, 4)
    r = torch.randn(10)
    dtheta = _solve(solver, J, r)
    lam = 1e-3 * float(torch.linalg.svdvals(J).max()) ** 2
    lhs = J.T @ J + lam * torch.eye(4)
    torch.testing.assert_close(lhs @ dtheta, -(J.T @ r), atol=1e-7, rtol=1e-7)


@pytest.mark.parametrize("solver", _solvers(rcond=0.0, diag_shift=1e-6))
def test_diag_shift_finite_on_ill_conditioned(solver):
    """Damping keeps the step bounded on an ill-conditioned J:
    sigma/(sigma^2 + lambda) <= 1/(2 sqrt(lambda))."""
    torch.manual_seed(3)
    U, _ = torch.linalg.qr(torch.randn(8, 4))
    V, _ = torch.linalg.qr(torch.randn(4, 4))
    J = U @ torch.diag(torch.tensor([1e6, 1e2, 1e-2, 1e-8])) @ V.T
    dtheta = _solve(solver, J, torch.randn(8))
    assert torch.isfinite(dtheta).all()


@pytest.mark.parametrize("solver", _solvers())
def test_factorize_caches_negated_rhs(solver):
    """The factored interface: factorize caches rhs=-r for apply_pinv to consume."""
    torch.manual_seed(2)
    solver.factorize(DenseOp(torch.randn(9, 4)), (r := torch.randn(9)))
    torch.testing.assert_close(solver.rhs, -r)


@pytest.mark.parametrize("solver", _solvers(gradient=True))
def test_apply_pinv_columnwise_on_a_block_rhs(solver):
    """apply_pinv((Ns, m)) == the same inverse applied column by column, for every solver: the
    pin channel binds all its rows in one call, including the m == rank case."""
    torch.manual_seed(4)
    solver.factorize(DenseOp(torch.randn(10, 6)), torch.randn(10))
    for m in (3, 6, 10):  # 6 = min(Ns,Np) (the spectrum length that used to broadcast silently)
        rhs = torch.randn(10, m)
        block = solver.apply_pinv(rhs)
        cols = torch.stack([solver.apply_pinv(rhs[:, j]) for j in range(m)], dim=1)
        torch.testing.assert_close(block, cols, atol=1e-12, rtol=1e-10)


def test_damped_dof_tracks_diag_shift_where_rank_cannot():
    """rcond=0.0 keeps every direction, so rank saturates at min(Ns,Np) however hard the damping;
    dof = sum eval/(eval+lambda) is the diagnostic that moves."""
    torch.manual_seed(6)
    J = torch.randn(30, 8)
    weak = AssembledSVDSolver(rcond=0.0, diag_shift=1e-8)
    strong = AssembledSVDSolver(rcond=0.0, diag_shift=1e-1)
    _solve(weak, J, torch.randn(30))
    _solve(strong, J, torch.randn(30))
    assert weak.rank == strong.rank == 8 and weak.n_truncated == strong.n_truncated == 0
    assert strong.dof < weak.dof <= 8
    strong.refilter(1e-8)  # refilter refreshes it too
    assert strong.dof == pytest.approx(weak.dof, rel=1e-9)


def test_refilter_matches_fresh_factorize():
    """refilter(s1) == a fresh factorize at diag_shift=s1 (same applied inverse, same rank) for
    every spectral solver; GradientSolver has no spectrum and raises."""
    torch.manual_seed(12)
    op = DenseOp(torch.randn(6, 9))
    r = torch.rand(6)
    s0, s1 = 1e-5, 1e-3
    for cls in (GramEighSolver, NaiveEighSolver, AssembledSVDSolver):
        a = cls(rcond=0.0, diag_shift=s0)
        a.factorize(op, r)
        a.refilter(s1)
        b = cls(rcond=0.0, diag_shift=s1)
        b.factorize(op, r)
        torch.testing.assert_close(a.apply_pinv(a.rhs), b.apply_pinv(b.rhs), rtol=1e-9, atol=1e-12)
        assert a.rank == b.rank and a.diag_shift == s1
    g = GradientSolver()
    g.factorize(op, r)
    with pytest.raises(NotImplementedError):
        g.refilter(s1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_assembled_svd_runs_on_gpu():
    """AssembledSVDSolver is GPU-resident: the step stays on the input device and matches the CPU
    solve."""
    torch.manual_seed(0)
    J = torch.randn(10, 4)
    r = torch.randn(10)
    cpu = _solve(AssembledSVDSolver(), J, r)
    gpu = _solve(AssembledSVDSolver(), J.cuda(), r.cuda())
    assert gpu.is_cuda
    torch.testing.assert_close(gpu.cpu(), cpu, atol=1e-9, rtol=1e-7)
