import pytest
import torch

from beans.natgrad import AssembledSVDSolver, GramEighSolver, NaiveEighSolver, TruncatedSVDSolver


def _solvers():
    return [AssembledSVDSolver(), GramEighSolver(rcond=1e-12), NaiveEighSolver(rcond=1e-12)]


@pytest.mark.parametrize("solver", _solvers())
def test_unit_weights_equal_unweighted(solver, dense_op):
    J = torch.randn(8, 4)
    r = torch.randn(8)
    op = dense_op(J)
    unweighted = solver.solve(op, r, weights=None)
    weighted = solver.solve(op, r, weights=torch.ones(8))
    torch.testing.assert_close(weighted, unweighted)


@pytest.mark.parametrize("solver", _solvers())
def test_rank_deficient_finite_and_diagnostics(solver, dense_op):
    torch.manual_seed(0)
    J = torch.randn(6, 4)
    J[:, 3] = J[:, 2]  # duplicate column -> column rank 3
    r = torch.randn(6)
    dtheta = solver.solve(dense_op(J), r)
    assert torch.isfinite(dtheta).all()
    assert solver.rank == 3
    assert solver.n_truncated == 1  # min(Ns,Np)-rank, not the structural nullspace
    # retained extremes, not the Gram route's near-zero structural-nullspace sigma
    retained = torch.linalg.svdvals(J)[: solver.rank]
    assert solver.sigma_max == pytest.approx(float(retained[0]), rel=1e-6)
    assert solver.sigma_min == pytest.approx(float(retained[-1]), rel=1e-6)


@pytest.mark.parametrize(
    "solver",
    [
        AssembledSVDSolver(rtol_smooth=1e-6),
        GramEighSolver(rcond=1e-12, rtol_smooth=1e-6),
        NaiveEighSolver(rcond=1e-12, rtol_smooth=1e-6),
    ],
)
def test_smooth_filter_zero_spectrum_stays_finite(solver, dense_op):
    """An all-zero J: the soft filter returns a finite zero step, not a 0/0 NaN"""
    dtheta = solver.solve(dense_op(torch.zeros(5, 3)), torch.randn(5))
    assert torch.isfinite(dtheta).all()
    torch.testing.assert_close(dtheta, torch.zeros(3))
    assert solver.rank == 0


def test_gram_rank_capped_at_structural_ceiling(dense_op):
    """Gram solver caps rank at min(Ns,Np) at extreme rcond, so n_truncated stays >= 0"""
    torch.manual_seed(0)
    J = torch.randn(6, 4)
    solver = GramEighSolver(rcond=1e-18)
    solver.solve(dense_op(J), torch.randn(6))
    assert solver.rank <= min(J.shape)
    assert solver.n_truncated >= 0


@pytest.mark.parametrize("solver", _solvers())
def test_solution_solves_normal_equations(solver, dense_op):
    """For full-column-rank J, dtheta = J^+(-r) satisfies J^T(J dtheta + r) = 0."""
    torch.manual_seed(0)
    J = torch.randn(10, 4)
    r = torch.randn(10)
    dtheta = solver.solve(dense_op(J), r)
    torch.testing.assert_close(J.T @ (J @ dtheta + r), torch.zeros(4), atol=1e-7, rtol=0)


@pytest.mark.parametrize(
    "solver,native",
    [
        (NaiveEighSolver(rcond=1e-12), "Np"),
        (GramEighSolver(rcond=1e-12), "Ns"),
        (AssembledSVDSolver(), "Np"),
        (TruncatedSVDSolver(), "Np"),
    ],
)
def test_spectrum_and_vectors(solver, native, dense_op):
    """spectrum_and_vectors() returns (s2 desc, U cols) in the solver's NATIVE space, reusing the
    factorization: top eigenvalues = squared singular values, U columns orthonormal, and the eigenpair
    relation holds in U's space (J^T J for the Np solvers, J J^T for the Ns kernel solver)."""
    torch.manual_seed(0)
    Ns, Np = 9, 4
    J = torch.randn(Ns, Np)
    solver.factorize(dense_op(J), torch.randn(Ns))
    s2, U = solver.spectrum_and_vectors()
    sv2 = torch.linalg.svdvals(J) ** 2  # descending, length Np
    torch.testing.assert_close(s2[:Np], sv2, rtol=1e-6, atol=1e-9)  # top eigenvalues = sigma^2
    dim = Ns if native == "Ns" else Np
    assert U.shape[0] == dim and U.shape[1] == s2.shape[0]
    torch.testing.assert_close(
        U.transpose(-2, -1) @ U, torch.eye(U.shape[1], dtype=U.dtype), atol=1e-8, rtol=0
    )  # orthonormal columns
    G = J.T @ J if native == "Np" else J @ J.T
    torch.testing.assert_close(
        G @ U, U * s2.unsqueeze(0), atol=1e-5, rtol=1e-5
    )  # eigenpair relation


def test_assembled_gram_naive_agree(dense_op):
    """factored x {assembled, gram, naive} give the same step on a well-conditioned problem."""
    torch.manual_seed(1)
    J = torch.randn(12, 5)
    r = torch.randn(12)
    assembled = AssembledSVDSolver().solve(dense_op(J), r)
    gram = GramEighSolver(rcond=1e-12).solve(dense_op(J), r)
    naive = NaiveEighSolver(rcond=1e-12).solve(dense_op(J), r)
    torch.testing.assert_close(assembled, gram, atol=1e-7, rtol=1e-7)
    torch.testing.assert_close(assembled, naive, atol=1e-7, rtol=1e-7)


def test_naive_rank_capped_at_structural_ceiling(dense_op):
    """Naive solver caps rank at min(Ns,Np) at extreme rcond, so n_truncated stays >= 0 (Np > Ns side)"""
    torch.manual_seed(0)
    J = torch.randn(4, 8)  # Np=8 > Ns=4
    solver = NaiveEighSolver(rcond=1e-18)
    solver.solve(dense_op(J), torch.randn(4))
    assert solver.rank <= min(J.shape)
    assert solver.n_truncated >= 0


def test_eval_space_rcond_truncates_below_sqrt_rcond(dense_op):
    """rcond is a sigma^2 threshold: SVD keeps sigma_i while sigma_i/sigma_max > sqrt(rcond); tiny direction drops at default"""
    torch.manual_seed(3)
    U, _ = torch.linalg.qr(torch.randn(8, 4))
    V, _ = torch.linalg.qr(torch.randn(4, 4))
    J = U @ torch.diag(torch.tensor([1e6, 1e4, 1e2, 1e-5])) @ V.T  # sigma ratios down to 1e-11
    r = torch.randn(8)
    keep_all = AssembledSVDSolver(rcond=1e-30)  # below (1e-11)^2 -> keep all 4
    dtheta = keep_all.solve(dense_op(J), r)
    assert torch.isfinite(dtheta).all()
    assert keep_all.rank == 4
    drop_tiny = AssembledSVDSolver(rcond=1e-12)  # (1e-11)^2=1e-22 < 1e-12 -> tiny drops
    drop_tiny.solve(dense_op(J), r)
    assert drop_tiny.rank == 3


@pytest.mark.parametrize("solver", _solvers())
def test_weighting_applied_once(solver, dense_op):
    """Weighted solve matches solving the explicitly pre-scaled system (weights folded in once)."""
    torch.manual_seed(2)
    J = torch.randn(9, 4)
    r = torch.randn(9)
    w = torch.rand(9) + 0.5
    sw = w.sqrt()
    weighted = solver.solve(dense_op(J), r, weights=w)
    prescaled = solver.solve(dense_op(sw[:, None] * J), sw * r)
    torch.testing.assert_close(weighted, prescaled, atol=1e-8, rtol=1e-7)


def _damped_solvers(rcond, diag_shift):
    return [
        AssembledSVDSolver(rcond=rcond, diag_shift=diag_shift),
        GramEighSolver(rcond=rcond, diag_shift=diag_shift),
        NaiveEighSolver(rcond=rcond, diag_shift=diag_shift),
    ]


@pytest.mark.parametrize("solver", _damped_solvers(rcond=0.0, diag_shift=1e-3))
def test_diag_shift_damped_normal_equations(solver, dense_op):
    """Tikhonov damping lambda=diag_shift*sigma_max^2: every solver realises (J^T J + lambda I) dtheta = -J^T r"""
    torch.manual_seed(0)
    J = torch.randn(10, 4)
    r = torch.randn(10)
    dtheta = solver.solve(dense_op(J), r)
    lam = 1e-3 * float(torch.linalg.svdvals(J).max()) ** 2
    lhs = J.T @ J + lam * torch.eye(4)
    torch.testing.assert_close(lhs @ dtheta, -(J.T @ r), atol=1e-7, rtol=1e-7)


def test_solver_consistency_under_diag_shift(dense_op):
    """factored x {assembled, gram, naive} give the same step for the same (rcond, diag_shift)"""
    torch.manual_seed(1)
    J = torch.randn(12, 5)
    r = torch.randn(12)
    a, g, n = (s.solve(dense_op(J), r) for s in _damped_solvers(rcond=1e-12, diag_shift=1e-4))
    torch.testing.assert_close(a, g, atol=1e-7, rtol=1e-7)
    torch.testing.assert_close(a, n, atol=1e-7, rtol=1e-7)


@pytest.mark.parametrize("solver", _damped_solvers(rcond=0.0, diag_shift=1e-6))
def test_diag_shift_finite_on_ill_conditioned(solver, dense_op):
    """Damping keeps the step finite/bounded on an ill-conditioned J: sigma/(sigma^2+lambda) <= 1/(2 sqrt(lambda))"""
    torch.manual_seed(3)
    U, _ = torch.linalg.qr(torch.randn(8, 4))
    V, _ = torch.linalg.qr(torch.randn(4, 4))
    J = U @ torch.diag(torch.tensor([1e6, 1e2, 1e-2, 1e-8])) @ V.T
    dtheta = solver.solve(dense_op(J), torch.randn(8))
    assert torch.isfinite(dtheta).all()


def test_truncated_matches_assembled_on_low_rank(dense_op):
    """k >= effective rank: the randomized top-k step equals the full SVD step on a low-rank J."""
    torch.manual_seed(0)
    J = torch.randn(12, 3) @ torch.randn(3, 6)  # exact rank 3
    r = torch.randn(12)
    full = AssembledSVDSolver().solve(dense_op(J), r)
    solver = TruncatedSVDSolver(k=3)
    trunc = solver.solve(dense_op(J), r)
    torch.testing.assert_close(trunc, full, atol=1e-8, rtol=1e-7)
    assert solver.rank == 3
    assert solver.sigma_max is not None and solver.sigma_min is not None


def test_truncated_default_full_rank_matches_assembled(dense_op):
    """k=None: q saturates at min(Ns,Np), reproducing the full solve on a well-conditioned J."""
    torch.manual_seed(1)
    J = torch.randn(12, 5)
    r = torch.randn(12)
    full = AssembledSVDSolver().solve(dense_op(J), r)
    trunc = TruncatedSVDSolver().solve(dense_op(J), r)
    torch.testing.assert_close(trunc, full, atol=1e-7, rtol=1e-7)


def test_naive_eps1_damped_normal_equations(dense_op):
    """eps1 is a scale-invariant LM shift: (J^T J + eps1*diag(J^T J)) dtheta = -J^T r"""
    torch.manual_seed(0)
    J = torch.randn(10, 4)
    r = torch.randn(10)
    dtheta = NaiveEighSolver(rcond=0.0, eps1=1e-2).solve(dense_op(J), r)
    S = J.T @ J
    torch.testing.assert_close(
        (S + torch.diag(1e-2 * S.diagonal())) @ dtheta, -(J.T @ r), atol=1e-7, rtol=1e-7
    )


@pytest.mark.parametrize("solver", _solvers())
def test_factorize_jvp_and_kernel_eigh(solver, dense_op):
    """The factored interface: jvp multiplies by the cached J; kernel_eigh resolves the J J^T spectrum."""
    torch.manual_seed(2)
    J = torch.randn(9, 4)
    r = torch.randn(9)
    solver.factorize(dense_op(J), r)
    torch.testing.assert_close(solver.rhs, -r)
    v = torch.randn(4)
    torch.testing.assert_close(solver.jvp(v), J @ v)
    s2, _ = solver.kernel_eigh()  # descending, clamped at 0
    torch.testing.assert_close(s2[:4], torch.linalg.svdvals(J) ** 2, atol=1e-9, rtol=1e-7)
    assert float(s2[4:].max()) < 1e-9  # structural nullspace of J J^T


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_assembled_svd_runs_on_gpu(dense_op):
    """AssembledSVDSolver is GPU-resident: the step stays on the input device and matches the CPU solve"""
    torch.manual_seed(0)
    J = torch.randn(10, 4)
    r = torch.randn(10)
    cpu = AssembledSVDSolver().solve(dense_op(J), r)
    gpu = AssembledSVDSolver().solve(dense_op(J.cuda()), r.cuda())
    assert gpu.is_cuda
    torch.testing.assert_close(gpu.cpu(), cpu, atol=1e-9, rtol=1e-7)
