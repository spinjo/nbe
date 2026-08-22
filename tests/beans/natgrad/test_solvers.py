import pytest
import torch

from beans.natgrad import (
    AssembledSVDSolver,
    GradientSolver,
    GramEighSolver,
    NaiveEighSolver,
    TruncatedSVDSolver,
)


def _solve(solver, op, r, weights=None):
    """factorize + apply_pinv in one call; production spells the two steps out itself."""
    solver.factorize(op, r, weights=weights)
    return solver.unflatten(solver.apply_pinv(solver.rhs))


def _solvers():
    return [AssembledSVDSolver(), GramEighSolver(rcond=1e-12), NaiveEighSolver(rcond=1e-12)]


@pytest.mark.parametrize("solver", _solvers())
def test_unit_weights_equal_unweighted(solver, dense_op):
    J = torch.randn(8, 4)
    r = torch.randn(8)
    op = dense_op(J)
    unweighted = _solve(solver, op, r, weights=None)
    weighted = _solve(solver, op, r, weights=torch.ones(8))
    torch.testing.assert_close(weighted, unweighted)


@pytest.mark.parametrize("solver", _solvers())
def test_rank_deficient_finite_and_diagnostics(solver, dense_op):
    torch.manual_seed(0)
    J = torch.randn(6, 4)
    J[:, 3] = J[:, 2]  # duplicate column -> column rank 3
    r = torch.randn(6)
    dtheta = _solve(solver, dense_op(J), r)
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
        AssembledSVDSolver(),
        GramEighSolver(rcond=1e-12),
        NaiveEighSolver(rcond=1e-12),
    ],
)
def test_zero_spectrum_stays_finite(solver, dense_op):
    """An all-zero J: the emax clamp returns a finite zero step, not a 0/0 NaN"""
    dtheta = _solve(solver, dense_op(torch.zeros(5, 3)), torch.randn(5))
    assert torch.isfinite(dtheta).all()
    torch.testing.assert_close(dtheta, torch.zeros(3))
    assert solver.rank == 0


def test_gram_rank_capped_at_structural_ceiling(dense_op):
    """Gram solver caps rank at min(Ns,Np) at extreme rcond, so n_truncated stays >= 0"""
    torch.manual_seed(0)
    J = torch.randn(6, 4)
    solver = GramEighSolver(rcond=1e-18)
    _solve(solver, dense_op(J), torch.randn(6))
    assert solver.rank <= min(J.shape)
    assert solver.n_truncated >= 0


@pytest.mark.parametrize("solver", _solvers())
def test_solution_solves_normal_equations(solver, dense_op):
    """For full-column-rank J, dtheta = J^+(-r) satisfies J^T(J dtheta + r) = 0."""
    torch.manual_seed(0)
    J = torch.randn(10, 4)
    r = torch.randn(10)
    dtheta = _solve(solver, dense_op(J), r)
    torch.testing.assert_close(J.T @ (J @ dtheta + r), torch.zeros(4), atol=1e-7, rtol=0)


def test_assembled_gram_naive_agree(dense_op):
    """factored x {assembled, gram, naive} give the same step on a well-conditioned problem."""
    torch.manual_seed(1)
    J = torch.randn(12, 5)
    r = torch.randn(12)
    assembled = _solve(AssembledSVDSolver(), dense_op(J), r)
    gram = _solve(GramEighSolver(rcond=1e-12), dense_op(J), r)
    naive = _solve(NaiveEighSolver(rcond=1e-12), dense_op(J), r)
    torch.testing.assert_close(assembled, gram, atol=1e-7, rtol=1e-7)
    torch.testing.assert_close(assembled, naive, atol=1e-7, rtol=1e-7)


def test_naive_rank_capped_at_structural_ceiling(dense_op):
    """Naive solver caps rank at min(Ns,Np) at extreme rcond, so n_truncated stays >= 0 (Np > Ns side)"""
    torch.manual_seed(0)
    J = torch.randn(4, 8)  # Np=8 > Ns=4
    solver = NaiveEighSolver(rcond=1e-18)
    _solve(solver, dense_op(J), torch.randn(4))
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
    dtheta = _solve(keep_all, dense_op(J), r)
    assert torch.isfinite(dtheta).all()
    assert keep_all.rank == 4
    drop_tiny = AssembledSVDSolver(rcond=1e-12)  # (1e-11)^2=1e-22 < 1e-12 -> tiny drops
    _solve(drop_tiny, dense_op(J), r)
    assert drop_tiny.rank == 3


@pytest.mark.parametrize("solver", _solvers())
def test_weighting_applied_once(solver, dense_op):
    """Weighted solve matches solving the explicitly pre-scaled system (weights folded in once)."""
    torch.manual_seed(2)
    J = torch.randn(9, 4)
    r = torch.randn(9)
    w = torch.rand(9) + 0.5
    sw = w.sqrt()
    weighted = _solve(solver, dense_op(J), r, weights=w)
    prescaled = _solve(solver, dense_op(sw[:, None] * J), sw * r)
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
    dtheta = _solve(solver, dense_op(J), r)
    lam = 1e-3 * float(torch.linalg.svdvals(J).max()) ** 2
    lhs = J.T @ J + lam * torch.eye(4)
    torch.testing.assert_close(lhs @ dtheta, -(J.T @ r), atol=1e-7, rtol=1e-7)


def test_solver_consistency_under_diag_shift(dense_op):
    """factored x {assembled, gram, naive} give the same step for the same (rcond, diag_shift)"""
    torch.manual_seed(1)
    J = torch.randn(12, 5)
    r = torch.randn(12)
    a, g, n = (_solve(s, dense_op(J), r) for s in _damped_solvers(rcond=1e-12, diag_shift=1e-4))
    torch.testing.assert_close(a, g, atol=1e-7, rtol=1e-7)
    torch.testing.assert_close(a, n, atol=1e-7, rtol=1e-7)


@pytest.mark.parametrize("solver", _damped_solvers(rcond=0.0, diag_shift=1e-6))
def test_diag_shift_finite_on_ill_conditioned(solver, dense_op):
    """Damping keeps the step finite/bounded on an ill-conditioned J: sigma/(sigma^2+lambda) <= 1/(2 sqrt(lambda))"""
    torch.manual_seed(3)
    U, _ = torch.linalg.qr(torch.randn(8, 4))
    V, _ = torch.linalg.qr(torch.randn(4, 4))
    J = U @ torch.diag(torch.tensor([1e6, 1e2, 1e-2, 1e-8])) @ V.T
    dtheta = _solve(solver, dense_op(J), torch.randn(8))
    assert torch.isfinite(dtheta).all()


def test_truncated_matches_assembled_on_low_rank(dense_op):
    """k >= effective rank: the randomized top-k step equals the full SVD step on a low-rank J."""
    torch.manual_seed(0)
    J = torch.randn(12, 3) @ torch.randn(3, 6)  # exact rank 3
    r = torch.randn(12)
    full = _solve(AssembledSVDSolver(), dense_op(J), r)
    solver = TruncatedSVDSolver(k=3)
    trunc = _solve(solver, dense_op(J), r)
    torch.testing.assert_close(trunc, full, atol=1e-8, rtol=1e-7)
    assert solver.rank == 3
    assert solver.sigma_max is not None and solver.sigma_min is not None


def test_truncated_default_full_rank_matches_assembled(dense_op):
    """k=None: q saturates at min(Ns,Np), reproducing the full solve on a well-conditioned J."""
    torch.manual_seed(1)
    J = torch.randn(12, 5)
    r = torch.randn(12)
    full = _solve(AssembledSVDSolver(), dense_op(J), r)
    trunc = _solve(TruncatedSVDSolver(), dense_op(J), r)
    torch.testing.assert_close(trunc, full, atol=1e-7, rtol=1e-7)


@pytest.mark.parametrize("solver", _solvers())
def test_factorize_rhs_and_jvp(solver, dense_op):
    """The factored interface: factorize caches rhs=-r and jvp multiplies by the cached J."""
    torch.manual_seed(2)
    J = torch.randn(9, 4)
    r = torch.randn(9)
    solver.factorize(dense_op(J), r)
    torch.testing.assert_close(solver.rhs, -r)
    v = torch.randn(4)
    torch.testing.assert_close(solver.jvp(v), J @ v)


@pytest.mark.parametrize(
    "solver",
    [
        AssembledSVDSolver(),
        GramEighSolver(rcond=1e-12),
        NaiveEighSolver(rcond=1e-12),
        TruncatedSVDSolver(),
        GradientSolver(),
    ],
)
def test_apply_pinv_columnwise_on_a_block_rhs(solver, dense_op):
    """apply_pinv((Ns, m)) == the same inverse applied column by column, for every solver: the
    pin channel binds all its rows in one call, including the m == rank case."""
    torch.manual_seed(4)
    J = torch.randn(10, 6)
    solver.factorize(dense_op(J), torch.randn(10))
    for m in (3, 6, 10):  # 6 = min(Ns,Np) (the spectrum length that used to broadcast silently)
        rhs = torch.randn(10, m)
        block = solver.apply_pinv(rhs)
        cols = torch.stack([solver.apply_pinv(rhs[:, j]) for j in range(m)], dim=1)
        torch.testing.assert_close(block, cols, atol=1e-12, rtol=1e-10)


def test_truncated_keeps_only_the_top_k_triplets(dense_op):
    """The +5 oversampling block converges the top k and is then dropped: it must not be inverted."""
    torch.manual_seed(5)
    J = torch.randn(40, 20)
    solver = TruncatedSVDSolver(k=4, rtol=1e-15)
    _solve(solver, dense_op(J), torch.randn(40))
    assert solver.sigma.numel() == 4 and solver.rank == 4
    exact = torch.linalg.svdvals(J)[:4]  # randomized: close, not exact, on a flat spectrum
    torch.testing.assert_close(solver.sigma, exact, rtol=2e-2, atol=0)


def test_damped_dof_tracks_diag_shift_where_rank_cannot(dense_op):
    """rcond=None keeps every direction, so rank saturates at min(Ns,Np) however hard the damping;
    dof = sum eval/(eval+lambda) is the diagnostic that moves."""
    torch.manual_seed(6)
    J = torch.randn(30, 8)
    op = dense_op(J)
    weak = AssembledSVDSolver(rcond=None, diag_shift=1e-8)
    strong = AssembledSVDSolver(rcond=None, diag_shift=1e-1)
    _solve(weak, op, torch.randn(30))
    _solve(strong, op, torch.randn(30))
    assert weak.rank == strong.rank == 8 and weak.n_truncated == strong.n_truncated == 0
    assert strong.diagnostics()["dof"] < weak.diagnostics()["dof"] <= 8
    strong.refilter(1e-8)  # refilter refreshes it too
    assert strong.diagnostics()["dof"] == pytest.approx(weak.dof, rel=1e-9)


def test_refilter_matches_fresh_factorize(dense_op):
    """refilter(s1) == a fresh factorize at diag_shift=s1 (same applied inverse, same rank) for every
    spectral solver; GradientSolver has no spectrum and raises."""
    torch.manual_seed(12)
    op = dense_op(torch.randn(6, 9))
    r = torch.rand(6)
    s0, s1 = 1e-5, 1e-3

    # TruncatedSVDSolver cuts in sigma space (rtol), the rest in eigenvalue space (rcond)
    def build(cls, shift):
        return (
            cls(rtol=0.0, diag_shift=shift)
            if cls is TruncatedSVDSolver
            else cls(rcond=None, diag_shift=shift)
        )

    for cls in (GramEighSolver, NaiveEighSolver, AssembledSVDSolver, TruncatedSVDSolver):
        a = build(cls, s0)
        torch.manual_seed(13)  # svd_lowrank draws random projections
        a.factorize(op, r)
        a.refilter(s1)
        b = build(cls, s1)
        torch.manual_seed(13)
        b.factorize(op, r)
        torch.testing.assert_close(a.apply_pinv(a.rhs), b.apply_pinv(b.rhs), rtol=1e-9, atol=1e-12)
        assert a.rank == b.rank and a.diag_shift == s1
    g = GradientSolver()
    g.factorize(op, r)
    with pytest.raises(NotImplementedError):
        g.refilter(s1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_assembled_svd_runs_on_gpu(dense_op):
    """AssembledSVDSolver is GPU-resident: the step stays on the input device and matches the CPU solve"""
    torch.manual_seed(0)
    J = torch.randn(10, 4)
    r = torch.randn(10)
    cpu = _solve(AssembledSVDSolver(), dense_op(J), r)
    gpu = _solve(AssembledSVDSolver(), dense_op(J.cuda()), r.cuda())
    assert gpu.is_cuda
    torch.testing.assert_close(gpu.cpu(), cpu, atol=1e-9, rtol=1e-7)
