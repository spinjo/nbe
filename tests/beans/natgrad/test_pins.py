"""PinChannel: the rank-k moment constraint on a factorized Gauss-Newton solve.

Pure linear algebra against a dense Jacobian -- no particles, no stepper. The model is linear
(g = J theta), so a moment move lands in one shot and the achieved moments can be read exactly.
"""

import math

import pytest
import torch

from beans.natgrad.pins import PinChannel
from beans.natgrad.solvers import (
    AssembledSVDSolver,
    GradientSolver,
    GramEighSolver,
    NaiveEighSolver,
    TruncatedSVDSolver,
)

NS, NP = 32, 12


def _case(seed=0, e_const=False):
    """(J, w, q, E, g) with a rank-deficient tail so the conditioning knobs actually bite."""
    torch.manual_seed(seed)
    J = torch.randn(NS, NP)
    J[:, -3:] *= 1e-7  # near-null columns: the directions rcond/diag_shift argue about
    q = 0.5 + torch.rand(NS)
    g = 0.5 + torch.rand(NS)
    E = torch.full((NS,), 1.7) if e_const else 1.0 + 2.0 * torch.rand(NS)
    w = 1.0 / (q * g)
    return J, w, q, E, g


def _rows(w, q, E, g, ebar_t, scales, energy=True, number=True):
    """Whitened, scale-normalized rows: number d_n = 1/q, centered energy d_e = (E - ebar_t)/q."""
    sw = w.sqrt()
    cols = []
    if number:
        cols.append((1.0 / q) / (scales[0] * sw))
    if energy:
        cols.append(((E - ebar_t) / q) / (scales[1] * sw))
    return torch.stack(cols, dim=1)


def _bound(solver, J, w, rows, gnorm, rcond=1e-10):
    from tests.beans.natgrad.conftest import DenseOp

    solver.factorize(DenseOp(J), torch.zeros(NS), weights=w, chunk_size=None)
    return PinChannel(rows, torch.as_tensor(gnorm), rcond=rcond).bind(solver)


@pytest.mark.parametrize(
    "solver_cls", [NaiveEighSolver, GramEighSolver, AssembledSVDSolver, GradientSolver]
)
@pytest.mark.parametrize(
    "rcond,diag_shift", [(1e-12, None), (1e-12, 1e-8), (1e-8, None), (None, 1e-5)]
)
def test_pin_channel_hits_constraint_at_any_conditioning(solver_cls, rcond, diag_shift):
    """M @ step(r) == r exactly: the same regularized inverse builds the constraint operator and its
    Gram, so conditioning only picks WHICH theta-move realizes the moments, never whether it does."""
    J, w, q, E, g = _case()
    n_t, e_t, ebar_t = 3.0, 5.0, 1.6
    ch = _bound(
        solver_cls(rcond=rcond, diag_shift=diag_shift),
        J,
        w,
        _rows(w, q, E, g, ebar_t, (n_t, e_t)),
        4.0,
    )
    r = torch.tensor([1e-3, -4e-4])
    dtheta, _ = ch.step(r)
    torch.testing.assert_close(ch.project(dtheta), r, rtol=1e-11, atol=1e-14)


def test_neutralize_is_exactly_moment_free():
    """The KKT shape step carries no moment content, exactly."""
    J, w, q, E, g = _case(seed=3)
    ch = _bound(NaiveEighSolver(diag_shift=1e-8), J, w, _rows(w, q, E, g, 1.6, (3.0, 5.0)), 4.0)
    torch.manual_seed(1)
    d_free = torch.randn(NP)
    moved = ch.project(d_free)
    assert float(moved.abs().max()) > 1e-3  # the unconstrained step really does move the moments
    torch.testing.assert_close(
        ch.project(ch.neutralize(d_free)), torch.zeros(2), rtol=0, atol=1e-12
    )


def test_neutralized_step_survives_rescaling():
    """Moment-neutrality is linear, so the line search / norm_constraint may rescale it freely."""
    J, w, q, E, g = _case(seed=4)
    ch = _bound(NaiveEighSolver(diag_shift=1e-8), J, w, _rows(w, q, E, g, 1.6, (3.0, 5.0)), 4.0)
    torch.manual_seed(2)
    d = ch.neutralize(torch.randn(NP))
    for alpha in (1.0, 0.5, 0.125, 0.0):
        torch.testing.assert_close(ch.project(alpha * d), torch.zeros(2), rtol=0, atol=1e-12)


def test_degenerate_energy_row_drops_to_number_only():
    """A flat spectrum has no energy leverage: the centered row vanishes, the Gram filter drops it,
    and the number moment still lands exactly."""
    J, w, q, E, g = _case(seed=5, e_const=True)
    ch = _bound(NaiveEighSolver(diag_shift=1e-8), J, w, _rows(w, q, E, g, 1.7, (3.0, 5.0)), 4.0)
    assert ch.rank == 1
    dtheta, length = ch.step(torch.tensor([2e-3, 9.0]))  # absurd energy ask, no leverage to spend
    assert math.isfinite(length)
    torch.testing.assert_close(ch.project(dtheta)[0], torch.tensor(2e-3), rtol=1e-11, atol=1e-14)


def test_metric_length_equals_relative_scale_move():
    """A pure rescale g -> (1+d)g has relative Fisher-Rao length exactly d, which is what makes the
    length comparable to cfl and usable as a trust region."""
    torch.manual_seed(7)
    q = 0.5 + torch.rand(NS)
    g = 0.5 + torch.rand(NS)
    w = 1.0 / (q * g)
    J = g[:, None] * torch.eye(NS, NP)[:, :NP]  # theta_0 rescales g; the rest are orthogonal
    J[:, 0] = g
    E = 1.0 + 2.0 * torch.rand(NS)
    n_t = float((g / q).sum())
    gnorm = float((w * g * g).sum())
    ch = _bound(
        NaiveEighSolver(rcond=1e-12, diag_shift=None),
        J,
        w,
        _rows(w, q, E, g, 1.6, (n_t, 5.0), energy=False),
        gnorm,
    )
    for delta in (1e-4, 1e-2):
        _, length = ch.step(torch.tensor([delta]))
        assert length == pytest.approx(delta, rel=1e-9)


def test_energy_row_is_the_intensive_mean():
    """The centered row constrains <E> = e/n, not e -- so an energy-only channel leaves n free."""
    J, w, q, E, g = _case(seed=9)
    ebar_t, n_t, e_t = 1.6, 3.0, 5.0
    ch = _bound(
        NaiveEighSolver(diag_shift=1e-8),
        J,
        w,
        _rows(w, q, E, g, ebar_t, (n_t, e_t), number=False),
        4.0,
    )
    assert ch.k == 1
    dtheta, _ = ch.step(torch.tensor([1e-3]))
    dg = J @ dtheta
    # d(e - ebar_t*n)/e_t == the requested residual; the number moment is unconstrained
    assert float(((E - ebar_t) * dg / q).sum() / e_t) == pytest.approx(1e-3, rel=1e-9)
    assert abs(float((dg / q).sum())) > 1e-9


def test_empty_channel_is_inert():
    """Both moments off: no constraint, no move, and the shape step passes through untouched."""
    J, w, q, E, g = _case(seed=11)
    ch = _bound(NaiveEighSolver(diag_shift=1e-8), J, w, torch.zeros(NS, 0), 4.0)
    assert ch.k == 0 and ch.rank == 0
    d = torch.randn(NP)
    assert ch.neutralize(d) is d
    assert ch.step(torch.zeros(0)) == (None, 0.0)


def test_truncated_solver_binds():
    """The randomized-SVD solver reaches the same contract (it caps rank, so assert on its own k)."""
    J, w, q, E, g = _case(seed=13)
    ch = _bound(
        TruncatedSVDSolver(k=NP, rtol=1e-6, diag_shift=1e-8),
        J,
        w,
        _rows(w, q, E, g, 1.6, (3.0, 5.0)),
        4.0,
    )
    r = torch.tensor([5e-4, 2e-4])
    dtheta, _ = ch.step(r)
    torch.testing.assert_close(ch.project(dtheta), r, rtol=1e-9, atol=1e-12)


def test_the_move_is_invariant_under_a_triangular_row_rotation():
    """The centering of the energy row is a BASIS choice, not a different constraint set.

    Rotating the rows by any invertible A (M -> AM, so G -> A G A^T) and the residual by the same A
    leaves FM^T G^-1 r unchanged. This is why {n, <E>} and {n, e} pin the same pair, and why the
    centering only decides which row the Gram filter drops when the spectrum degenerates -- it can
    never decide WHAT gets pinned. (The uncentered `e` row is exactly the centered one plus
    ebar_t times the number row, i.e. A = [[1, 0], [ebar_t*s_n/s_e, 1]] up to the row scales.)"""
    J, w, q, E, g = _case(seed=17)
    ebar_t, scales = 1.6, (3.0, 5.0)
    centered = _rows(w, q, E, g, ebar_t, scales)
    # the raw {n, e} basis: e_row = centered_row + (ebar_t*s_n/s_e) * n_row
    a10 = ebar_t * scales[0] / scales[1]
    raw = torch.stack([centered[:, 0], centered[:, 1] + a10 * centered[:, 0]], dim=1)
    A = torch.tensor([[1.0, 0.0], [a10, 1.0]])

    r = torch.tensor([7e-4, -3e-4])
    d_c, len_c = _bound(NaiveEighSolver(diag_shift=1e-8), J, w, centered, 4.0).step(r)
    d_r, len_r = _bound(NaiveEighSolver(diag_shift=1e-8), J, w, raw, 4.0).step(A @ r)
    torch.testing.assert_close(d_c, d_r, rtol=1e-9, atol=1e-12)
    assert len_c == pytest.approx(len_r, rel=1e-9)
    # ... and so is the shape step's feasible set, which depends only on range(M)
    d_free = torch.randn(NP)
    torch.testing.assert_close(
        _bound(NaiveEighSolver(diag_shift=1e-8), J, w, centered, 4.0).neutralize(d_free),
        _bound(NaiveEighSolver(diag_shift=1e-8), J, w, raw, 4.0).neutralize(d_free),
        rtol=1e-9,
        atol=1e-12,
    )
