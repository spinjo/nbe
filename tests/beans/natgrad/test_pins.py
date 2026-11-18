"""PinChannel: the rank-k moment constraint on a factorized Gauss-Newton solve."""

import math

import pytest
import torch

from beans.natgrad.pins import PinChannel
from beans.natgrad.solvers import AssembledSVDSolver, GramEighSolver, NaiveEighSolver

NS, NP = 32, 12


def _case(seed=0, e_const=False):
    """(J, w, q, E) with a near-null tail so the conditioning knobs actually bite."""
    torch.manual_seed(seed)
    J = torch.randn(NS, NP)
    J[:, -3:] *= 1e-7
    q = 0.5 + torch.rand(NS)
    g = 0.5 + torch.rand(NS)
    E = torch.full((NS,), 1.7) if e_const else 1.0 + 2.0 * torch.rand(NS)
    return J, 1.0 / (q * g), q, E


def _rows(w, q, E, ebar_t, scales, energy=True):
    """Whitened, scale-normalized rows: number 1/q, centered energy (E - ebar_t)/q."""
    sw = w.sqrt()
    cols = [(1.0 / q) / (scales[0] * sw)]
    if energy:
        cols.append(((E - ebar_t) / q) / (scales[1] * sw))
    return torch.stack(cols, dim=1)


def _bound(solver, J, w, rows, gnorm, rcond=1e-10):
    """A PinChannel bound to a solver factorized on (J, w) at zero residual."""
    solver.factorize(J, torch.zeros(NS), weights=w)
    return PinChannel(rows, torch.as_tensor(gnorm), rcond=rcond).bind(solver)


@pytest.mark.parametrize(
    ("solver_cls", "rcond", "diag_shift"),
    [
        (NaiveEighSolver, 1e-12, 1e-8),
        (GramEighSolver, 1e-12, 1e-8),
        (AssembledSVDSolver, 1e-12, 1e-8),
        (NaiveEighSolver, 1e-8, 0.0),
        (NaiveEighSolver, 0.0, 1e-5),
    ],
)
def test_pin_channel_is_exact_at_any_conditioning(solver_cls, rcond, diag_shift):
    """M @ step(r) == r and M @ neutralize(d) == 0 for every solver and (rcond, diag_shift)."""
    J, w, q, E = _case()
    rows = _rows(w, q, E, 1.6, (3.0, 5.0))
    ch = _bound(solver_cls(rcond=rcond, diag_shift=diag_shift), J, w, rows, 4.0)
    r = torch.tensor([1e-3, -4e-4])
    dtheta, _ = ch.step(r)
    torch.testing.assert_close(ch._M @ dtheta, r, rtol=1e-11, atol=1e-14)
    d_free = torch.randn(NP)
    moved = float((ch._M @ d_free).abs().max())
    assert moved > 1e-3
    residue = ch._M @ ch.neutralize(d_free)
    torch.testing.assert_close(residue, torch.zeros(2), rtol=0, atol=1e-10 * moved)


def test_degenerate_energy_row_drops_to_number_only():
    """A flat spectrum drops the energy row from the Gram, and the number moment still lands."""
    J, w, q, E = _case(seed=5, e_const=True)
    ch = _bound(NaiveEighSolver(diag_shift=1e-8), J, w, _rows(w, q, E, 1.7, (3.0, 5.0)), 4.0)
    assert ch.rank == 1
    dtheta, length = ch.step(torch.tensor([2e-3, 9.0]))
    assert math.isfinite(length)
    torch.testing.assert_close((ch._M @ dtheta)[0], torch.tensor(2e-3), rtol=1e-11, atol=1e-14)


def test_metric_length_equals_relative_scale_move():
    """A pure rescale g -> (1+d)g reports relative Fisher-Rao length exactly d."""
    torch.manual_seed(7)
    q = 0.5 + torch.rand(NS)
    g = 0.5 + torch.rand(NS)
    w = 1.0 / (q * g)
    J = g[:, None] * torch.eye(NS, NP)  # theta_0 rescales g; the rest are orthogonal
    J[:, 0] = g
    E = 1.0 + 2.0 * torch.rand(NS)
    rows = _rows(w, q, E, 1.6, (float((g / q).sum()), 5.0), energy=False)
    ch = _bound(NaiveEighSolver(rcond=1e-12, diag_shift=0.0), J, w, rows, float((w * g * g).sum()))
    for delta in (1e-4, 1e-2):
        _, length = ch.step(torch.tensor([delta]))
        assert length == pytest.approx(delta, rel=1e-9)


def test_the_move_is_invariant_under_a_triangular_row_rotation():
    """Rotating rows and residual by the same invertible A leaves the move and neutralize fixed."""
    J, w, q, E = _case(seed=17)
    ebar_t, scales = 1.6, (3.0, 5.0)
    centered = _rows(w, q, E, ebar_t, scales)
    a10 = ebar_t * scales[0] / scales[1]  # the raw {n, e} basis: e_row = centered + a10 * n_row
    raw = torch.stack([centered[:, 0], centered[:, 1] + a10 * centered[:, 0]], dim=1)
    A = torch.tensor([[1.0, 0.0], [a10, 1.0]])

    def bound(rows):
        return _bound(NaiveEighSolver(diag_shift=1e-8), J, w, rows, 4.0)

    r = torch.tensor([7e-4, -3e-4])
    d_c, len_c = bound(centered).step(r)
    d_r, len_r = bound(raw).step(A @ r)
    torch.testing.assert_close(d_c, d_r, rtol=1e-9, atol=1e-12)
    assert len_c == pytest.approx(len_r, rel=1e-9)
    d_free = torch.randn(NP)
    torch.testing.assert_close(
        bound(centered).neutralize(d_free), bound(raw).neutralize(d_free), rtol=1e-9, atol=1e-12
    )
