"""The closed-form arrowhead eigensolver and the small-matrix contraction (beans/linalg.py).

The solver replaces a batched `eigh` on the neff matter Hamiltonian, so the bar is not "close to
eigh" but "at least as good as eigh where eigh is hard": the matter-dominated corner, where the
spectrum spans 1e9 gaps and every textbook analytic 3x3 route collapses.
"""

import pytest
import torch

from beans.linalg import arrowhead_eigh, matmul_small


def build(a, z, s):
    """The dense (..., 3, 3) arrowhead the solver is given implicitly."""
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


def residual(M, mu, V):
    """max |M v - mu v| and |V^T V - 1|, both relative to ||M||."""
    scale = M.abs().amax(dim=(-2, -1)).clamp(min=1e-300)
    res = (M @ V - V * mu.unsqueeze(-2)).abs().amax(dim=(-2, -1)) / scale
    orth = (V.mT @ V - torch.eye(3, dtype=M.dtype)).abs().amax(dim=(-2, -1))
    return float(res.max()), float(orth.max())


# built at import time, so the dtype is spelled out: the fp64 fixture has not run yet
Z = torch.tensor([0.7, -0.4], dtype=torch.float64)
S = torch.tensor([-0.3, 1.9], dtype=torch.float64)


@pytest.mark.parametrize(
    "head",
    [
        torch.randn(500, generator=torch.Generator().manual_seed(0), dtype=torch.float64),
        -torch.logspace(0, 14, 500, dtype=torch.float64),  # the matter-dominated sweep
        torch.full((5,), -0.3, dtype=torch.float64),  # head sitting exactly on a pole
        torch.zeros(3, dtype=torch.float64),
    ],
)
def test_it_solves_the_eigenproblem_it_was_given(head):
    mu, V = arrowhead_eigh(head, Z, S)
    res, orth = residual(build(head, Z, S), mu, V)
    assert res < 1e-14 and orth < 1e-14
    assert bool((mu[..., 1:] >= mu[..., :-1]).all())  # ASCENDING, as the species labels assume


def test_it_beats_eigh_where_the_matter_potential_dwarfs_the_splittings():
    """The whole point. At ||M||/gap ~ 1e12 the eigenvectors are still perfectly well determined
    -- the two small states are those of the 2x2 block the rank-one term never touches -- but any
    route through the characteristic polynomial's coefficients has lost them by then. The
    arrowhead form never mixes the two scales: it solves for the DISTANCES mu - s_i directly."""
    head = -torch.logspace(6, 12, 40, dtype=torch.float64)
    M = build(head, Z, S)
    mu, V = arrowhead_eigh(head, Z, S)
    res, orth = residual(M, mu, V)
    assert res < 1e-13 and orth < 1e-15
    # the two subdominant eigenvectors converge on the poles' own 2x2 eigenbasis, i.e. e2 and e3
    assert float((V[..., 1:].abs() - torch.eye(3, dtype=M.dtype)[:, 1:]).abs().max()) < 1e-5


def test_a_deflated_arrowhead_returns_exactly_the_identity():
    """z = 0 (the null-mixing arm) leaves M diagonal, and the first adjugate column vanishes with
    it. The frame must come back as EXACTLY the identity -- no signs, no permutation -- so that
    the three eigenstates march as independent no-mixing flavours."""
    head = -torch.rand(9, dtype=torch.float64) * 10.0
    mu, V = arrowhead_eigh(
        head, torch.zeros(2, dtype=torch.float64), torch.tensor([1.0, 2.0], dtype=torch.float64)
    )
    assert torch.equal(V, torch.eye(3, dtype=torch.float64).expand_as(V))
    assert torch.allclose(
        mu, torch.stack([head, torch.ones_like(head), 2 * torch.ones_like(head)], -1)
    )


@pytest.mark.parametrize(
    "z",
    [torch.tensor([0.0, -0.4], dtype=torch.float64), torch.tensor([0.7, 0.0], dtype=torch.float64)],
)
def test_a_half_deflated_arrowhead_still_solves(z):
    head = torch.randn(200, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    mu, V = arrowhead_eigh(head, z, S)
    res, orth = residual(build(head, z, S), mu, V)
    assert res < 1e-10 and orth < 1e-10


def test_degenerate_poles_are_fine():
    """s1 == s2 is a repeated pole, not a repeated eigenvalue: the arm direction still picks out
    one combination and its orthogonal complement stays an eigenvector."""
    head = torch.randn(200, generator=torch.Generator().manual_seed(4), dtype=torch.float64)
    s = torch.tensor([1.0, 1.0], dtype=torch.float64)
    mu, V = arrowhead_eigh(head, Z, s)
    res, orth = residual(build(head, Z, s), mu, V)
    assert res < 1e-14 and orth < 1e-14


def test_the_column_signs_never_flip_as_the_matter_term_sweeps():
    """The frame-rate meter finite-differences V between march steps, so a sign flip would read as
    an infinitely fast frame. Interlacing pins sign(v_0) = sign(d1 d2) per eigenstate, so the
    canonical choice is constant over the whole family -- eigh's is not."""
    head = -torch.logspace(-6, 12, 400, dtype=torch.float64)
    _, V = arrowhead_eigh(head, Z, S)
    signs = V[:, 0, :].sign()
    assert bool((signs == 1.0).all())  # v_0 > 0 for all three, at every point of the sweep
    assert float((V[1:] - V[:-1]).abs().max()) < 0.5  # ... hence a continuous frame, no jumps


def test_the_solver_matches_eigh_projector_by_projector():
    """Signs are conventional, so the invariant comparison is v v^T -- which is all the ATAO path
    ever uses."""
    head = -torch.logspace(-6, 5, 300, dtype=torch.float64)
    M = build(head, Z, S)
    mu, V = arrowhead_eigh(head, Z, S)
    lam, U = torch.linalg.eigh(M)
    scale = M.abs().amax(dim=(-2, -1), keepdim=True)[..., 0]
    assert float(((mu - lam) / scale).abs().max()) < 1e-14
    P = V.mT.unsqueeze(-1) * V.mT.unsqueeze(-2)
    Q = U.mT.unsqueeze(-1) * U.mT.unsqueeze(-2)
    assert torch.allclose(P, Q, atol=1e-12)


# --- matmul_small ---------------------------------------------------------------------------------


def test_matmul_small_is_matmul():
    gen = torch.Generator().manual_seed(5)
    A = torch.randn(4, 6, 3, 3, generator=gen, dtype=torch.float64)
    B = torch.randn(4, 6, 3, 3, generator=gen, dtype=torch.float64)
    assert torch.allclose(matmul_small(A, B), A @ B, atol=1e-14)


def test_matmul_small_broadcasts_the_batch_axes():
    """The observed leg's frame is (Ns, 1, 3, 3) against (Ns, N, 3, 3) kernels; `@` would first
    materialise the expansion."""
    gen = torch.Generator().manual_seed(6)
    A = torch.randn(4, 1, 3, 3, generator=gen, dtype=torch.float64)
    B = torch.randn(4, 6, 3, 3, generator=gen, dtype=torch.float64)
    assert torch.allclose(matmul_small(A, B), A @ B, atol=1e-14)
    assert torch.allclose(matmul_small(B, A), B @ A, atol=1e-14)
