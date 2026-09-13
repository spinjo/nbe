"""The small-matrix contraction in beans/linalg.py."""

import torch

from beans.linalg import matmul_small


def test_matmul_small_is_matmul():
    """The unrolled 3x3 contraction reproduces torch's matmul."""
    gen = torch.Generator().manual_seed(5)
    A = torch.randn(4, 6, 3, 3, generator=gen, dtype=torch.float64)
    B = torch.randn(4, 6, 3, 3, generator=gen, dtype=torch.float64)
    assert torch.allclose(matmul_small(A, B), A @ B, atol=1e-14)


def test_matmul_small_broadcasts_the_batch_axes():
    """The observed leg's frame is (Ns, 1, 3, 3) against (Ns, N, 3, 3) kernels, and matmul would
    first materialise the expansion."""
    gen = torch.Generator().manual_seed(6)
    A = torch.randn(4, 1, 3, 3, generator=gen, dtype=torch.float64)
    B = torch.randn(4, 6, 3, 3, generator=gen, dtype=torch.float64)
    assert torch.allclose(matmul_small(A, B), A @ B, atol=1e-14)
    assert torch.allclose(matmul_small(B, A), B @ A, atol=1e-14)
