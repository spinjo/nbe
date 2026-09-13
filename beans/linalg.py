"""Small dense linear algebra kernels."""


def matmul_small(A, B):
    """A @ B for small trailing matrices (n <= 4), contracted elementwise and broadcasting the
    batch axes, instead of through a batched GEMM."""
    return (A.unsqueeze(-1) * B.unsqueeze(-3)).sum(-2)
