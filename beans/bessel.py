import torch

# Derivative identity used throughout:
#   K_n'(z) = -K_{n-1}(z) - (n/z) K_n(z)
# Recurrence relation (used for n >= 2):
#   K_{n+1}(z) = K_{n-1}(z) + (2n/z) K_n(z)


class BesselK0(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z):
        k0 = torch.special.modified_bessel_k0(z)
        k1 = torch.special.modified_bessel_k1(z)
        ctx.save_for_backward(k1)
        return k0

    @staticmethod
    def backward(ctx, grad_output):
        (k1,) = ctx.saved_tensors
        # K_0'(z) = -K_1(z)
        grad_z = -grad_output * k1
        return grad_z.nan_to_num(nan=0.0)


class BesselK1(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z):
        k0 = torch.special.modified_bessel_k0(z)
        k1 = torch.special.modified_bessel_k1(z)
        ctx.save_for_backward(z, k0, k1)
        return k1

    @staticmethod
    def backward(ctx, grad_output):
        z, k0, k1 = ctx.saved_tensors
        # K_1'(z) = -K_0(z) - (1/z) K_1(z)
        grad_z = -grad_output * (k0 + k1 / z)
        return grad_z.nan_to_num(nan=0.0)


class BesselKn(torch.autograd.Function):
    """K_n(z) for integer order n >= 2, via upward recurrence from K_0 and K_1."""

    @staticmethod
    def forward(ctx, z, n):
        assert n >= 2

        k_prev = torch.special.modified_bessel_k0(z)
        k_curr = torch.special.modified_bessel_k1(z)
        for i in range(1, n):
            k_next = k_prev + (2.0 * i / z) * k_curr
            k_prev = k_curr
            k_curr = k_next
        # k_curr = K_n(z), k_prev = K_{n-1}(z)
        ctx.save_for_backward(z, k_prev, k_curr)
        ctx.n = n
        return k_curr

    @staticmethod
    def backward(ctx, grad_output):
        z, k_prev, k_curr = ctx.saved_tensors
        # K_n'(z) = -K_{n-1}(z) - (n/z) K_n(z)
        grad_z = -grad_output * (k_prev + (ctx.n / z) * k_curr)
        return grad_z.nan_to_num(nan=0.0), None


class BesselZK1(torch.autograd.Function):
    """z * K_1(z) — numerically stable as z -> 0 (approaches 1)."""

    @staticmethod
    def forward(ctx, z):
        k0 = torch.special.modified_bessel_k0(z)
        k1 = torch.special.modified_bessel_k1(z)
        zk1 = z * k1
        ctx.save_for_backward(z, k0)
        return zk1

    @staticmethod
    def backward(ctx, grad_output):
        z, k0 = ctx.saved_tensors
        # d/dz [z K_1(z)] = -z K_0(z)
        grad_z = -grad_output * z * k0
        return grad_z.nan_to_num(nan=0.0)


class BesselZ2K2(torch.autograd.Function):
    """z^2 * K_2(z) — numerically stable as z -> 0 (approaches 2).

    Uses z^2 K_2 = z^2 K_0 + 2 z K_1 (from the recurrence) to avoid
    computing K_2 directly, which overflows for small z.
    """

    @staticmethod
    def forward(ctx, z):
        k0 = torch.special.modified_bessel_k0(z)
        k1 = torch.special.modified_bessel_k1(z)
        zk1 = z * k1
        z2k0 = torch.where(z > 0, z * z * k0, torch.zeros_like(z))
        z2k2 = z2k0 + 2 * zk1
        ctx.save_for_backward(z, zk1)
        return z2k2

    @staticmethod
    def backward(ctx, grad_output):
        z, zk1 = ctx.saved_tensors
        # d/dz [z^2 K_2(z)] = -z^2 K_1(z) = -z (z K_1(z))
        grad_z = -grad_output * z * zk1
        return grad_z.nan_to_num(nan=0.0)


def bessel_k0(z):
    """K_0(z) with autograd support."""
    return BesselK0.apply(z)


def bessel_k1(z):
    """K_1(z) with autograd support."""
    return BesselK1.apply(z)


def bessel_kn(z, n):
    """K_n(z) for non-negative integer order n, with autograd support.

    Uses torch.special directly for n <= 1, upward recurrence for n >= 2.
    """
    if n == 0:
        return bessel_k0(z)
    if n == 1:
        return bessel_k1(z)
    return BesselKn.apply(z, n)


def bessel_zk1(z):
    """z * K_1(z) with autograd support, stable for small z."""
    return BesselZK1.apply(z)


def bessel_z2k2(z):
    """z^2 * K_2(z) with autograd support, stable for small z."""
    return BesselZ2K2.apply(z)
