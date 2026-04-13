import torch

# Identities used below:
#   K_1'(z) = -K_0(z) - (1/z) K_1(z)   =>  d/dz [z K_1(z)] = -z K_0(z)
#   K_2(z)  = K_0(z) + (2/z) K_1(z)     =>  z^2 K_2(z) = z^2 K_0(z) + 2 z K_1(z)
#                                         =>  d/dz [z^2 K_2(z)] = -z^2 K_1(z)


class BesselZK1(torch.autograd.Function):
    """z * K_1(z) — numerically stable as z -> 0 (approaches 1)."""

    @staticmethod
    def forward(ctx, z):
        k0 = torch.special.modified_bessel_k0(z)
        k1 = torch.special.modified_bessel_k1(z)
        ctx.save_for_backward(z, k0)
        return z * k1

    @staticmethod
    def backward(ctx, grad_output):
        z, k0 = ctx.saved_tensors
        return -grad_output * z * k0


class BesselZ2K2(torch.autograd.Function):
    """z^2 * K_2(z) — numerically stable as z -> 0 (approaches 2).

    Uses z^2 K_2 = z^2 K_0 + 2 z K_1 to avoid computing K_2 directly,
    which overflows for small z.
    """

    @staticmethod
    def forward(ctx, z):
        k0 = torch.special.modified_bessel_k0(z)
        k1 = torch.special.modified_bessel_k1(z)
        zk1 = z * k1
        ctx.save_for_backward(z, zk1)
        return z * z * k0 + 2 * zk1

    @staticmethod
    def backward(ctx, grad_output):
        z, zk1 = ctx.saved_tensors
        return -grad_output * z * zk1


def bessel_zk1(z):
    """z * K_1(z) with autograd support, stable for small z."""
    return BesselZK1.apply(z)


def bessel_z2k2(z):
    """z^2 * K_2(z) with autograd support, stable for small z."""
    return BesselZ2K2.apply(z)
