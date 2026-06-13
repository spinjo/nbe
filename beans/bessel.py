import torch

# torch.special.modified_bessel_k{0,1} are non_differentiable upstream, so we
# wrap them in autograd.Functions. Backwards and jvps call the autograd-tracked
# wrappers below (not the raw ops) so higher-order derivatives compose.
# generate_vmap_rule enables composition with vmap; jvp enables forward-mode AD.
#
# Identities:
#   K_0'(z) = -K_1(z)
#   K_1'(z) = -K_0(z) - (1/z) K_1(z)
#   d/dz [z K_1(z)] = -z K_0(z)
#   d/dz [z^2 K_2(z)] = -z^2 K_1(z),  with z^2 K_2(z) = z^2 K_0(z) + 2 z K_1(z)


class BesselK0(torch.autograd.Function):
    generate_vmap_rule = True

    @staticmethod
    def forward(z):
        return torch.special.modified_bessel_k0(z)

    @staticmethod
    def setup_context(ctx, inputs, output):
        (z,) = inputs
        ctx.save_for_backward(z)
        ctx.save_for_forward(z)

    @staticmethod
    def backward(ctx, grad_output):
        (z,) = ctx.saved_tensors
        return -grad_output * bessel_k1(z)

    @staticmethod
    def jvp(ctx, gz):
        (z,) = ctx.saved_tensors
        return -gz * bessel_k1(z)


class BesselK1(torch.autograd.Function):
    generate_vmap_rule = True

    @staticmethod
    def forward(z):
        return torch.special.modified_bessel_k1(z)

    @staticmethod
    def setup_context(ctx, inputs, output):
        (z,) = inputs
        ctx.save_for_backward(z)
        ctx.save_for_forward(z)

    @staticmethod
    def backward(ctx, grad_output):
        (z,) = ctx.saved_tensors
        return -grad_output * (bessel_k0(z) + bessel_k1(z) / z)

    @staticmethod
    def jvp(ctx, gz):
        (z,) = ctx.saved_tensors
        return -gz * (bessel_k0(z) + bessel_k1(z) / z)


class BesselZK1(torch.autograd.Function):
    """z * K_1(z) -- numerically stable as z -> 0 (approaches 1)."""

    generate_vmap_rule = True

    @staticmethod
    def forward(z):
        return z * torch.special.modified_bessel_k1(z)

    @staticmethod
    def setup_context(ctx, inputs, output):
        (z,) = inputs
        ctx.save_for_backward(z)
        ctx.save_for_forward(z)

    @staticmethod
    def backward(ctx, grad_output):
        (z,) = ctx.saved_tensors
        return -grad_output * z * bessel_k0(z)

    @staticmethod
    def jvp(ctx, gz):
        (z,) = ctx.saved_tensors
        return -gz * z * bessel_k0(z)


class BesselZ2K2(torch.autograd.Function):
    """z^2 * K_2(z) -- numerically stable as z -> 0 (approaches 2).

    Uses z^2 K_2 = z^2 K_0 + 2 z K_1 to avoid computing K_2 directly,
    which overflows for small z.
    """

    generate_vmap_rule = True

    @staticmethod
    def forward(z):
        k0 = torch.special.modified_bessel_k0(z)
        k1 = torch.special.modified_bessel_k1(z)
        return z * z * k0 + 2 * z * k1

    @staticmethod
    def setup_context(ctx, inputs, output):
        (z,) = inputs
        ctx.save_for_backward(z)
        ctx.save_for_forward(z)

    @staticmethod
    def backward(ctx, grad_output):
        (z,) = ctx.saved_tensors
        return -grad_output * z * bessel_zk1(z)

    @staticmethod
    def jvp(ctx, gz):
        (z,) = ctx.saved_tensors
        return -gz * z * bessel_zk1(z)


def bessel_k0(z):
    """K_0(z) with autograd support."""
    return BesselK0.apply(z)


def bessel_k1(z):
    """K_1(z) with autograd support."""
    return BesselK1.apply(z)


def bessel_zk1(z):
    """z * K_1(z) with autograd support, stable for small z."""
    return BesselZK1.apply(z)


def bessel_z2k2(z):
    """z^2 * K_2(z) with autograd support, stable for small z."""
    return BesselZ2K2.apply(z)
