import torch

# torch.special.modified_bessel_k{0,1} are non_differentiable upstream, so we wrap them in
# autograd.Functions. Derivatives call the wrappers (not the raw ops) so higher orders compose;
# generate_vmap_rule enables vmap, jvp enables forward-mode AD.


class _BesselFunction(torch.autograd.Function):
    """Base for a single-argument Bessel wrapper: subclasses give `forward` and `deriv`."""

    generate_vmap_rule = True

    @staticmethod
    def setup_context(ctx, inputs, output):
        (z,) = inputs
        ctx.save_for_backward(z)
        ctx.save_for_forward(z)

    @classmethod
    def backward(cls, ctx, grad_output):
        (z,) = ctx.saved_tensors
        return grad_output * cls.deriv(z)

    @classmethod
    def jvp(cls, ctx, gz):
        (z,) = ctx.saved_tensors
        return gz * cls.deriv(z)


class BesselK0(_BesselFunction):
    @staticmethod
    def forward(z):
        return torch.special.modified_bessel_k0(z)

    @staticmethod
    def deriv(z):
        return -bessel_k1(z)


class BesselK1(_BesselFunction):
    @staticmethod
    def forward(z):
        return torch.special.modified_bessel_k1(z)

    @staticmethod
    def deriv(z):
        return -(bessel_k0(z) + bessel_k1(z) / z)


class BesselZK1(_BesselFunction):
    """z * K_1(z) -> 1 as z -> 0."""

    @staticmethod
    def forward(z):
        return z * torch.special.modified_bessel_k1(z)

    @staticmethod
    def deriv(z):
        return -z * bessel_k0(z)


class BesselZ2K2(_BesselFunction):
    """z^2 * K_2(z) -> 2 as z -> 0, via z^2 K_2 = z^2 K_0 + 2 z K_1 (K_2 itself overflows at small
    z: fp32 below 1e-19, fp64 below 1e-154)."""

    @staticmethod
    def forward(z):
        k0 = torch.special.modified_bessel_k0(z)
        k1 = torch.special.modified_bessel_k1(z)
        return z * z * k0 + 2 * z * k1

    @staticmethod
    def deriv(z):
        return -z * bessel_zk1(z)


def bessel_k0(z):
    """K_0(z) with autograd support."""
    return BesselK0.apply(z)


def bessel_k1(z):
    """K_1(z) with autograd support."""
    return BesselK1.apply(z)


def _floor(z):
    """z floored at the dtype's smallest normal: K_n(z) ~ z^-n overflows below it, and 0*inf = nan.
    The floored products are already at their z->0 limits, as is the -z K_0(z) derivative (-> 0).
    z < 0 stays nan -- K_n is undefined there, and the clamp would hand back a plausible number."""
    return torch.where(z < 0, torch.nan, z.clamp(min=torch.finfo(z.dtype).tiny))


def bessel_zk1(z):
    """z * K_1(z) with autograd support; z floored, so z -> 0 gives 1."""
    return BesselZK1.apply(_floor(z))


def bessel_z2k2(z):
    """z^2 * K_2(z) with autograd support; z floored, so z -> 0 gives 2."""
    return BesselZ2K2.apply(_floor(z))
