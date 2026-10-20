import torch


class _BesselFunction(torch.autograd.Function):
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
    @staticmethod
    def forward(z):
        return z * torch.special.modified_bessel_k1(z)

    @staticmethod
    def deriv(z):
        return -z * bessel_k0(z)


class BesselZ2K2(_BesselFunction):
    @staticmethod
    def forward(z):
        k0 = torch.special.modified_bessel_k0(z)
        k1 = torch.special.modified_bessel_k1(z)
        return z * z * k0 + 2 * z * k1

    @staticmethod
    def deriv(z):
        return -z * bessel_zk1(z)


# e^z K(z): finite where K underflows
class BesselK0e(_BesselFunction):
    @staticmethod
    def forward(z):
        return torch.special.scaled_modified_bessel_k0(z)

    @staticmethod
    def deriv(z):
        return bessel_k0e(z) - bessel_k1e(z)


class BesselK1e(_BesselFunction):
    @staticmethod
    def forward(z):
        return torch.special.scaled_modified_bessel_k1(z)

    @staticmethod
    def deriv(z):
        return bessel_k1e(z) * (1 - 1 / z) - bessel_k0e(z)


class BesselZK1e(_BesselFunction):
    @staticmethod
    def forward(z):
        return z * torch.special.scaled_modified_bessel_k1(z)

    @staticmethod
    def deriv(z):
        return z * (bessel_k1e(z) - bessel_k0e(z))


class BesselZ2K2e(_BesselFunction):
    @staticmethod
    def forward(z):
        k0 = torch.special.scaled_modified_bessel_k0(z)
        k1 = torch.special.scaled_modified_bessel_k1(z)
        return z * z * k0 + 2 * z * k1

    @staticmethod
    def deriv(z):
        return z * z * (bessel_k0e(z) - bessel_k1e(z)) + 2 * z * bessel_k1e(z)


def bessel_k0(z):
    return BesselK0.apply(z)


def bessel_k0e(z):
    return BesselK0e.apply(z)


def bessel_k1e(z):
    return BesselK1e.apply(z)


def bessel_k1(z):
    return BesselK1.apply(z)


def _floor(z):
    return torch.where(z < 0, torch.nan, z.clamp(min=torch.finfo(z.dtype).tiny))


def bessel_zk1(z):
    return BesselZK1.apply(_floor(z))


def bessel_z2k2(z):
    return BesselZ2K2.apply(_floor(z))


def bessel_zk1e(z):
    return BesselZK1e.apply(_floor(z))


def bessel_z2k2e(z):
    return BesselZ2K2e.apply(_floor(z))
