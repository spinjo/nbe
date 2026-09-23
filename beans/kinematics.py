import torch

UNIFORM_ANGLE_DENSITY = 1 / (4 * torch.pi)  # isotropic density in (phi, cos theta)

_SIGN_CACHE = {}


def matmul_small(A, B):
    """A @ B for small trailing matrices (n <= 4), contracted elementwise and broadcasting the
    batch axes, instead of through a batched GEMM."""
    return (A.unsqueeze(-1) * B.unsqueeze(-3)).sum(-2)


def _tiny(p):
    return torch.finfo(p.dtype).tiny ** 0.2


def _minkowski_sign(p):
    """outer(g, g) for g = diag(1, -1, -1, -1), so M -> g M g is one elementwise multiply."""
    key = (p.device, p.dtype)
    sign = _SIGN_CACHE.get(key)
    if sign is None:
        g = torch.tensor([1, -1, -1, -1], device=p.device, dtype=p.dtype)
        sign = g.unsqueeze(-1) * g
        _SIGN_CACHE[key] = sign
    return sign


def get_mass(p):
    mass2 = p[..., 0].square() - p[..., 1:].square().sum(dim=-1)
    return mass2.clamp(min=_tiny(p)).sqrt()


def minkowski_inner(p1, p2):
    return p1[..., 0] * p2[..., 0] - (p1[..., 1:] * p2[..., 1:]).sum(dim=-1)


def sample_spherical_angles(shape, device=None, dtype=None):
    """Isotropic (phi, theta) at the constant density UNIFORM_ANGLE_DENSITY."""
    phi = 2 * torch.pi * torch.rand(shape, device=device, dtype=dtype)
    u = torch.rand(shape, device=device, dtype=dtype)
    theta = torch.arccos(2 * u - 1)
    return phi, theta


def spherical_to_cartesian(r, phi, theta):
    sin_theta = theta.sin()
    return r * sin_theta * phi.cos(), r * sin_theta * phi.sin(), r * theta.cos()


def restframe_boost(p):
    tiny = _tiny(p)
    beta = p[..., 1:] / p[..., :1]
    beta2 = (beta**2).sum(dim=-1, keepdim=True)
    gamma = torch.rsqrt(torch.clamp_min(1 - beta2, min=tiny))
    boost = -gamma * beta

    scale = (gamma - 1) / torch.clamp_min(beta2, min=tiny)
    outer = beta.unsqueeze(-1) * beta.unsqueeze(-2)
    rot = torch.eye(3, device=p.device, dtype=p.dtype) + scale.unsqueeze(-1) * outer

    row0 = torch.cat((gamma, boost), dim=-1)
    lower = torch.cat((boost.unsqueeze(-1), rot), dim=-1)
    trafo = torch.cat((row0.unsqueeze(-2), lower), dim=-2)
    return trafo


@torch.compile
def trafo_to_z_axis(p1, p2):
    """Construct the transformation to the rest frame of p1 + p2 that rotates p1 onto +z."""
    tiny = _tiny(p1)
    boost = restframe_boost(p1 + p2)

    p1_3 = matmul_small(boost, p1.unsqueeze(-1)).squeeze(-1)[..., 1:]
    kx, ky, kz = p1_3.unbind(dim=-1)
    k = p1_3.norm(dim=-1).clamp(min=tiny)
    kT = (kx**2 + ky**2).sqrt().clamp(min=tiny)
    c = kz / k

    zeros = torch.zeros_like(c)
    ones = torch.ones_like(c)
    nx, ny = kx / k, ky / k
    off_diag = -(1 - c) * kx * ky / kT**2
    rotation = torch.stack(
        [
            torch.stack([ones, zeros, zeros, zeros], dim=-1),
            torch.stack([zeros, c + (1 - c) * ky**2 / kT**2, off_diag, -nx], dim=-1),
            torch.stack([zeros, off_diag, c + (1 - c) * kx**2 / kT**2, -ny], dim=-1),
            torch.stack([zeros, nx, ny, c], dim=-1),
        ],
        dim=-2,
    )

    trafo = matmul_small(rotation, boost)
    trafo_inv = trafo.transpose(-1, -2) * _minkowski_sign(p1)

    return trafo, trafo_inv
