import torch

from beans.linalg import matmul_small

_CONST_CACHE = {}


def _get_eye3(device, dtype):
    key = ("eye3", device, dtype)
    t = _CONST_CACHE.get(key)
    if t is None:
        t = torch.eye(3, device=device, dtype=dtype)
        _CONST_CACHE[key] = t
    return t


def _get_minkowski_diag(device, dtype):
    key = ("g_diag", device, dtype)
    t = _CONST_CACHE.get(key)
    if t is None:
        t = torch.tensor([1, -1, -1, -1], device=device, dtype=dtype)
        _CONST_CACHE[key] = t
    return t


def get_mass(p, tiny=None):
    tiny = torch.finfo(p.dtype).tiny ** 0.2 if tiny is None else tiny

    mass2 = p[..., 0].square() - p[..., 1:].square().sum(dim=-1)
    mass = mass2.clamp(min=tiny).sqrt()
    return mass


def minkowski_inner(p1, p2):
    inner = p1[..., 0] * p2[..., 0] - (p1[..., 1:] * p2[..., 1:]).sum(dim=-1)
    return inner


def sample_spherical_angles(shape, device=None, dtype=None):
    phi = 2 * torch.pi * torch.rand(shape, device=device, dtype=dtype)
    prob_phi = 1 / (2 * torch.pi)

    u = torch.rand(shape, device=device, dtype=dtype)
    theta = torch.arccos(2 * u - 1)
    prob_costheta = 1 / 2

    prob = prob_phi * prob_costheta
    return phi, theta, prob


def spherical_to_cartesian(r, phi, theta):
    sin_theta = theta.sin()
    return r * sin_theta * phi.cos(), r * sin_theta * phi.sin(), r * theta.cos()


def restframe_boost(p, tiny=None):
    """Construct boost to rest frame."""
    tiny = torch.finfo(p.dtype).tiny ** 0.2 if tiny is None else tiny
    beta = p[..., 1:] / p[..., :1]
    beta2 = (beta**2).sum(dim=-1, keepdim=True)
    gamma = torch.rsqrt(torch.clamp_min(1 - beta2, min=tiny))
    boost = -gamma * beta

    eye3 = _get_eye3(p.device, p.dtype)
    eye3 = eye3.reshape(*(1,) * len(p.shape[:-1]), 3, 3).expand(*p.shape[:-1], 3, 3)
    scale = (gamma - 1) / torch.clamp_min(beta2, min=tiny)
    outer = beta.unsqueeze(-1) * beta.unsqueeze(-2)
    rot = eye3 + scale.unsqueeze(-1) * outer

    row0 = torch.cat((gamma, boost), dim=-1)
    lower = torch.cat((boost.unsqueeze(-1), rot), dim=-1)
    trafo = torch.cat((row0.unsqueeze(-2), lower), dim=-2)
    return trafo


def trafo_to_z_axis(p1, p2, tiny=None):
    """Construct transformation to boost two momenta p1, p2 to the rest frame
    and align with +z and -z."""
    tiny = torch.finfo(p1.dtype).tiny ** 0.2 if tiny is None else tiny
    boost = restframe_boost(p1 + p2, tiny=tiny)

    p1_3 = matmul_small(boost, p1.unsqueeze(-1)).squeeze(-1)[..., 1:]
    kx, ky, kz = p1_3.unbind(dim=-1)
    k = p1_3.norm(dim=-1).clamp(min=tiny)
    kT = (kx**2 + ky**2).sqrt().clamp(min=tiny)
    c = kz / k

    zeros = torch.zeros_like(c)
    ones = torch.ones_like(c)
    rotation = torch.stack(
        [
            torch.stack([ones, zeros, zeros, zeros], dim=-1),
            torch.stack(
                [zeros, c + (1 - c) * ky**2 / kT**2, -(1 - c) * kx * ky / kT**2, -kx / k], dim=-1
            ),
            torch.stack(
                [zeros, -(1 - c) * kx * ky / kT**2, c + (1 - c) * kx**2 / kT**2, -ky / k], dim=-1
            ),
            torch.stack([zeros, kx / k, ky / k, c], dim=-1),
        ],
        dim=-2,
    )

    trafo = matmul_small(rotation, boost)

    g = _get_minkowski_diag(p1.device, p1.dtype)
    trafo_inv = trafo.transpose(-1, -2) * g.unsqueeze(-1) * g  # g @ . @ g, g diagonal

    return trafo, trafo_inv
