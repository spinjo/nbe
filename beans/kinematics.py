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


def onshell_restframe_boost(p, mass):
    """The boost (..., 4, 4) into the rest frame of p of known mass (..., 1): from gamma = E/m and
    gamma*beta = p/m, exact where 1 - beta^2 would lose eps*gamma^2 (a hot decay)."""
    m = mass.clamp_min(_tiny(p))
    gamma, gb = p[..., :1] / m, p[..., 1:] / m
    # (gamma - 1)/beta^2 beta beta^T = (gamma beta)(gamma beta)^T/(gamma + 1), no cancellation
    outer = gb.unsqueeze(-1) * gb.unsqueeze(-2) / (gamma + 1).unsqueeze(-1)
    rot = torch.eye(3, device=p.device, dtype=p.dtype) + outer
    row0 = torch.cat((gamma, -gb), dim=-1)
    lower = torch.cat((-gb.unsqueeze(-1), rot), dim=-1)
    return torch.cat((row0.unsqueeze(-2), lower), dim=-2)


@torch.compile
def trafo_to_z_axis(p1, Q, mass):
    """(lab -> frame, frame -> lab) for the rest frame of Q at its mass (..., 1), the one a map
    at e_cm = mass draws in, turned so that p1 lies along +z."""
    tiny = _tiny(p1)
    boost = onshell_restframe_boost(Q, mass)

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
