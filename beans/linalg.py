"""Closed-form eigendecomposition of a symmetric arrowhead matrix, batched and elementwise.

    M = [[a, z1, z2], [z1, s1, 0], [z2, 0, s2]],  s1 <= s2

An eigenvector is v ~ (1, z1/d1, z2/d2) with d_i = mu - s_i, so the two secular cubics below are
each written in the distance from their own pole and the subdominant roots come from deflating the
dominant one, never from Cardano.
"""

import math

import torch

_TWO_PI_3 = 2.0 * math.pi / 3.0


def _cubic_roots(c2, c1, c0):
    """The three real roots of t^3 + c2 t^2 + c1 t + c0, unsorted (trigonometric form)."""
    q = c2 / 3.0
    p = c1 - c2 * q
    r = c0 + q * (2.0 * q * q - c1)
    m2 = (-p / 3.0).clamp(min=0.0)
    m = 2.0 * m2.sqrt()
    denom = (m2 * m).clamp(min=torch.finfo(c2.dtype).tiny)
    theta = (-r / denom).clamp(-1.0, 1.0).acos() / 3.0
    w = torch.stack([(theta - k * _TWO_PI_3).cos() for k in range(3)], dim=-1)
    return w * m[..., None] - q[..., None]


def _newton(t, c2, c1, c0):
    for _ in range(2):
        val = ((t + c2) * t + c1) * t + c0
        slope = (3.0 * t + 2.0 * c2) * t + c1
        t = t - val / torch.where(slope == 0, torch.ones_like(slope), slope)
    return t


def _sorted3(a, b, c):
    """(..., 3) ascending, via a three-wire network rather than a sort kernel."""
    a, b = torch.minimum(a, b), torch.maximum(a, b)
    b, c = torch.minimum(b, c), torch.maximum(b, c)
    a, b = torch.minimum(a, b), torch.maximum(a, b)
    return torch.stack([a, b, c], dim=-1)


def _secular_cubic(head, gap, arm2, zz):
    """t^3 + c2 t^2 + c1 t + c0 for t = mu - s: the head measured from the pole s, the other pole
    `gap` away, and `arm2` the arm sitting on s itself."""
    return -(head + gap), head * gap - zz, arm2 * gap


def _deflated_roots(seed, c2, c1, c0):
    """Roots ascending: the dominant one is polished from `seed`, the other two deflate off it."""
    k = seed.abs().argmax(dim=-1, keepdim=True)
    dominant = _newton(seed.gather(-1, k).squeeze(-1), c2, c1, c0)
    safe = torch.where(dominant == 0, torch.ones_like(dominant), dominant)
    root_product = -c0 / safe
    root_sum = (c1 - root_product) / safe
    disc = (root_sum * root_sum - 4.0 * root_product).clamp(min=0.0).sqrt()
    big = 0.5 * (root_sum + torch.copysign(disc, root_sum))
    safe_big = torch.where(big == 0, torch.ones_like(big), big)
    small = torch.where(big == 0, torch.zeros_like(big), root_product / safe_big)
    return _sorted3(dominant, big, small)


def arrowhead_eigh(a, z, s):
    """(mu ascending (..., 3), V (..., 3, 3) with the eigenvectors as columns) for the arrowhead
    with head `a` (which carries the batch), arms `z` (..., 2) and ascending poles `s` (..., 2).
    Signs are canonical (v_0 >= 0), so the frame is continuous in `a`; zero arms give exactly I.
    """
    z1, z2 = z.unbind(dim=-1)
    s1, s2 = s.unbind(dim=-1)
    g = s2 - s1
    zz = z1 * z1 + z2 * z2
    a1, a2 = a - s1, a - s2
    cubic1 = _secular_cubic(a1, g, z1 * z1, zz)
    cubic2 = _secular_cubic(a2, -g, z2 * z2, zz)
    seed = _cubic_roots(*cubic1)
    d1 = _deflated_roots(seed, *cubic1)
    d2 = _deflated_roots(seed - g[..., None], *cubic2)
    mu = d1 + s1[..., None]

    z1d2, z2d1 = z1[..., None] * d2, z2[..., None] * d1
    z1z2 = (z1 * z2)[..., None].expand_as(d1)
    amu = a[..., None] - mu
    adjugate_columns = torch.stack(
        [
            torch.stack([d1 * d2, z1d2, z2d1], dim=-1),
            torch.stack([z1d2, -(amu * d2 + (z2 * z2)[..., None]), z1z2], dim=-1),
            torch.stack([z2d1, z1z2, -(amu * d1 + (z1 * z1)[..., None])], dim=-1),
        ],
        dim=-2,
    )
    norms = adjugate_columns.square().sum(-1)
    k = torch.where(norms[..., 0] > 0, 0, 1 + norms[..., 1:].argmax(dim=-1)).unsqueeze(-1)
    v = adjugate_columns.gather(-2, k[..., None].expand(*k.shape, 3)).squeeze(-2)
    pivot = v.gather(-1, k)
    v = torch.where(pivot < 0, -v, v)
    return mu, (v / norms.gather(-1, k).sqrt()).transpose(-1, -2)


def matmul_small(A, B):
    """A @ B for small trailing matrices (n <= 4), contracted elementwise and broadcasting the
    batch axes, instead of through a batched GEMM."""
    return (A.unsqueeze(-1) * B.unsqueeze(-3)).sum(-2)
