"""Closed-form eigen-decomposition of a symmetric ARROWHEAD matrix, batched and elementwise.

    M = [[a, z1, z2], [z1, s1, 0], [z2, 0, s2]] ,  s1 <= s2

is the shape any "fixed matrix + a rank-one term along one axis" family collapses onto after a
single rotation that leaves that axis alone, so a whole one-parameter family of 3x3 eigenproblems
costs one pass of elementwise arithmetic instead of a batched `eigh` (a cuSOLVER Jacobi that
carries a ~8.5 KB workspace PER MATRIX and runs ~9x slower here).

The accuracy is the point, not a bonus. An arrowhead eigenvector is
`v ~ (1, z1/d1, z2/d2)` with `d_i = mu - s_i`, so a solver is forward-stable exactly when it
delivers the DISTANCES d_i, not mu itself, to full relative accuracy. Hence the two shifted
secular cubics below: each is written in the variable measured from its own pole, and the two
subdominant roots are recovered by DEFLATING the dominant one rather than by Cardano, whose
absolute error would swamp a root many orders smaller. Measured against a 60-digit reference on
the neff matter Hamiltonian the projector error stays at 4e-15 up to ||M||/gap ~ 1e9, i.e. at or
below `torch.linalg.eigh`; the textbook route (Cardano + Frobenius covariants) is already 1e-4
wrong at 1e6 and useless beyond.
"""

import math

import torch

_TWO_PI_3 = 2.0 * math.pi / 3.0


def _cubic_roots(c2, c1, c0):
    """The three real roots of t^3 + c2 t^2 + c1 t + c0 (trigonometric form), unsorted.

    Every cubic reached here is a symmetric matrix's characteristic polynomial, so the three roots
    are real and the discriminant clamps below are inert except at roundoff.
    """
    q = c2 / 3.0
    p = c1 - c2 * q  # depressed cubic w^3 + p w + r, with t = w - q
    r = c0 + q * (2.0 * q * q - c1)
    m2 = (-p / 3.0).clamp(min=0.0)
    m = 2.0 * m2.sqrt()
    denom = (m2 * m).clamp(min=torch.finfo(c2.dtype).tiny)
    theta = (-r / denom).clamp(-1.0, 1.0).acos() / 3.0
    w = torch.stack([(theta - k * _TWO_PI_3).cos() for k in range(3)], dim=-1)
    return w * m[..., None] - q[..., None]


def _newton(t, c2, c1, c0, steps=2):
    for _ in range(steps):
        val = ((t + c2) * t + c1) * t + c0
        slope = (3.0 * t + 2.0 * c2) * t + c1
        t = t - val / torch.where(slope == 0, torch.ones_like(slope), slope)
    return t


def _sorted3(a, b, c):
    """(..., 3) ascending -- a three-wire sorting network, so no sort kernel on 3 elements."""
    a, b = torch.minimum(a, b), torch.maximum(a, b)
    b, c = torch.minimum(b, c), torch.maximum(b, c)
    a, b = torch.minimum(a, b), torch.maximum(a, b)
    return torch.stack([a, b, c], dim=-1)


def _deflated_roots(guess, c2, c1, c0):
    """Roots of the monic cubic, ASCENDING, subdominant ones obtained by deflation.

    Cardano's error is absolute in the DOMINANT root's scale, which destroys a root orders of
    magnitude smaller -- precisely the case here, where the matter potential dwarfs the mass
    splittings. So only the dominant root is read off (and Newton-polished, since it is
    well separated), and the other two come from the exact symmetric functions
    `t2 t3 = -c0/t1` and `t2 + t3 = (c1 - t2 t3)/t1`. Both forms are free of cancellation
    when |t1| dominates, where `c2 + t1` -- the textbook deflation -- loses every digit.

    `guess` is any approximate root triple -- the dominant entry only has to land in that root's
    basin, which Newton then closes.
    """
    k = guess.abs().argmax(dim=-1, keepdim=True)
    t1 = _newton(guess.gather(-1, k).squeeze(-1), c2, c1, c0)
    nz = torch.where(t1 == 0, torch.ones_like(t1), t1)
    prod = -c0 / nz
    summ = (c1 - prod) / nz
    disc = (summ * summ - 4.0 * prod).clamp(min=0.0).sqrt()
    big = 0.5 * (summ + torch.copysign(disc, summ))  # the stable branch of the quadratic
    nzb = torch.where(big == 0, torch.ones_like(big), big)
    small = torch.where(big == 0, torch.zeros_like(big), prod / nzb)
    return _sorted3(t1, big, small)


def arrowhead_eigh(a, z, s):
    """(mu (..., 3) ASCENDING, V (..., 3, 3) orthonormal columns) of the arrowhead built from
    head `a`, arms `z` (..., 2) and poles `s` (..., 2), the latter ASCENDING.

    `a` carries the batch; `z` and `s` broadcast against it (per march step they are constants).
    Column signs are canonical: the adjugate column picked below is taken with a positive pivot, so
    generically v_0 > 0, and interlacing fixes sign(v_0) = sign(d1 d2) per eigenstate -- CONSTANT
    along a one-parameter family, so nothing here flips as `a` sweeps (eigh's signs are arbitrary
    and a flip would show up in the frame-rate meter). A diagonal M (z = 0) returns exactly I.

    Strict interlacing mu1 < s1 < mu2 < s2 < mu3 holds whenever z_i != 0, so the eigenvalues are
    simple and their ascending order never reshuffles. Degenerate poles (s1 == s2) stay exact: the
    repeated eigenvalue sits at the pole with its eigenvector in the z-orthogonal plane, which the
    fallback columns deliver. Only a REDUCIBLE arrowhead with the head on a pole (z_i = 0 and
    a == s_i) has no distinguished eigenbasis, and comes back nan.
    """
    z1, z2 = z.unbind(dim=-1)
    s1, s2 = s.unbind(dim=-1)
    g = s2 - s1  # >= 0
    zz = z1 * z1 + z2 * z2
    a1, a2 = a - s1, a - s2
    # d_i = mu - s_i, each from the secular cubic written about its OWN pole. The two cubics are
    # the same polynomial shifted by g, so ONE Cardano seeds both -- it only has to start Newton.
    seed = _cubic_roots(-(a1 + g), a1 * g - zz, z1 * z1 * g)
    d1 = _deflated_roots(seed, -(a1 + g), a1 * g - zz, z1 * z1 * g)
    d2 = _deflated_roots(seed - g[..., None], -(a2 - g), -(a2 * g + zz), -z2 * z2 * g)
    mu = d1 + s1[..., None]

    # adj(M - mu) = p'(mu) v v^T, so every column is parallel to the eigenvector. The FIRST one is
    # (d1 d2, z1 d2, z2 d1): pure products of the two accurate distances, hence relatively accurate
    # entry by entry however small it gets. It vanishes identically only on a DEFLATED arrowhead
    # (some z_i = 0, e.g. the null-mixing arm), and only for the root sitting on that pole -- there
    # the widest of the other two columns, which then reduces to a coordinate axis, takes over.
    zt = torch.ones_like(d1) * (z1 * z2)[..., None]
    amu = a[..., None] - mu
    cols = torch.stack(
        [
            torch.stack([d1 * d2, z1[..., None] * d2, z2[..., None] * d1], dim=-1),
            torch.stack([z1[..., None] * d2, -(amu * d2 + (z2 * z2)[..., None]), zt], dim=-1),
            torch.stack([z2[..., None] * d1, zt, -(amu * d1 + (z1 * z1)[..., None])], dim=-1),
        ],
        dim=-2,
    )  # (..., 3 eigenstates, 3 columns, 3 components)
    norms = cols.square().sum(-1)
    k = torch.where(norms[..., 0] > 0, 0, 1 + norms[..., 1:].argmax(dim=-1)).unsqueeze(-1)
    v = cols.gather(-2, k[..., None].expand(*k.shape, 3)).squeeze(-2)
    pivot = v.gather(-1, k)
    v = torch.where(pivot < 0, -v, v)
    return mu, (v / v.square().sum(-1, keepdim=True).sqrt()).transpose(-1, -2)


def matmul_small(A, B):
    """A @ B for SMALL trailing matrices, contracted elementwise instead of through cuBLAS.

    A batched 3x3 `@` dispatches to a batched GEMM, which for 3x3 tiles is ~9x slower than simply
    broadcasting the outer product and reducing the contracted axis (measured at 2.5e5 matrices in
    fp64: 5.5 ms vs 0.6 ms; likewise for the 4x4 Lorentz transformations in `kinematics`, 44 ms vs
    4.9 ms at 6e5). It also broadcasts mismatched batch shapes for free, where `@` first
    materialises the expansion. The cost is one (..., n, n, n) temporary, so this is for n <= 4,
    not for real linear algebra.
    """
    return (A.unsqueeze(-1) * B.unsqueeze(-3)).sum(-2)
