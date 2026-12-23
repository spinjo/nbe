"""ATAO-(V,0) (FPV 2008.01074): the flavour QKEs as three occupations in H_eff's eigenbasis,
solved in closed form as a symmetric 3x3 arrowhead."""

import math
from contextlib import contextmanager

import torch

from experiments.neff import mixing as mx
from nbe.bath import CollisionTerm, Reaction
from nbe.generator import pad_like
from nbe.kinematics import minkowski_inner
from nbe.quadrature import get_nodes_weights

_TWO_PI_3 = 2.0 * math.pi / 3.0
# Gauss-Laguerre nodes in y/T_EM of the flavour projectors (ATAOState.projector)
PROJECTOR_NODES = 48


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
    """(mu ascending, V with eigenvectors as columns) for head `a`, arms `z` and poles `s`.
    Signs are canonical (v_0 >= 0), so V is continuous in `a`; zero arms give exactly I."""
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
    columns = (
        torch.stack([d1 * d2, z1d2, z2d1], dim=-1),
        torch.stack([z1d2, -(amu * d2 + (z2 * z2)[..., None]), z1z2], dim=-1),
        torch.stack([z2d1, z1z2, -(amu * d1 + (z1 * z1)[..., None])], dim=-1),
    )
    n0, n1, n2 = (c.square().sum(-1, keepdim=True) for c in columns)
    first = n0 > 0
    last = ~first & (n2 > n1)

    def pick(x0, x1, x2):
        return torch.where(first, x0, torch.where(last, x2, x1))

    v = pick(*columns)
    v = torch.where(pick(v[..., :1], v[..., 1:2], v[..., 2:]) < 0, -v, v)
    return mu, (v / pick(n0, n1, n2).sqrt()).transpose(-1, -2)


def _jacobi(m11, m12, m22):
    """(c, sn) diagonalising [[m11, m12], [m12, m22]] on |theta| <= pi/4: diagonal gives I."""
    flat = m12 == 0
    tau = (m22 - m11) / torch.where(flat, torch.ones_like(m12), 2.0 * m12)
    sgn = torch.where(tau < 0, -torch.ones_like(tau), torch.ones_like(tau))
    t = torch.where(flat, torch.zeros_like(tau), sgn / (tau.abs() + (1.0 + tau * tau).sqrt()))
    c = 1.0 / (1.0 + t * t).sqrt()
    return c, t * c


def arrowhead_reduction(vac: torch.Tensor):
    """(R, head, z, s), constant over the batch: R^T (2y H_eff) R = [[head - sigma, z1, z2],
    [z1, s1, 0], [z2, 0, s2]], s1 <= s2, by one Jacobi rotation of the mu-tau block, which commutes
    with Pi_e, so all (x, y) dependence sits in sigma = 2 y^2 c_w (rho_e + P_e)."""
    c, sn = _jacobi(vac[1, 1], vac[1, 2], vac[2, 2])
    R = torch.eye(mx.N_FLAVOURS, dtype=vac.dtype, device=vac.device)
    R[1, 1], R[1, 2], R[2, 1], R[2, 2] = c, sn, -sn, c
    arrow = R.mT @ vac @ R
    s = torch.stack([arrow[1, 1], arrow[2, 2]])
    z = torch.stack([arrow[0, 1], arrow[0, 2]])
    if s[0] > s[1]:  # the poles must ascend for the secular interlacing to hold
        return R[:, [0, 2, 1]], arrow[0, 0], z.flip(0), s.flip(0)
    return R, arrow[0, 0], z, s


def matter_arrowhead(head, z, poles, b, s):
    """(head, z, poles, J) of R^T (2y H_eff) R = vac - s b per y, b = R^T (c_z rho_nu) R, s = 2 y^2:
    a per-y Jacobi J removes b's mu-tau off-diagonal, so the frame is R J W (W: arrowhead_eigh)."""
    b00, b01, b02 = b[..., 0, 0], b[..., 0, 1], b[..., 0, 2]
    b11, b12, b22 = b[..., 1, 1], b[..., 1, 2], b[..., 2, 2]
    z1, z2 = z[0] - s * b01, z[1] - s * b02
    a11, a12, a22 = poles[0] - s * b11, -s * b12, poles[1] - s * b22
    c, sn = _jacobi(a11, a12, a22)
    t = sn / c  # c >= 1/sqrt2 on the |theta| <= pi/4 branch
    p1, p2 = a11 - t * a12, a22 + t * a12
    zz = torch.stack([c * z1 - sn * z2, sn * z1 + c * z2], dim=-1)
    pp = torch.stack([p1, p2], dim=-1)
    J = torch.stack([torch.stack([c, sn], dim=-1), torch.stack([-sn, c], dim=-1)], dim=-2)
    swap = (p1 > p2)[..., None]  # the poles must ascend for the secular interlacing to hold
    return (
        head - s * b00,
        torch.where(swap, zz.flip(-1), zz),
        torch.where(swap, pp.flip(-1), pp),
        torch.where(swap[..., None], J.flip(-1), J),  # swapped poles swap J's columns
    )


def scale_factor(electron):
    return math.exp(electron.logx) / electron.mass0


def project(m, v):
    """(...,) v^T m v; no einsum: a 3-operand einsum's contraction path guards the batch sizes,
    so a compiled caller would recompile per sample count."""
    return (v.unsqueeze(-1) * m * v.unsqueeze(-2)).sum((-2, -1))


@torch.compile
def _density(V, f):
    """(..., 3, 3) V diag(f) V^T, without forming diag(f)."""
    return ((V * f.unsqueeze(-2)).unsqueeze(-2) * V.unsqueeze(-3)).sum(-1)


@torch.compile(options={"coordinate_descent_tuning": True})
def _rates(k_g, k_l, F1, v1):
    """(net, gain, loss, stiffness) projected onto v1."""
    gain, loss = mx.collision_gain_loss(k_g, k_l, F1)
    return project(gain - loss, v1), project(gain, v1), project(loss, v1), project(k_g + k_l, v1)


@torch.compile
def _frame_at(y, R, head, z, s, sigma_coef, b=None):
    ss = 2.0 * y.square()
    sigma = sigma_coef * ss  # the charged-lepton term
    if b is None:
        mu, W = arrowhead_eigh(head - sigma, z, s)
    else:
        head_y, z_y, s_y, J = matter_arrowhead(head, z, s, b, ss)
        mu, W = arrowhead_eigh(head_y - sigma, z_y, s_y)
        W = torch.cat([W[..., :1, :], J @ W[..., 1:, :]], dim=-2)  # J W, J on mu-tau only
    lam = mu / (2.0 * y)[..., None]  # the arrowhead solves 2y*H_eff, whose order is H_eff's
    # a fixed 3x3 against a batch: einsum keeps it one GEMM, `R @ W` would broadcast instead
    return lam, torch.einsum("ij,...jk->...ik", R, W)


class MatterFrame:
    """V(x, y), the sorted eigenframe of H_eff (eigenvector error eps ||H|| / gap).

    rho_nu_fn (None: no nu self-potential) gives rho_nu on V0 = frame(y, self_potential=False). At
    high T a noise-size mu-tau part of rho_nu sets the mu-tau frame; F does not see it (f_2 = f_3).
    """

    def __init__(self, electron, couplings: mx.Couplings, rho_nu_fn=None):
        self.electron = electron
        self.couplings = couplings
        self.rho_nu_fn = rho_nu_fn
        self._reduction = None  # ((a, device), arrowhead_reduction(vacuum(a)))

    def _arrowhead(self, a, device):
        if self._reduction is None or self._reduction[0] != (a, device):
            vac = self.couplings.vacuum(a, device=device)
            self._reduction = ((a, device), arrowhead_reduction(vac))
        return self._reduction[1]

    def rho_nu(self):
        """Traceless rho_nu (B, 3, 3), or None with the self-potential off."""
        if self.rho_nu_fn is None:
            return None
        m = self.rho_nu_fn()
        tr = m.diagonal(dim1=-2, dim2=-1).sum(-1)
        eye = torch.eye(mx.N_FLAVOURS, dtype=m.dtype, device=m.device)
        # the identity commutes with H_eff, so only the traceless part acts
        return m - (tr / mx.N_FLAVOURS)[..., None, None] * eye

    def frame(self, y: torch.Tensor, self_potential: bool = True):
        """(lam (..., 3), V (..., 3, 3)) at y, ascending; V0 if not self_potential."""
        e = self.electron
        a = scale_factor(e)
        R, head, z, s = self._arrowhead(a, y.device)
        y = y.clamp(min=e.tiny)
        sigma_coef = self.couplings.c_w(a) * pad_like(e.ideal_rho_plus_P, y)
        rho = self.rho_nu() if self_potential else None
        b = None
        if rho is not None:
            # R leaves Pi_e alone, so only rho_nu is carried into the arrowhead's frame
            per_row = rho.reshape(-1, *[1] * (y.ndim - 1), 3, 3)  # pad_like for a matrix
            rot = torch.einsum("ji,...jk,kl->...il", R, per_row, R)
            b = self.couplings.c_z(a) * rot
        return _frame_at(y, R, head, z, s, sigma_coef, b)


class ATAOState:
    """The marched eigen-occupations plus the frame, F = V diag(f) V^T; under diagonal_partners
    the partner legs see diag(F) only, nuDSMC's flavour-channel sampling (2609.31833)."""

    def __init__(self, particles, frame: MatterFrame, diagonal_partners=False):
        for p in particles:
            assert int(p.dofs) == 2, f"one eigenstate per species: dofs=2, not {int(p.dofs)}"
        self.particles = list(particles)
        self.frame = frame
        self._rho_nu = None  # (prepared-state key, energy_matrix())
        self.diagonal_partners = diagonal_partners
        self._tilts = {}  # {particle: eps (..., M)} of `tilted`

    def occupancies(self, y: torch.Tensor):
        """(..., 3) the marched f_i at y, in eigenstate order; under `tilted`, f_j e^(eps . m)."""
        return torch.stack([self.leg_f(p, y) for p in self.particles], dim=-1)

    def leg_f(self, particle, y: torch.Tensor):
        """particle's f at y (an eigenstate, or a partner leg's species: the electron); under
        `tilted` of that particle, f e^(eps . m), the tilt the only thing autograd sees."""
        eps = self._tilts.get(particle)
        with torch.no_grad():
            f = particle.get_f(y)
            m = None if eps is None else particle.pin_modes(y, f)
        return f if eps is None else f * torch.exp((eps * m).sum(-1))

    @contextmanager
    def tilted(self, tilts):
        """Each particle's f tilted by d ln f = eps . m on every leg, {particle: eps (..., M)}, m
        its pin modes (Particle.pin_modes) and eps broadcast against them."""
        self._tilts = dict(tilts)
        try:
            yield
        finally:
            self._tilts = {}

    @torch.no_grad()
    def projector(self, power: int, self_potential: bool):
        """(B, 3, 3, 3) <P_i>_ab = int y^power f_i V_ai V_bi / int y^power f_i at the prepared rows:
        eigenstate i's y^power f_i-weighted flavour content, untilted; Laguerre in y/T_EM, whose
        Jacobian cancels in the ratio; V0 if not self_potential."""
        p0 = self.particles[0]
        zeta, w = get_nodes_weights(PROJECTOR_NODES, device=p0.condition.device)
        T = self.frame.electron.get_temperature().reshape(-1, 1)
        y = (T * zeta).expand(p0.condition.shape[0], -1)  # (B, Nq), the prepared batch
        _, V = self.frame.frame(y, self_potential=self_potential)
        f = torch.stack([p.get_f(y) for p in self.particles], dim=-1)
        g = (w * zeta.exp() * zeta**power)[:, None] * f
        proj = torch.einsum("...qi,...qai,...qbi->...abi", g, V, V)
        return proj / g.sum(dim=-2).clamp(min=p0.tiny)[..., None, None, :]

    @torch.no_grad()
    def energy_matrix(self):
        """(B, 3, 3) rho_nu = sum_i rho_i <P_i> (2608.23022 eq. 40): each eigenstate's energy
        density times its y^3 f_i-weighted projector on V0; one row without condition axes."""
        # every prepare rebuilds these tensors, so identity tells a re-prepared state apart
        key = (self.frame.electron.ideal_rho_plus_P, *(p.mass for p in self.particles))
        cached = self._rho_nu
        if cached is not None and all(u is v for u, v in zip(cached[0], key, strict=True)):
            return cached[1]
        proj = self.projector(3, self_potential=False)
        rho = torch.stack([p.get_energy_density().reshape(-1) for p in self.particles], dim=-1)
        m = (proj * rho[..., None, None, :]).sum(dim=-1)
        # the prepared batch is the batch size: without condition axes it is one point
        m = m[:1] if self.particles[0].condition.shape[-1] == 0 else m
        self._rho_nu = (key, m)
        return m

    def frame_and_density(self, y: torch.Tensor):
        """(V, F) at y from one frame solve; the frame is the prepared state's, outside a tilt."""
        with torch.no_grad():
            _, V = self.frame.frame(y)
        return V, _density(V, self.occupancies(y))

    def partner_density(self, y: torch.Tensor):
        """(..., 3, 3) F at a partner leg: F, or diag(F) under diagonal_partners."""
        F = self.frame_and_density(y)[1]
        return torch.diag_embed(F.diagonal(dim1=-2, dim2=-1)) if self.diagonal_partners else F


class NeffCouplings:
    """The weak couplings of a Neff process, whose electron is bath particle 0 (self.particles)."""

    def _comoving_couplings(self):
        # (GF^2, me^2) in comoving momenta y = a p, where |M|^2 would otherwise pick up powers of a
        a = scale_factor(self.particles[0])
        return self.GF**2 / a**4, (a * self.me) ** 2

    def _electron_couplings(self, p1):
        # every m_e^2 of |M|^2 takes the electron's per-row thermal mass shift (B21 type (a))
        gf2, me2 = self._comoving_couplings()
        thermal_mass2 = self.particles[0].thermal_mass2
        if thermal_mass2 is None:
            return gf2, me2
        return gf2, me2 + pad_like(thermal_mass2, p1[..., 0])


class NeffReaction(NeffCouplings, Reaction):
    """A weak process of the Neff bath."""

    def __init__(self, idxs_in, idxs_out, particles, *, me, GF):
        super().__init__(idxs_in, idxs_out, particles)
        self.me, self.GF = me, GF


class ATAOCollisionTerm(NeffCouplings, CollisionTerm):
    """A QKE process observed at one eigenstate's leg 1 (FPV 5.1), partner legs as density
    matrices; the kernels' |M|^2 carries the symmetry factor."""

    def __init__(self, idxs_in, idxs_out, particles, *, state: ATAOState, eigenstate: int, me, GF):
        super().__init__(Reaction(idxs_in, idxs_out, particles), particles)
        self.me, self.GF = me, GF
        self.state = state
        self.eigenstate = int(eigenstate)

    def conserves(self, ip):
        """Nothing per species: the kernels convert eigenstates into each other."""
        return False, False

    def integrands(self, y1, draw, occupancies=None, pinned=None):
        assert occupancies is None, "a QKE term reads its state's density"
        p, det = draw.p, draw.det
        ys = self._leg_momenta(p)
        y1 = y1.clamp(min=self.particles[0].eps)

        # p1 is pinned to +z and broadcast over the event draw, so its frame is B eigenproblems
        V1, F1 = self.state.frame_and_density(y1)
        v1 = V1[..., self.eigenstate]

        def rates():
            # G is diagonal: stiffness_i = Ghat_i + Lhat_i, affine in f_i as in statistical_factors
            return _rates(*self.kernels(p, ys), F1, v1)

        if pinned is None:
            net, gain, loss, stiffness = rates()
        else:
            (net, gain, loss, stiffness), response = self._response(rates, y1, ys[1].shape, pinned)
        # the kernels are one state's rate, shared by nu_i and nubar_i: |M|^2 summed over 2 states
        prefactor = det * 2 / self.g1
        out = {
            "net": prefactor * net,
            "gain": prefactor * gain,
            "loss": prefactor * loss,
            "stiffness": prefactor * stiffness,
        }
        if pinned is not None:
            out["response"] = prefactor * response
        return out

    def _response(self, rates, y1, shape, pinned):
        """(rates(), (S*2, B, N)): d net/d eps of each pinned unknown's tilt d ln f = eps . m at a
        fixed frame; leg 1 in closed form (-stiffness f1 m, own eigenstate only), partners by
        autograd."""
        cond = self.state.particles[0].condition
        dtype, device = cond.dtype, cond.device
        legs = self.idxs_in[1:] + self.idxs_out
        partners = [*self.state.particles, *(self.particles[i] for i in legs)]
        eps = {
            particle: torch.zeros(
                *shape, len(particle.pin_moments), dtype=dtype, device=device, requires_grad=True
            )
            for _, particle in pinned
            if any(q is particle for q in partners)
        }
        if eps:
            with torch.enable_grad(), self.state.tilted(eps):
                out = rates()
                grads = torch.autograd.grad(out[0].sum(), list(eps.values()), allow_unused=True)
            out = tuple(o.detach() for o in out)
        else:
            out, grads = rates(), ()
        grad_of = dict(zip(eps, grads, strict=True))
        observed = self.state.particles[self.eigenstate]
        rows = torch.zeros(len(pinned), 2, *shape, dtype=dtype, device=device)
        for k, (_, particle) in enumerate(pinned):
            g = grad_of.get(particle)
            if g is not None:
                rows[k, : g.shape[-1]] = g.movedim(-1, 0)
            if particle is observed:
                with torch.no_grad():
                    f1 = particle.get_f(y1)
                    m1 = particle.pin_modes(y1, f1)
                leg1 = -(out[3] * f1).unsqueeze(-1) * m1
                rows[k, : leg1.shape[-1]] += leg1.movedim(-1, 0)
        return out, rows.flatten(0, 1)


class ATAONuElectron(ATAOCollisionTerm):
    """nu e^-/e^+ -> nu e^-/e^+ (5.1.1 + 5.1.2 merged exactly, S = 1); legs nu, e, nu, e."""

    def kernels(self, p, ys):
        p1, p2, p3, _ = p.unbind(dim=-2)
        electron = self.particles[self.idxs_in[1]]
        gf2, me2 = self._electron_couplings(p1)
        s = me2 + 2.0 * minkowski_inner(p1, p2)
        t = -2.0 * minkowski_inner(p1, p3)
        u = 2.0 * me2 - s - t
        w = mx.flavour_map(mx.nu_electron_weight, s, t, u, me2, gf2, mx.WEAK)
        f2, f4 = self.state.leg_f(electron, ys[1]), self.state.leg_f(electron, ys[3])
        return mx.kernels_nu_electron(self.state.partner_density(ys[2]), f2, f4, w)


class ATAONuAnnihilation(ATAOCollisionTerm):
    """nu_alpha nubar_beta -> e^- e^+ (5.1.3, S = 1). Legs: p1, p2 = nu; p3, p4 = e."""

    def kernels(self, p, ys):
        p1, p2, p3, _ = p.unbind(dim=-2)
        electron = self.particles[self.idxs_out[0]]
        gf2, me2 = self._electron_couplings(p1)
        s = 2.0 * minkowski_inner(p1, p2)
        t = me2 - 2.0 * minkowski_inner(p1, p3)
        u = 2.0 * me2 - s - t
        w = mx.flavour_map(mx.nu_annihilation_weight, s, t, u, me2, gf2, mx.WEAK)
        f3, f4 = self.state.leg_f(electron, ys[2]), self.state.leg_f(electron, ys[3])
        return mx.kernels_nu_annihilation(self.state.partner_density(ys[1]), f3, f4, w)


class _ATAONuNu(ATAOCollisionTerm):
    # shared kinematics of the two all-neutrino processes (every leg massless)
    def _mandelstam(self, p):
        p1, p2, p3, _ = p.unbind(dim=-2)
        s = 2.0 * minkowski_inner(p1, p2)
        t = -2.0 * minkowski_inner(p1, p3)
        gf2, _ = self._comoving_couplings()
        return gf2, s, -(s + t)

    def _legs(self, ys):
        return tuple(self.state.partner_density(y) for y in ys[1:4])


class ATAONuSelf(_ATAONuNu):
    """nu_alpha nu_beta -> nu_gamma nu_delta (5.1.4), S = 1/2 in the prefactor."""

    def kernels(self, p, ys):
        gf2, s, _ = self._mandelstam(p)
        return mx.kernels_nu_self(*self._legs(ys), 0.5 * 8.0 * gf2 * s**2)


class ATAONuPair(_ATAONuNu):
    """nu_alpha nubar_beta -> nu_gamma nubar_delta (5.1.5, S = 1); legs 2, 4 are antineutrinos."""

    def kernels(self, p, ys):
        gf2, _, u = self._mandelstam(p)
        return mx.kernels_nu_pair(*self._legs(ys), 8.0 * gf2 * u**2)
