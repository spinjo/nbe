"""ATAO-(V,0) (FPV 2008.01074): the flavour QKEs as three occupations in H_eff's eigenbasis.

The eigenbasis comes in closed form: 2y*H_eff is rotated into a symmetric arrowhead
[[a, z1, z2], [z1, s1, 0], [z2, 0, s2]], s1 <= s2, whose roots are solved as distances mu - s_i
from each pole, the subdominant pair deflating off the dominant one."""

import math
from contextlib import contextmanager

import torch

from beans.bath import CollisionTerm, Reaction
from beans.generator import pad_like
from beans.kinematics import minkowski_inner
from beans.quadrature import get_nodes_weights
from experiments.neff import mixing as mx

_TWO_PI_3 = 2.0 * math.pi / 3.0
# Gauss-Laguerre nodes in y for rho_nu's projector average; the species energies come exactly
SELF_POTENTIAL_NODES = 48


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
    """(c, sn) of the Jacobi rotation diagonalising [[m11, m12], [m12, m22]].

    The |theta| <= pi/4 branch, so an already-diagonal block gives exactly the identity rather than
    a signed permutation.
    """
    flat = m12 == 0
    tau = (m22 - m11) / torch.where(flat, torch.ones_like(m12), 2.0 * m12)
    sgn = torch.where(tau < 0, -torch.ones_like(tau), torch.ones_like(tau))
    t = torch.where(flat, torch.zeros_like(tau), sgn / (tau.abs() + (1.0 + tau * tau).sqrt()))
    c = 1.0 / (1.0 + t * t).sqrt()
    return c, t * c


def arrowhead_reduction(vac: torch.Tensor):
    """(R, head, z, s) writing 2y*H_eff = vac - sigma*Pi_e as an arrowhead in one fixed frame:

        R^T (2y H_eff) R = [[head - sigma, z1, z2], [z1, s1, 0], [z2, 0, s2]] ,   s1 <= s2

    all four constant over the batch, for `arrowhead_eigh` to solve in closed form --
    no `eigh`, no per-matrix workspace. One Jacobi rotation of the mu-tau block does it, since that
    plane commutes with Pi_e and the whole (x, y) dependence sits in sigma = 2 y^2 c_w (rho_e+P_e).
    """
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
    """The arrowhead of R^T (2y H_eff) R = (vac part) - s*b per y, for a symmetric b and s = 2 y^2.

    `head`, `z`, `poles` are `arrowhead_reduction`'s constants and b = R^T (c_z rho_nu) R
    broadcasts against s. b's only shape-breaking entry is its mu-tau off-diagonal; a per-y Jacobi
    angle J on that block removes it, so the full frame is R J W with W from `arrowhead_eigh` of the
    returned (head, z, poles). Also returns J's mu-tau block (..., 2, 2).
    """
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
    """(...,) v^T m v."""
    return torch.einsum("...ab,...a,...b->...", m, v, v)


@torch.compile
def _density(V, f):
    """(..., 3, 3) V diag(f) V^T, without forming diag(f)."""
    return ((V * f.unsqueeze(-2)).unsqueeze(-2) * V.unsqueeze(-3)).sum(-1)


@torch.compile(options={"coordinate_descent_tuning": True})
def _rates(k_g, k_l, F1, v1):
    """(net, gain, loss, kappa) projected onto v1."""
    gain, loss = mx.collision_gain_loss(k_g, k_l, F1)
    return project(gain - loss, v1), project(gain, v1), project(loss, v1), project(k_g + k_l, v1)


def transfer_matrix(V, U):
    """(..., 3, 3) T[a, b] = sum_i |V_ai|^2 |U_bi|^2 (FPV 4.12): flavour a in frame V to b in U."""
    return torch.einsum("...ai,bi->...ab", V.square(), U.square())


@torch.compile
def _frame_at(y64, R, head, z, s, sigma_coef, b=None):
    ss = 2.0 * y64.square()
    sigma = sigma_coef * ss  # the charged-lepton term
    if b is None:
        mu, W = arrowhead_eigh(head - sigma, z, s)
    else:
        head_y, z_y, s_y, J = matter_arrowhead(head, z, s, b, ss)
        mu, W = arrowhead_eigh(head_y - sigma, z_y, s_y)
        W = torch.cat([W[..., :1, :], J @ W[..., 1:, :]], dim=-2)  # J W, J on mu-tau only
    lam = mu / (2.0 * y64)[..., None]  # the arrowhead solves 2y*H_eff, whose order is H_eff's
    # a fixed 3x3 against a batch: einsum keeps it one GEMM, `R @ W` would broadcast instead
    return lam, torch.einsum("ij,...jk->...ik", R, W)


class MatterFrame:
    """V(x, y), the sorted eigenframe of H_eff, in float64: eigenvector error is eps ||H|| / gap.

    rho_nu_fn (None drops the nu self-potential) returns rho_nu (B, 3, 3) of the prepared state on
    V0 = frame(y, self_potential=False), which errs by the term's own frame shift. At high T and
    large y the term (~T^5 y) outgrows the mu-tau vacuum splitting (~1/(y T)), so a noise-size
    mu-tau part of rho_nu sets the mu-tau frame; that acts only inside f_2 = f_3, where F does not
    see it.
    """

    def __init__(self, electron, couplings: mx.Couplings, rho_nu_fn=None):
        self.electron = electron
        self.couplings = couplings
        self.rho_nu_fn = rho_nu_fn
        self._reduction = None  # ((a, device), arrowhead_reduction(vacuum(a)))

    def _arrowhead(self, a, device):
        if self._reduction is None or self._reduction[0] != (a, device):
            vac = self.couplings.vacuum(a, dtype=torch.float64, device=device)
            self._reduction = ((a, device), arrowhead_reduction(vac))
        return self._reduction[1]

    def rho_nu(self):
        """Traceless rho_nu (B, 3, 3) float64, or None with the self-potential off."""
        if self.rho_nu_fn is None:
            return None
        m = self.rho_nu_fn().double()
        tr = m.diagonal(dim1=-2, dim2=-1).sum(-1)
        eye = torch.eye(mx.N_FLAVOURS, dtype=m.dtype, device=m.device)
        # the identity commutes with H_eff, so only the traceless part acts
        return m - (tr / mx.N_FLAVOURS)[..., None, None] * eye

    def frame(self, y: torch.Tensor, self_potential: bool = True):
        """(lam (..., 3), V (..., 3, 3)) at y, ascending, in y's dtype; V0 if not self_potential."""
        e = self.electron
        a = scale_factor(e)
        R, head, z, s = self._arrowhead(a, y.device)
        y64 = y.double().clamp(min=e.tiny)
        sigma_coef = self.couplings.c_w(a) * pad_like(e.ideal_rho_plus_P.double(), y64)
        rho = self.rho_nu() if self_potential else None
        b = None
        if rho is not None:
            # R leaves Pi_e alone, so only rho_nu is carried into the arrowhead's frame
            per_row = rho.reshape(-1, *[1] * (y64.ndim - 1), 3, 3)  # pad_like for a matrix
            rot = torch.einsum("ji,...jk,kl->...il", R, per_row, R)
            b = self.couplings.c_z(a) * rot
        lam, V = _frame_at(y64, R, head, z, s, sigma_coef, b)
        return lam.to(y.dtype), V.to(y.dtype)

    def vacuum_frame(self, dtype, device):
        """(3, 3) the PMNS matrix with columns in eigenvalue order: where eigenstate i ends up."""
        _, U = torch.linalg.eigh(self.couplings.vacuum(1.0, dtype=torch.float64, device=device))
        return U.to(dtype)

    def transfer(self, y: torch.Tensor):
        """(..., 3, 3) the transfer matrix at y, a read-out."""
        _, V = self.frame(y)
        return transfer_matrix(V, self.vacuum_frame(y.dtype, y.device))


class ATAOState:
    """The marched eigen-occupations plus the frame: F = V diag(f) V^T at any momentum.

    diagonal_partners (a diagnostic, default off): the partner legs see diag(F) only, which is
    nuDSMC's flavour-channel sampling (2609.31833 Eqs. diag-atao-rate, blocking-flavor-diagonal);
    the interference terms of the matrix kernel drop, leg 1 keeps its eigenstate.
    """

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
    def energy_matrix(self):
        """(B, 3, 3) rho_nu = sum_i rho_i <P_i> (nbe.pdf eq. 40): each eigenstate's energy density
        times its y^3 f_i-weighted projector on V0; one row without condition axes."""
        # every prepare rebuilds these tensors, so identity tells a re-prepared state apart
        key = (self.frame.electron.ideal_rho_plus_P, *(p.mass for p in self.particles))
        cached = self._rho_nu
        if cached is not None and all(u is v for u, v in zip(cached[0], key, strict=True)):
            return cached[1]
        p0 = self.particles[0]
        cond = p0.condition
        nodes, weights = get_nodes_weights(
            SELF_POTENTIAL_NODES, dtype=torch.float64, device=cond.device
        )
        y = nodes.to(cond.dtype).unsqueeze(0).expand(cond.shape[0], -1)  # (B, Nq), prepared batch
        _, V = self.frame.frame(y, self_potential=False)
        # the prepared state, untilted
        f = torch.stack([p.get_f(y) for p in self.particles], dim=-1)
        g = (weights * nodes.exp() * nodes**3).to(y.dtype)[:, None] * f
        proj = torch.einsum("...qi,...qai,...qbi->...abi", g, V, V)
        proj = proj / g.sum(dim=-2).clamp(min=p0.tiny)[..., None, None, :]
        rho = torch.stack([p.get_energy_density().reshape(-1) for p in self.particles], dim=-1)
        m = (proj * rho[..., None, None, :]).sum(dim=-1)
        # the prepared batch is the outer sample count: without condition axes it is one point
        m = m[:1] if p0.condition.shape[-1] == 0 else m
        self._rho_nu = (key, m)
        return m

    def frame_and_density(self, y: torch.Tensor):
        """(V, F) at y from one frame solve; the frame is the prepared state's, outside a tilt."""
        with torch.no_grad():
            _, V = self.frame.frame(y)
        return V, _density(V, self.occupancies(y))

    def density(self, y: torch.Tensor):
        """(..., 3, 3) F at y, real symmetric since delta_CP = 0."""
        return self.frame_and_density(y)[1]

    def partner_density(self, y: torch.Tensor):
        """(..., 3, 3) F at a partner leg: F, or diag(F) under diagonal_partners."""
        F = self.density(y)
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
    """A QKE process for one marched eigenstate, on that species' own outer draw: its kernels are
    the eigenstate's whole collision integral over the reaction's phase space (FPV 5.1), partner
    legs as density matrices, so it is observed at its first in-leg alone; the kernels' |M|^2
    carries the symmetry factor (1/2 for nu nu -> nu nu)."""

    def __init__(
        self, idxs_in, idxs_out, particles, *, state: ATAOState, eigenstate: int,
        weak: mx.WeakCouplings, me, GF,
    ):  # fmt: skip
        super().__init__(Reaction(idxs_in, idxs_out, particles), particles)
        self.me, self.GF = me, GF
        self.state = state
        self.eigenstate = int(eigenstate)
        self.weak = weak

    def conserves(self, ip):
        """Nothing per species: the kernels convert eigenstates into each other."""
        return False, False

    def integrands(self, y1, draw, occupancies=None, pinned=None):
        assert occupancies is None, "a QKE term reads its state's density"
        p, det = draw.p, draw.det
        ys = self._leg_momenta(p)
        y1 = y1.clamp(min=self.particles[0].eps)

        # p1 is pinned to +z and broadcast over the inner draw, so its frame is Ns eigenproblems
        V1, F1 = self.state.frame_and_density(y1)
        v1 = V1[..., self.eigenstate]

        def rates():
            # G is diagonal: kappa_i = Ghat_i + Lhat_i is affine in f_i, as in statistical_factors
            return _rates(*self.kernels(p, ys), F1, v1)

        if pinned is None:
            net, gain, loss, kappa = rates()
        else:
            (net, gain, loss, kappa), response = self._response(rates, y1, ys[1].shape, pinned)
        # the kernels are one state's rate, shared by nu_i and nubar_i: |M|^2 summed over 2 states
        prefactor = det * 2 / self.g1
        out = {
            "net": prefactor * net,
            "gain": prefactor * gain,
            "loss": prefactor * loss,
            "kappa": prefactor * kappa,
        }
        if pinned is not None:
            out["response"] = prefactor * response
        return out

    def _response(self, rates, y1, shape, pinned):
        """(rates(), (S*2, Ns, N)) CollisionTerm._response for a QKE kernel: the derivative of the
        net in the tilt d ln f = eps . m (the pin modes, padded to 2) of every pinned unknown it
        reads, at eps = 0; the frame stays the prepared state's. The net is (1 - f1) v1^T K_G v1 -
        f1 v1^T K_L v1 (F1 v1 = f1 v1), so leg 1 responds in closed form, -kappa f1 m(y1), to its
        own eigenstate only (v1 is orthogonal to the others); the partner legs by one reverse pass
        of the summed net, each sample's net reading only its own eps."""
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
        w = mx.flavour_map(mx.nu_electron_weight, s, t, u, me2, gf2, self.weak)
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
        w = mx.flavour_map(mx.nu_annihilation_weight, s, t, u, me2, gf2, self.weak)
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
