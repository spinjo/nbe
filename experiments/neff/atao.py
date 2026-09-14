"""ATAO-(V,0) (FPV 2008.01074): the flavour QKEs as three occupations in H_eff's eigenbasis."""

import math

import torch

from beans.bath import CollisionTerm
from beans.generator import pad_like
from beans.kinematics import minkowski_inner
from experiments.neff import mixing as mx
from experiments.neff.arrowhead import arrowhead_eigh


def scale_factor(electron):
    return math.exp(electron.logx) / electron.mass0


def comoving_couplings(electron, GF, me):
    """(GF^2, me^2) in comoving momenta y = a p, where |M|^2 would otherwise pick up powers of a."""
    a = scale_factor(electron)
    return GF**2 / a**4, (a * me) ** 2


def electron_couplings(electron, GF, me, ref):
    """comoving_couplings for a process with e+- legs: me^2 carries the EM species' per-row thermal
    shift (B21 type (a)), padded against `ref`, and every m_e^2 of |M|^2 takes it."""
    gf2, me2 = comoving_couplings(electron, GF, me)
    if electron.thermal_mass2 is None:
        return gf2, me2
    return gf2, me2 + pad_like(electron.thermal_mass2, ref)


def project(m, v):
    """(...,) v^T m v."""
    return torch.einsum("...ab,...a,...b->...", m, v, v)


@torch.compile
def _density(V, f):
    """(..., 3, 3) V diag(f) V^T, without forming diag(f)."""
    return ((V * f.unsqueeze(-2)).unsqueeze(-2) * V.unsqueeze(-3)).sum(-1)


@torch.compile(options={"coordinate_descent_tuning": True})
def _rates(re_g, im_g, re_l, im_l, R1, v1):
    """(net, gain, loss, kappa) projected onto v1."""
    gain, _, loss, _ = mx.collision_gain_loss(re_g, im_g, re_l, im_l, R1, None)
    return project(gain - loss, v1), project(gain, v1), project(loss, v1), project(re_g + re_l, v1)


def transfer_matrix(V, U):
    """(..., 3, 3) T[a, b] = sum_i |V_ai|^2 |U_bi|^2 (FPV 4.12): flavour a in frame V to b in U."""
    return torch.einsum("...ai,bi->...ab", V.square(), U.square())


def _pad_matrix_like(m, ref):
    """(B, 3, 3) -> (B, 1, ..., 1, 3, 3), the per-control-point pad rule for a matrix."""
    return m.reshape(m.shape[0], *([1] * (ref.ndim - 1)), mx.N_FLAVOURS, mx.N_FLAVOURS)


@torch.compile
def _frame_at(y64, R, head, z, s, sigma_coef, b):
    ss = 2.0 * y64.square()
    sigma = sigma_coef * ss  # the charged-lepton term
    if b is None:
        mu, W = arrowhead_eigh(head - sigma, z, s)
    else:
        head_y, z_y, s_y, ja, jb = mx.matter_arrowhead(head, z, s, b, ss)
        mu, W = arrowhead_eigh(head_y - sigma, z_y, s_y)
        # W <- J W for the mu-tau rotation J, whose first row and column are the identity's
        W = torch.stack(
            [
                W[..., 0, :],
                ja[..., 0:1] * W[..., 1, :] + jb[..., 0:1] * W[..., 2, :],
                ja[..., 1:2] * W[..., 1, :] + jb[..., 1:2] * W[..., 2, :],
            ],
            dim=-2,
        )
    lam = mu / (2.0 * y64)[..., None]  # the arrowhead solves 2y*H_eff, whose order is H_eff's
    # a fixed 3x3 against a batch: einsum keeps it one GEMM, `R @ W` would broadcast instead
    return lam, torch.einsum("ij,...jk->...ik", R, W)


class MatterFrame:
    """V(x, y), the sorted eigenframe of H_eff, in float64: eigenvector error is eps ||H|| / gap."""

    def __init__(self, electron, couplings: mx.Couplings, rho_nu_fn=None, rho_nu_floor=0.0):
        self.electron = electron
        self.couplings = couplings
        self.rho_nu_fn = rho_nu_fn  # (B, 3, 3) self-potential source; None drops it (FPV's choice)
        # below this share of the trace, rho_nu is fit noise that would still set the mu-tau frame
        self.rho_nu_floor = float(rho_nu_floor)
        self._rho_nu = None  # cached traceless self-potential; None means identically zero
        self.rho_nu_split = 0.0  # ||traceless rho_nu||_F / Tr rho_nu
        self._vac = None  # ((a, device), (vac, *arrowhead_reduction(vac)))

    @torch.no_grad()
    def refresh_rho_nu(self):
        """Recache rho_nu from the state; once per Picard iterate closes the rho_nu <-> V loop."""
        if self.rho_nu_fn is None:
            return
        m = self.rho_nu_fn().double()
        tr = m.diagonal(dim1=-2, dim2=-1).sum(-1)
        # the identity commutes with H_eff, so only the traceless part acts
        eye = torch.eye(mx.N_FLAVOURS, dtype=m.dtype, device=m.device)
        traceless = m - (tr / mx.N_FLAVOURS)[..., None, None] * eye
        size = tr.abs().amax().clamp(min=self.electron.tiny)
        self.rho_nu_split = float(traceless.norm(dim=(-2, -1)).amax() / size)
        self._rho_nu = None if self.rho_nu_split < self.rho_nu_floor else traceless

    def _vacuum(self, a, device):
        if self._vac is None or self._vac[0] != (a, device):
            vac = self.couplings.vacuum(a, dtype=torch.float64, device=device)
            self._vac = ((a, device), (vac, *mx.arrowhead_reduction(vac)))
        return self._vac[1]

    def h_eff(self, y: torch.Tensor):
        """(..., 3, 3) H_eff(y) in float64, symmetrised: the eigh oracle for `frame`."""
        e = self.electron
        a = scale_factor(e)
        y64 = y.double()
        H = mx.h_eff(
            y64,
            self._vacuum(a, y.device)[0],
            pad_like(e.ideal_rho_plus_P.double(), y64),
            0.0 if self._rho_nu is None else _pad_matrix_like(self._rho_nu, y64),
            self.couplings.c_w(a),
            self.couplings.c_z(a),
            y_min=e.tiny,
        )
        return 0.5 * (H + H.mH)

    def frame(self, y: torch.Tensor):
        """(lam (..., 3), V (..., 3, 3)) at y, ascending, in y's dtype; column signs are free."""
        e = self.electron
        a = scale_factor(e)
        _, R, head, z, s = self._vacuum(a, y.device)
        y64 = y.double().clamp(min=e.tiny)
        sigma_coef = self.couplings.c_w(a) * pad_like(e.ideal_rho_plus_P.double(), y64)
        b = None
        if self._rho_nu is not None:
            # R leaves Pi_e alone, so only rho_nu is carried into the arrowhead's frame
            rot = torch.einsum("ji,...jk,kl->...il", R, _pad_matrix_like(self._rho_nu, y64), R)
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
    """The marched eigen-occupations plus the frame: F = V diag(f) V^T at any momentum."""

    def __init__(self, particles, frame: MatterFrame):
        for p in particles:
            assert int(p.dofs) == 2, f"one eigenstate per species: dofs=2, not {int(p.dofs)}"
        self.particles = list(particles)
        self.frame = frame

    def occupancies(self, y: torch.Tensor):
        """(..., 3) the marched f_i at y, in eigenstate order."""
        return torch.stack([p.get_f(y) for p in self.particles], dim=-1)

    def frame_and_matrices(self, y: torch.Tensor):
        """(V, R) at y from one frame solve."""
        _, V = self.frame.frame(y)
        return V, _density(V, self.occupancies(y))

    def matrices(self, y: torch.Tensor):
        """(R, None): delta_CP = 0 makes F real, and None lets the kernels skip the Im half."""
        return self.frame_and_matrices(y)[1], None

    @torch.no_grad()
    def energy_matrix(self, y: torch.Tensor, w: torch.Tensor):
        """(B, 3, 3) rho_nu (B21 eq. 2.4): each eigenstate's rho times its unit-trace projector."""
        _, V = self.frame.frame(y)  # (B, Nq, 3, 3)
        g = w[..., None] * self.occupancies(y)  # (B, Nq, 3), the y^3 f measure per eigenstate
        proj = torch.einsum("...qi,...qai,...qbi->...abi", g, V, V)
        proj = proj / g.sum(dim=-2).clamp(min=self.particles[0].tiny)[..., None, None, :]
        rho = torch.stack([p.get_energy_density().reshape(-1) for p in self.particles], dim=-1)
        return (proj * rho[..., None, None, :]).sum(dim=-1)

    def flavour_occupancies(self, y: torch.Tensor):
        """(..., 3) F_aa = sum_i |V_ai|^2 f_i, a basis-dependent read-out (FPV 4.4)."""
        _, V = self.frame.frame(y)
        return (V.square() * self.occupancies(y).unsqueeze(-2)).sum(dim=-1)


# --- collision terms: one phase-space draw -> the observed eigenstate's rate ----------------------


class ATAOCollisionTerm(CollisionTerm):
    """A QKE process for one marched eigenstate, on that species' own outer draw."""

    def __init__(
        self,
        *args,
        state: ATAOState,
        species: int,
        me,
        GF,
        weak: mx.WeakCouplings,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.state = state
        self.species = int(species)
        self.me = me
        self.GF = GF
        self.weak = weak

    def _comoving_couplings(self):
        return comoving_couplings(self.particles[0], self.GF, self.me)

    def collision_contribution(self, nsamples, y1):
        p, det = self.sample_phase_space(nsamples, y1=y1)
        re_g, im_g, re_l, im_l = self.kernels(p, self._leg_momenta(p))
        # p1 is pinned to +z and broadcast over the inner draw, so its frame is Ns eigenproblems
        V1, R1 = self.state.frame_and_matrices(y1.clamp(min=self.f_eval_floor))
        # G is diagonal here, so kappa_i = Ghat_i + Lhat_i is affine in f_i like get_Lambda's rate
        net, gain, loss, kappa = _rates(re_g, im_g, re_l, im_l, R1, V1[..., self.species])
        prefactor = self.multiplicity * det
        return {
            "net": prefactor * net,
            "gain": prefactor * gain,
            "loss": prefactor * loss,
            "kappa": prefactor * kappa,
        }


class ATAONuElectron(ATAOCollisionTerm):
    """nu e^-/e^+ -> nu e^-/e^+ (5.1.1 + 5.1.2 merged exactly, S = 1); legs nu, e, nu, e."""

    def kernels(self, p, ys):
        p1, p2, p3, _ = p.unbind(dim=-2)
        electron = self.particles[self.idxs_in[1]]
        gf2, me2 = electron_couplings(electron, self.GF, self.me, p1[..., 0])
        s = me2 + 2.0 * minkowski_inner(p1, p2)
        t = -2.0 * minkowski_inner(p1, p3)
        u = 2.0 * me2 - s - t
        w = mx.w_nu_electron(s, t, u, me2, gf2, self.weak)
        f2, f4 = electron.get_f(ys[1]), electron.get_f(ys[3])
        R3, I3 = self.state.matrices(ys[2])
        return mx.kernels_nu_electron(R3, I3, f2, f4, w)


class ATAONuAnnihilation(ATAOCollisionTerm):
    """nu_alpha nubar_beta -> e^- e^+ (5.1.3, S = 1). Legs: p1, p2 = nu; p3, p4 = e."""

    def kernels(self, p, ys):
        p1, p2, p3, _ = p.unbind(dim=-2)
        electron = self.particles[self.idxs_out[0]]
        gf2, me2 = electron_couplings(electron, self.GF, self.me, p1[..., 0])
        s = 2.0 * minkowski_inner(p1, p2)
        t = me2 - 2.0 * minkowski_inner(p1, p3)
        u = 2.0 * me2 - s - t
        w = mx.w_nu_annihilation(s, t, u, me2, gf2, self.weak)
        f3, f4 = electron.get_f(ys[2]), electron.get_f(ys[3])
        R2, I2 = self.state.matrices(ys[1])
        return mx.kernels_nu_annihilation(R2, I2, f3, f4, w)


class _ATAONuNu(ATAOCollisionTerm):
    # shared kinematics of the two all-neutrino processes (every leg massless)
    def _mandelstam(self, p):
        p1, p2, p3, _ = p.unbind(dim=-2)
        s = 2.0 * minkowski_inner(p1, p2)
        t = -2.0 * minkowski_inner(p1, p3)
        gf2, _ = self._comoving_couplings()
        return gf2, s, -(s + t)

    def _legs(self, ys):
        return (
            *self.state.matrices(ys[1]),
            *self.state.matrices(ys[2]),
            *self.state.matrices(ys[3]),
        )


class ATAONuSelf(_ATAONuNu):
    """nu_alpha nu_beta -> nu_gamma nu_delta (5.1.4); S = 1/2 rides in `multiplicity`."""

    def kernels(self, p, ys):
        gf2, s, _ = self._mandelstam(p)
        return mx.kernels_nu_self(*self._legs(ys), 8.0 * gf2 * s**2)


class ATAONuPair(_ATAONuNu):
    """nu_alpha nubar_beta -> nu_gamma nubar_delta (5.1.5, S = 1); legs 2, 4 are antineutrinos."""

    def kernels(self, p, ys):
        gf2, _, u = self._mandelstam(p)
        return mx.kernels_nu_pair(*self._legs(ys), 8.0 * gf2 * u**2)
