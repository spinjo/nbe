"""ATAO-(V,0): the three-flavour QKEs marched in the eigenbasis of H_eff (FPV 2008.01074).

With H_eff = V Lambda V^H the commutator drops out of the diagonal of G = V^H F V, and ATAO zeroes
G's off-diagonal, so three occupations march on the standard CN/Picard path with a scalar Patankar
rate and every oscillation is carried by V(x, y):

    Hx df_i/dx = (1 - f_i) Ghat_i - f_i Lhat_i ,  Ghat_i = (V^H K_G V)_ii , Lhat_i = (V^H K_L V)_ii

Species i is the i-th eigenvalue of H_eff in ascending order, ending on the mass eigenstates.
"""

import math

import torch

from beans.bath import CollisionTerm
from beans.generator import pad_like
from beans.kinematics import minkowski_inner
from beans.linalg import arrowhead_eigh
from experiments.neff import mixing as mx


def scale_factor(electron):
    return math.exp(electron.logx) / electron.mass0


def project(m, v):
    """(...,) v^H m v. `.conj()` rather than a transpose, so a complex V (delta_CP != 0) works."""
    return torch.einsum("...ab,...a,...b->...", m, v.conj(), v)


@torch.compile
def _density(V, f):
    """(..., 3, 3) V diag(f) V^H, without forming diag(f)."""
    return ((V * f.unsqueeze(-2)).unsqueeze(-2) * V.conj().unsqueeze(-3)).sum(-1)


@torch.compile(options={"coordinate_descent_tuning": True})
def _rates(re_g, im_g, re_l, im_l, R1, I1, v1):
    """(net, gain, loss, kappa) projected onto v1."""
    gain, _, loss, _ = mx.collision_gain_loss(re_g, im_g, re_l, im_l, R1, I1)
    return project(gain - loss, v1), project(gain, v1), project(loss, v1), project(re_g + re_l, v1)


def transfer_matrix(V, U):
    """(..., 3, 3) T[a, b] = sum_i |V_ai|^2 |U_bi|^2 (FPV eq. 4.12): the probability that a
    flavour-a state produced in frame V is measured as flavour b once the frame has relaxed to U."""
    return torch.einsum("...ai,bi->...ab", V.square(), U.square())


def _pad_matrix_like(m, ref):
    """(B, 3, 3) -> (B, 1, ..., 1, 3, 3), the per-control-point pad rule for a matrix."""
    return m.reshape(m.shape[0], *([1] * (ref.ndim - 1)), mx.N_FLAVOURS, mx.N_FLAVOURS)


def _traceless(m):
    """m - Tr[m]/3 * 1, per matrix. The identity commutes with H_eff, so only this part acts."""
    tr = m.diagonal(dim1=-2, dim2=-1).sum(-1)
    eye = torch.eye(mx.N_FLAVOURS, dtype=m.dtype, device=m.device)
    return m - (tr / mx.N_FLAVOURS)[..., None, None] * eye


@torch.compile
def _frame_at(y64, R, head, z, s, sigma_coef, b):
    ss = 2.0 * y64.square()
    sigma = sigma_coef * ss  # the charged-lepton term
    if b is None:
        mu, W = arrowhead_eigh(head - sigma, z, s)
    else:
        head_y, z_y, s_y, ja, jb = mx.matter_arrowhead(head, z, s, b, ss)
        mu, W = arrowhead_eigh(head_y - sigma, z_y, s_y)
        # W <- J W for the mu-tau rotation J with columns (ja, jb): three row updates, since
        # J's first row and column are the identity's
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
    """V(x, y) = the sorted eigenframe of H_eff(x, y), solved in float64 because eigenvector error
    is eps_mach ||H|| / gap and the spectrum spans many orders of magnitude around decoupling.

    Nothing here divides by the Hubble rate, so no single row of a batched quantity is read and
    conditional marches work per control point.
    """

    def __init__(self, electron, couplings: mx.Couplings, rho_nu_fn=None, rho_nu_floor=0.0):
        self.electron = electron
        self.couplings = couplings
        # None drops the nu self-potential (FPV's choice); a callable returning the (B, 3, 3) matrix
        # switches it on. Only `refresh_rho_nu` calls it, so the frame never triggers its integral.
        self.rho_nu_fn = rho_nu_fn
        # relative size below which the traceless part is treated as zero: at x_0 it is fit noise on
        # degenerate occupations, yet still enough, times 2 y^2, to set the mu-tau frame
        self.rho_nu_floor = float(rho_nu_floor)
        self._rho_nu = None  # cached traceless self-potential; None means identically zero
        self.rho_nu_split = 0.0  # ||traceless rho_nu||_F / Tr rho_nu
        self._vac = None
        self._vac_key = None

    @torch.no_grad()
    def refresh_rho_nu(self):
        """Recompute the cached self-potential from the current neutrino state.

        The frame depends on rho_nu, which depends on the frame; evaluating `rho_nu_fn` against the
        previous cached value closes the loop, and the map is a contraction, so once per Picard
        iterate is implicit at convergence."""
        if self.rho_nu_fn is None:
            return
        m = self.rho_nu_fn().double()
        tl = _traceless(m)
        tr = m.diagonal(dim1=-2, dim2=-1).sum(-1).abs().amax().clamp(min=self.electron.tiny)
        self.rho_nu_split = float(tl.norm(dim=(-2, -1)).amax() / tr)
        self._rho_nu = None if self.rho_nu_split < self.rho_nu_floor else tl

    def _vacuum(self, a, device):
        key = (a, device)
        if self._vac_key != key:
            vac = self.couplings.vacuum(a, dtype=torch.float64, device=device)
            self._vac = (vac, *mx.arrowhead_reduction(vac))
            self._vac_key = key
        return self._vac

    def h_eff(self, y: torch.Tensor):
        """(..., 3, 3) H_eff(y) in float64, symmetrised: the vacuum matrix is only symmetric to
        roundoff, and the eigen-decomposition's smoothness rests on h_ab == h_ba."""
        e = self.electron
        a = scale_factor(e)
        y64 = y.double()
        rho_ep = e.ideal_rho_plus_P.double()
        rho_nu = (
            torch.zeros(mx.N_FLAVOURS, mx.N_FLAVOURS, dtype=torch.float64, device=y.device)
            if self._rho_nu is None
            else _pad_matrix_like(self._rho_nu, y64)
        )
        H = mx.h_eff(
            y64,
            self._vacuum(a, y.device)[0],
            pad_like(rho_ep, y64),
            rho_nu,
            self.couplings.c_w(a),
            self.couplings.c_z(a),
            y_min=e.tiny,
        )
        return 0.5 * (H + H.mH)

    def frame(self, y: torch.Tensor):
        """(lam (..., 3), V (..., 3, 3)) at `y`, eigenvalues ascending, cast back to y's dtype. The
        column-sign ambiguity is irrelevant: only V e_i e_i^H V^H and |V_ai|^2 appear.

        H_eff is never built here: `mx.arrowhead_reduction` turns the whole family into a single
        arrowhead that `arrowhead_eigh` diagonalises elementwise, and with the self-potential on
        `mx.matter_arrowhead` restores that shape with one per-y mu-tau rotation.
        """
        e = self.electron
        a = scale_factor(e)
        _, R, head, z, s = self._vacuum(a, y.device)
        y64 = y.double().clamp(min=e.tiny)
        sigma_coef = self.couplings.c_w(a) * pad_like(e.ideal_rho_plus_P.double(), y64)
        b = None
        if self._rho_nu is not None:
            # R acts on the mu-tau plane alone, so it leaves Pi_e and hence `sigma`, which still
            # just shifts the head; only rho_nu has to be carried into the arrowhead's frame
            rot = torch.einsum("ji,...jk,kl->...il", R, _pad_matrix_like(self._rho_nu, y64), R)
            b = self.couplings.c_z(a) * rot
        lam, V = _frame_at(y64, R, head, z, s, sigma_coef, b)
        return lam.to(y.dtype), V.to(y.dtype)

    def vacuum_frame(self, dtype, device):
        """(3, 3) the vacuum eigenframe, columns ascending: where adiabatic eigenstate i ends up.

        The PMNS matrix with its columns in eigenvalue order -- the identity for NO, the
        permutation (3, 1, 2) for IO. `a` cancels: it rescales but never reorders."""
        _, U = torch.linalg.eigh(self.couplings.vacuum(1.0, dtype=torch.float64, device=device))
        return U.to(dtype)

    def transfer(self, y: torch.Tensor):
        """(..., 3, 3) the transfer function at `y` (see `transfer_matrix`). Read-out only."""
        _, V = self.frame(y)
        return transfer_matrix(V, self.vacuum_frame(y.dtype, y.device))


class ATAOState:
    """The three eigen-occupations plus the frame -- the full density matrix at any momentum.

    F = V diag(f) V^H is not flavour-diagonal: it carries the coherence of a mixed state, and what
    ATAO drops is only the rapidly oscillating part, which averages to nothing.
    """

    def __init__(self, particles, frame: MatterFrame):
        for p in particles:
            assert int(p.dofs) == 2, f"one eigenstate per species: dofs=2, not {int(p.dofs)}"
        self.particles = list(particles)
        self.frame = frame

    def occupancies(self, y: torch.Tensor):
        """(..., 3) the marched f_i at `y`, in eigenstate order."""
        return torch.stack([p.get_f(y) for p in self.particles], dim=-1)

    def frame_and_matrices(self, y: torch.Tensor):
        """(V, R, I) at `y`: one frame solve, for the observed leg where the projection wants V."""
        _, V = self.frame.frame(y)
        f = self.occupancies(y)
        R = _density(V, f)
        # delta_CP = 0 makes V real, so Im[F] vanishes identically. None says so to the kernels,
        # which then skip the Im half outright (see mx.tilde)
        return V, R, None

    def matrices(self, y: torch.Tensor):
        """(R, I) the flavour matrix at `y`: the kernels' entry point at every leg."""
        _, real, imag = self.frame_and_matrices(y)
        return real, imag

    @torch.no_grad()
    def energy_matrix(self, y: torch.Tensor, w: torch.Tensor):
        """(B, 3, 3) rho_nu = 2 int d^3p/(2pi)^3 p F (B21 eq. 2.4), the nu self-potential's source.

        `y` is a (B, Nq) quadrature grid and `w` the matching weights for int dy y^3 (.), up to any
        constant: each eigenstate's exact energy density times its f y^3-weighted average projector.
        That projector has unit trace, so the rule can only tilt the flavour composition, never the
        size -- Tr rho_nu is exactly sum_i rho_i whatever it does in the tail."""
        _, V = self.frame.frame(y)  # (B, Nq, 3, 3)
        g = w[..., None] * self.occupancies(y)  # (B, Nq, 3), the y^3 f measure per eigenstate
        proj = torch.einsum("...qi,...qai,...qbi->...abi", g, V, V)
        proj = proj / g.sum(dim=-2).clamp(min=self.particles[0].tiny)[..., None, None, :]
        rho = torch.stack([p.get_energy_density().reshape(-1) for p in self.particles], dim=-1)
        return (proj * rho[..., None, None, :]).sum(dim=-1)

    def flavour_occupancies(self, y: torch.Tensor):
        """(..., 3) F_aa = sum_i |V_ai|^2 f_i, the time-averaged flavour spectra. Read-outs only:
        per-flavour spectra are basis-dependent once collisions die (FPV §4.4)."""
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
        # comoving rule (see NeffCollisionTerm): GF^2 -> GF^2/a^4, me^2 -> a^2 me^2
        a = scale_factor(self.particles[0])
        return self.GF**2 / a**4, (a * self.me) ** 2

    def kernels(self, p, ys):
        """(Re[K_G], Im[K_G], Re[K_L], Im[K_L]) for this process, each (..., 3, 3)."""
        raise NotImplementedError

    def collision_contribution(
        self, nsamples, y1, breakdown=True, for_training=True, with_kappa=False
    ):
        p, det = self.sample_phase_space(nsamples, y1=y1, for_training=for_training)
        ys = self._leg_momenta(p)
        re_g, im_g, re_l, im_l = self.kernels(p, ys)
        # `sample_phase_space` pins the observed leg p1 to +z and broadcasts it over the inner draw,
        # so its frame is Ns eigenproblems, not Ns*N, and broadcasts back against the kernels
        V1, R1, I1 = self.state.frame_and_matrices(y1.clamp(min=self.f_eval_floor))
        # the gain and loss anticommutators are this eigenstate's rates and their difference is the
        # net term, so one evaluation serves both whether or not the breakdown is asked for
        net, gain, loss, kappa = _rates(re_g, im_g, re_l, im_l, R1, I1, V1[..., self.species])
        prefactor = self.multiplicity * det
        self.results = {"integrand": prefactor * net}
        if with_kappa:
            # kappa_i = Ghat_i + Lhat_i, affine in f_i because G is diagonal in this basis -- which
            # is exactly the structure get_Lambda's Patankar rate has
            self.results["integrand_kappa"] = prefactor * kappa
        if breakdown:
            self.results["integrand_gain"] = prefactor * gain
            self.results["integrand_loss"] = prefactor * loss
        if for_training and self.madnis is not None:  # same contract as the base term
            self.madnis.finish_stash(self.results["integrand"])


class ATAONuElectron(ATAOCollisionTerm):
    """nu_alpha e^- -> nu_gamma e^-  PLUS  nu_alpha e^+ -> nu_gamma e^+ (5.1.1 + 5.1.2, S = 1).

    Legs: p1 = nu (observed), p2 = e in, p3 = nu out, p4 = e out. The merge is exact (see
    `w_nu_electron`), so this is one term with the summed W map."""

    def kernels(self, p, ys):
        p1, p2, p3, _ = p.unbind(dim=-2)
        gf2, me2 = self._comoving_couplings()
        s = me2 + 2.0 * minkowski_inner(p1, p2)
        t = -2.0 * minkowski_inner(p1, p3)
        u = 2.0 * me2 - s - t
        w = mx.w_nu_electron(s, t, u, me2, gf2, self.weak)
        electron = self.particles[self.idxs_in[1]]
        f2, f4 = electron.get_f(ys[1]), electron.get_f(ys[3])
        R3, I3 = self.state.matrices(ys[2])
        return mx.kernels_nu_electron(R3, I3, f2, f4, w)


class ATAONuAnnihilation(ATAOCollisionTerm):
    """nu_alpha nubar_beta -> e^- e^+ (5.1.3, S = 1). Legs: p1, p2 = nu; p3, p4 = e."""

    def kernels(self, p, ys):
        p1, p2, p3, _ = p.unbind(dim=-2)
        gf2, me2 = self._comoving_couplings()
        s = 2.0 * minkowski_inner(p1, p2)
        t = me2 - 2.0 * minkowski_inner(p1, p3)
        u = 2.0 * me2 - s - t
        w = mx.w_nu_annihilation(s, t, u, me2, gf2, self.weak)
        electron = self.particles[self.idxs_out[0]]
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
