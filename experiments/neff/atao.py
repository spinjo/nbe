"""ATAO-(V,0): the three-flavour QKEs marched in the eigenbasis of H_eff.

Write H_eff(x,y) = V Lambda V^H and G = V^H F V. The diagonal of G obeys, EXACTLY,
`dG_ii/dx = (V^H K V)_ii - 2 Re sum_k Omega_ik G_ki` with Omega = V^H dV/dx -- the commutator has
dropped out. ATAO sets the off-diagonal G to zero, leaving three ordinary marched occupations

    Hx df_i/dx = (V^H C[V diag(f) V^H] V)_ii = (1 - f_i) Ghat_i - f_i Lhat_i ,
    Ghat_i = (V^H K_G V)_ii , Lhat_i = (V^H K_L V)_ii , kappa_i = Ghat_i + Lhat_i >= 0.

Oscillations and matter effects enter entirely through V(x,y); the fast phase is gone analytically,
so the state stays smooth in y and every species rides the standard CN/Picard path with a SCALAR
Patankar rate. Validity: H/omega and Gamma/omega, both <~ 1e-3 where anything happens; FPV
2008.01074 measure ATAO against the full QKE at 1e-6 on N_eff.

Species i is the i-th eigenvalue of H_eff in ASCENDING order -- a labelling that is continuous in
both x and y (no level crossings) and ends on the mass eigenstates.
"""

import math

import torch

from beans.bath import CollisionTerm
from beans.kinematics import minkowski_inner
from beans.linalg import arrowhead_eigh, matmul_small
from experiments.neff import mixing as mx

N_FLAVOURS = len(mx.FLAVOURS)


def rotated_diag(m, V):
    """diag(V^H m V), (..., 3): the eigenbasis diagonal of a flavour matrix.

    `.mH` rather than `.mT` throughout, so a complex V (delta_CP != 0) needs no rewrite.
    """
    return matmul_small(matmul_small(V.mH, m), V).diagonal(dim1=-2, dim2=-1)


def project(m, v):
    """(...,) v^H m v: ONE entry of `rotated_diag`, contracted against a single eigenvector.

    Every collision term reads exactly one diagonal entry -- its own species' -- so rotating the
    whole 3x3 twice and throwing two thirds away is pure waste. Contracting on the column also
    broadcasts a (Ns, 1, 3) observed-leg frame against a (Ns, N, 3, 3) kernel for free.
    """
    return torch.einsum("...ab,...a,...b->...", m, v.conj(), v)


# The batched symmetric solver allocates a WORKSPACE of ~8.5 KB per 3x3 fp64 matrix (measured on
# both the laptop and, far larger, on the cluster build): at production budgets one leg carries
# B*N ~ 2e6 momenta, so a single `eigh` asks for tens of GB and dies. Splitting the batch bounds the
# workspace by the chunk instead of the leg count and costs +0.7 % of the solver's time (measured at
# 1e5 matrices: 69.4 ms unsplit / 819 MB peak, 69.9 ms at this chunk / 91 MB).
EIGH_CHUNK = 8192


def chunked_eigh(H):
    """`torch.linalg.eigh` on (..., 3, 3), with the batch split into workspace-sized chunks.

    The general solver, kept as the reference `MatterFrame.frame` is checked against."""
    flat = H.reshape(-1, N_FLAVOURS, N_FLAVOURS)
    if flat.shape[0] <= EIGH_CHUNK:
        return torch.linalg.eigh(H)
    parts = [
        torch.linalg.eigh(flat[i : i + EIGH_CHUNK]) for i in range(0, flat.shape[0], EIGH_CHUNK)
    ]
    lam = torch.cat([p[0] for p in parts]).reshape(H.shape[:-1])
    V = torch.cat([p[1] for p in parts]).reshape(H.shape)
    return lam, V


def _pad_like(t, ref):
    # (B,) -> (B, 1, ..., 1), the broadcast rule get_f follows for a prepared batch quantity
    return t.reshape(t.shape[0], *([1] * (ref.ndim - 1)))


def _pad_matrix_like(m, ref):
    """(B, 3, 3) -> (B, 1, ..., 1, 3, 3), the same rule for a per-control-point MATRIX. A bare
    (3, 3) is already broadcastable and passes through."""
    if m.ndim == 2:
        return m
    return m.reshape(m.shape[0], *([1] * (ref.ndim - 1)), N_FLAVOURS, N_FLAVOURS)


def _traceless(m):
    """m - Tr[m]/3 * 1, per matrix. The identity commutes with H_eff, so only this part acts."""
    tr = m.diagonal(dim1=-2, dim2=-1).sum(-1)
    eye = torch.eye(N_FLAVOURS, dtype=m.dtype, device=m.device)
    return m - (tr / N_FLAVOURS)[..., None, None] * eye


class MatterFrame:
    """V(x, y) = the sorted eigenframe of H_eff(x, y).

    The eigenproblem runs in float64 unconditionally: at T ~ 5 MeV the spectrum spans
    V_mat/omega_21 ~ 1e5-1e7 (and ~1e9 in the tail at the march start), and eigenvector error is
    eps_mach*||H||/gap -- fine in fp64, O(1) in fp32.

    It is also never SOLVED as a general 3x3 problem. The whole y- and x-dependence is the single
    scalar s = 2 y^2 multiplying a fixed matter matrix, so `mx.arrowhead_reduction` collapses the
    family onto one arrowhead and `beans.linalg.arrowhead_eigh` closes it elementwise (see
    `frame`). That is ~9x faster than the batched `eigh` it replaces AND more accurate at the
    matter-dominated start; it also retires the per-matrix cuSOLVER workspace that used to OOM a
    production leg. The nu self-potential costs one more per-y rotation, not the general solver:
    `rho_nu` is momentum-integrated, so the pencil structure survives it.

    Unlike the V6/V8 closure this never divides by the Hubble rate -- eigenvectors are invariant
    under H_eff -> H_eff/(Hx) -- so nothing here reads a single row of a batched quantity, and
    conditional marches work per control point.
    """

    def __init__(self, electron, couplings: mx.Couplings, rho_nu_fn=None, rho_nu_floor=0.0):
        self.electron = electron
        self.couplings = couplings
        # None -> the nu self-potential is dropped (FPV's choice; B21 keep it and agree to 1e-5).
        # A callable returning the (..., 3, 3) matrix rho_nu = 2 int d^3p/(2pi)^3 p F switches it
        # on; `refresh_rho_nu` calls it, so the frame itself never triggers the integral it feeds.
        self.rho_nu_fn = rho_nu_fn
        # relative size below which the traceless part is treated as zero: at x_0 the three
        # eigen-occupations are degenerate, so it is fit noise there -- physically inert, but
        # enough, times 2 y^2, to set the near-degenerate mu-tau frame. 0 disables the gate.
        self.rho_nu_floor = float(rho_nu_floor)
        self._rho_nu = None  # cached TRACELESS self-potential; None == identically zero
        self.rho_nu_split = 0.0  # meter: ||traceless rho_nu||_F / Tr rho_nu
        self._vac = None
        self._vac_key = None

    @torch.no_grad()
    def refresh_rho_nu(self):
        """Recompute the cached self-potential from the current neutrino state.

        The frame depends on rho_nu, which depends on the frame; this closes the loop, evaluating
        `rho_nu_fn` against the previous cached value. The map is a contraction (the traceless
        self-term is <= 1e-3 of the charged-lepton term), so once per Picard iterate is implicit
        at convergence."""
        if self.rho_nu_fn is None:
            return
        m = self.rho_nu_fn().double()
        tl = _traceless(m)
        tr = m.diagonal(dim1=-2, dim2=-1).sum(-1).abs().amax().clamp(min=self.electron.tiny)
        self.rho_nu_split = float(tl.norm(dim=(-2, -1)).amax() / tr)
        self._rho_nu = None if self.rho_nu_split < self.rho_nu_floor else tl

    def _scale_factor(self):
        return math.exp(self.electron.logx) / self.electron.mass0

    def _vacuum(self, a, device):
        key = (a, device)
        if self._vac_key != key:
            vac = self.couplings.vacuum(a, dtype=torch.float64, device=device)
            self._vac = (vac, *mx.arrowhead_reduction(vac))
            self._vac_key = key
        return self._vac

    def h_eff(self, y: torch.Tensor):
        """(..., 3, 3) H_eff(y) in float64, symmetrised (the vacuum matrix is only symmetric to
        roundoff, and the eigen-decomposition's smoothness rests on h_ab == h_ba)."""
        e = self.electron
        a = self._scale_factor()
        y64 = y.double()
        rho_ep = (e.get_energy_density() + e.get_pressure_density()).detach().double()
        rho_nu = (
            torch.zeros(N_FLAVOURS, N_FLAVOURS, dtype=torch.float64, device=y.device)
            if self._rho_nu is None
            else _pad_matrix_like(self._rho_nu, y64)
        )
        H = mx.h_eff(
            y64,
            self._vacuum(a, y.device)[0],
            _pad_like(rho_ep, y64),
            rho_nu,
            self.couplings.c_w(a),
            self.couplings.c_z(a),
            y_min=e.tiny,
        )
        return 0.5 * (H + H.mH)

    def frame(self, y: torch.Tensor):
        """(lam (..., 3), V (..., 3, 3)) at `y`, eigenvalues ASCENDING, cast back to y's dtype.

        The column-sign ambiguity is irrelevant: only V e_i e_i^H V^H and |V_ai|^2 appear.

        H_eff never has to be BUILT here. Its whole (x, y) dependence is the single scalar
        s = 2 y^2 multiplying a fixed matter matrix B, so `mx.arrowhead_reduction` turns the entire
        family into one arrowhead and `arrowhead_eigh` diagonalises it elementwise -- no eigh, no
        per-matrix workspace, and better conditioned than eigh at the matter-dominated start.
        With the self-potential off, B = c_w (rho_e+P_e) Pi_e is rank one and only the arrowhead's
        HEAD moves; with it on, `mx.matter_arrowhead` adds one per-y mu-tau rotation and the poles
        and arms move too. Both paths are the same elementwise cost -- neither builds H.
        """
        e = self.electron
        a = self._scale_factor()
        _, R, head, z, s = self._vacuum(a, y.device)
        y64 = y.double().clamp(min=e.tiny)
        rho_ep = (e.get_energy_density() + e.get_pressure_density()).detach().double()
        ss = 2.0 * y64.square()
        sigma = self.couplings.c_w(a) * ss * _pad_like(rho_ep, y64)  # the charged-lepton term
        if self._rho_nu is None:
            mu, W = arrowhead_eigh(head - sigma, z, s)
        else:
            # R acts on the mu-tau plane alone, so it leaves Pi_e -- and hence the charged-lepton
            # term -- exactly where it was: only rho_nu has to be carried into the arrowhead's
            # frame, and `sigma` still just shifts the head.
            rot = torch.einsum("ji,...jk,kl->...il", R, _pad_matrix_like(self._rho_nu, y64), R)
            head_y, z_y, s_y, ja, jb = mx.matter_arrowhead(
                head, z, s, self.couplings.c_z(a) * rot, ss
            )
            mu, W = arrowhead_eigh(head_y - sigma, z_y, s_y)
            # W <- J W, J being the mu-tau rotation whose two columns are (ja, jb): three row
            # updates, since J's first row and column are the identity's
            W = torch.stack(
                [
                    W[..., 0, :],
                    ja[..., 0:1] * W[..., 1, :] + jb[..., 0:1] * W[..., 2, :],
                    ja[..., 1:2] * W[..., 1, :] + jb[..., 1:2] * W[..., 2, :],
                ],
                dim=-2,
            )
        lam = mu / (2.0 * y64)[..., None]  # the arrowhead solves 2y*H_eff, whose order is H_eff's
        # a fixed 3x3 against a batch: einsum keeps it a single GEMM, `R @ W` would
        # broadcast R into a batched one and cost ~9x
        return lam.to(y.dtype), torch.einsum("ij,...jk->...ik", R, W).to(y.dtype)

    def vacuum_frame(self, dtype=None, device=None):
        """(3, 3) the vacuum eigenframe, columns ASCENDING -- what an adiabatic eigenstate i ends on.

        This is the PMNS matrix with its columns in eigenvalue order, which is the identity for NO
        but the permutation (3, 1, 2) for IO: eigenstate labels follow the sorted eigenvalue, so the
        vacuum end point has to be sorted the same way. `a` cancels (a^2 > 0 rescales, never reorders).
        """
        _, U = torch.linalg.eigh(self.couplings.vacuum(1.0, dtype=torch.float64, device=device))
        return U.to(torch.get_default_dtype() if dtype is None else dtype)

    def transfer(self, y: torch.Tensor):
        """(..., 3, 3) T[a, b] = sum_i |V_ai|^2 |U_bi|^2 -- the ATAO transfer function (FPV eq. 4.12):
        the probability that a flavour-a state produced at (x, y) is measured as flavour b once the
        frame has relaxed to vacuum. Read-out only."""
        _, V = self.frame(y)
        U = self.vacuum_frame(dtype=y.dtype, device=y.device)
        return torch.einsum("...ai,bi->...ab", V.square(), U.square())


class ATAOState:
    """The three eigen-occupations plus the frame -- i.e. the full density matrix at any momentum.

    `matrices` is the collision kernels' entry point and returns F = V diag(f) V^H in the (R, I)
    split they expect. F is NOT flavour-diagonal: it carries the coherence of a mixed state; what
    ATAO drops is only the rapidly oscillating part, which averages to nothing.
    """

    def __init__(self, particles, frame: MatterFrame):
        assert len(particles) == N_FLAVOURS, (
            f"ATAO marches {N_FLAVOURS} eigenstates, got {len(particles)} species"
        )
        for p in particles:
            assert int(p.dofs) == 2, (
                f"one eigenstate per species (nu + nubar), so dofs=2, not {int(p.dofs)}"
            )
        self.particles = list(particles)
        self.frame = frame

    def occupancies(self, y: torch.Tensor):
        """(..., 3) the marched f_i at `y`, in eigenstate order."""
        return torch.stack([p.get_f(y) for p in self.particles], dim=-1)

    def frame_and_matrices(self, y: torch.Tensor):
        """(V, R, I) at `y` -- one frame solve, for the observed leg where the projection wants V."""
        _, V = self.frame.frame(y)
        f = self.occupancies(y)
        # [HOOK, ATAO-1] the quasi-static coherence enters here: V (diag f + G1) V^H
        R = matmul_small(V * f.unsqueeze(-2), V.mH)  # V diag(f) V^H, no diag(f) in between
        # delta_CP = 0: V is real, so F is real symmetric and Im[F] is IDENTICALLY zero. None says
        # so to the kernels, which then skip the Im half outright (see mx.tilde)
        return V, R, None

    def matrices(self, y: torch.Tensor):
        """(R, I) the flavour matrix at `y`: the kernels' entry point at every leg."""
        return self.frame_and_matrices(y)[1:]

    @torch.no_grad()
    def energy_matrix(self, y: torch.Tensor, w: torch.Tensor):
        """(B, 3, 3) rho_nu = 2 int d^3p/(2pi)^3 p F (B21 eq. 2.4), the nu self-potential's source.

        `y` is a (B, Nq) quadrature grid and `w` the matching weights for INT dy y^3 (.), up to
        any constant: the integral is not evaluated directly but as (each eigenstate's exact energy
        density) x (its f y^3-weighted average projector V_i V_i^H). The averaged projector has
        unit trace, so the quadrature can only tilt the flavour composition, never the size --
        Tr rho_nu is exactly sum_i rho_i whatever the rule does in the tail."""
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
    """A QKE process for ONE marched eigenstate, on that species' own outer draw.

    The matrix kernels are evaluated on the full F at every leg; the observed species' rate is the
    projection (V^H . V)_ii at the observed leg. Both the net term and the Patankar rate come back
    on the standard SCALAR (Ns, N) contract, so the ordinary `Bath` step-term path applies.
    """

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
        e = self.particles[0]
        a = math.exp(e.logx) / e.mass0
        return self.GF**2 / a**4, (a * self.me) ** 2

    def _leg_momenta(self, p):
        ys = p[..., 1:].square().sum(dim=-1).clamp(min=self.tiny).sqrt()
        return ys.clamp(min=self.f_eval_floor).unbind(dim=-1)

    def kernels(self, p, ys):
        """(Re[K_G], Im[K_G], Re[K_L], Im[K_L]) for this process, each (..., 3, 3)."""
        raise NotImplementedError

    def collision_contribution(
        self, nsamples, y1, breakdown=True, for_training=True, with_kappa=False
    ):
        p, det = self.sample_phase_space(nsamples, y1=y1, for_training=for_training)
        ys = self._leg_momenta(p)
        re_g, im_g, re_l, im_l = self.kernels(p, ys)
        # The observed leg IS y1: `sample_phase_space` pins p1 to +z and broadcasts it over the
        # inner draw, so its frame is Ns eigenproblems, not Ns*N, and broadcasts back against the
        # kernels. (The masked-out samples, where p1 was zeroed, carry det = 0 either way.)
        V1, R1, I1 = self.state.frame_and_matrices(y1.clamp(min=self.f_eval_floor))
        v1 = V1[..., self.species]
        # the gain and loss anticommutators ARE this eigenstate's rates, and their difference is
        # the net term -- one evaluation serves both, whether or not the breakdown is asked for
        gain, loss = mx.collision_gain_loss_re(re_g, im_g, re_l, im_l, R1, I1)
        self.results = {"integrand": self.multiplicity * project(gain - loss, v1) * det}
        if with_kappa:
            # kappa_i = Ghat_i + Lhat_i: ONE projection of K_G + K_L. Affine in f_i because G is
            # diagonal in this basis, which is exactly the structure get_Lambda's Patankar rate has.
            kappa = project(re_g + re_l, v1)
            self.results["integrand_kappa"] = self.multiplicity * kappa * det
        if breakdown:
            self.results["integrand_pls"] = self.multiplicity * project(gain, v1) * det
            self.results["integrand_mns"] = self.multiplicity * project(loss, v1) * det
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
        gf2 = mx.as_field(gf2, s)
        me2_t = mx.as_field(me2, s)
        w = mx.w_nu_electron(s, t, u, me2_t, gf2, self.weak)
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
        gf2 = mx.as_field(gf2, s)
        me2_t = mx.as_field(me2, s)
        w = mx.w_nu_annihilation(s, t, u, me2_t, gf2, self.weak)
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
    """nu_alpha nubar_beta -> nu_gamma nubar_delta (5.1.5, S = 1); legs 2 and 4 are antineutrinos."""

    def kernels(self, p, ys):
        gf2, _, u = self._mandelstam(p)
        return mx.kernels_nu_pair(*self._legs(ys), 8.0 * gf2 * u**2)
