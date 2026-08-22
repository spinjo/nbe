"""ATAO-(V,0): the three-flavour QKEs marched in the eigenbasis of H_eff (NEFF_MIXING.md).

Write H_eff(x,y) = V Lambda V^H and G = V^H F V. The diagonal of G obeys, EXACTLY,
`dG_ii/dx = (V^H K V)_ii - 2 Re sum_k Omega_ik G_ki` with Omega = V^H dV/dx -- the commutator has
dropped out. ATAO sets the off-diagonal G to zero, leaving three ordinary marched occupations

    Hx df_i/dx = (V^H C[V diag(f) V^H] V)_ii = (1 - f_i) Ghat_i - f_i Lhat_i ,
    Ghat_i = (V^H K_G V)_ii , Lhat_i = (V^H K_L V)_ii , kappa_i = Ghat_i + Lhat_i >= 0.

Oscillations and matter effects enter entirely through V(x,y); the fast phase is gone analytically,
so the state stays smooth in y and every species rides the standard CN/Picard path with a SCALAR
Patankar rate. Validity: H/omega and Gamma/omega, both <~ 1e-3 where anything happens
(NEFF_MIXING.md §2-§3); FPV 2008.01074 measure ATAO against the full QKE at 1e-6 on N_eff.

Species i is the i-th eigenvalue of H_eff in ASCENDING order -- a labelling that is continuous in
both x and y (no level crossings, NEFF_MIXING.md §2.3) and ends on the mass eigenstates.
"""

import math

import torch

from beans.bath import CollisionTerm
from beans.kinematics import minkowski_inner
from experiments.neff import mixing as mx

N_FLAVOURS = len(mx.FLAVOURS)


def rotated_diag(m, V):
    """diag(V^H m V), (..., 3): the eigenbasis diagonal of a flavour matrix.

    `.mH` rather than `.mT` throughout, so a complex V (delta_CP != 0) needs no rewrite.
    """
    return (V.mH @ m @ V).diagonal(dim1=-2, dim2=-1)


# The batched symmetric solver allocates a WORKSPACE of ~8.5 KB per 3x3 fp64 matrix (measured on
# both the laptop and, far larger, on the cluster build): at production budgets one leg carries
# B*N ~ 2e6 momenta, so a single `eigh` asks for tens of GB and dies. Splitting the batch bounds the
# workspace by the chunk instead of the leg count and costs +0.7 % of the solver's time (measured at
# 1e5 matrices: 69.4 ms unsplit / 819 MB peak, 69.9 ms at this chunk / 91 MB).
EIGH_CHUNK = 8192


def chunked_eigh(H):
    """`torch.linalg.eigh` on (..., 3, 3), with the batch split into workspace-sized chunks."""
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


class MatterFrame:
    """V(x, y) = the sorted eigenframe of H_eff(x, y).

    H_eff is built and diagonalised in float64 unconditionally: at T ~ 5 MeV its spectrum spans
    V_mat/omega_21 ~ 1e5-1e7, and eigenvector error is eps_mach*||H||/gap, i.e. 1e-9 in fp64 but
    O(1) in fp32. The 3x3 cost is nil next to the collision MC.

    Unlike the V6/V8 closure this never divides by the Hubble rate -- eigenvectors are invariant
    under H_eff -> H_eff/(Hx) -- so nothing here reads a single row of a batched quantity, and
    conditional marches work per control point.
    """

    def __init__(self, electron, couplings: mx.Couplings, rho_nu_fn=None):
        self.electron = electron
        self.couplings = couplings
        # None -> the nu self-potential is dropped (FPV's choice; B21 keep it and agree to 1e-5).
        # A callable returning the (3, 3) matter matrix rho_nu is the hook for switching it on.
        self.rho_nu_fn = rho_nu_fn
        self._vac = None
        self._vac_key = None

    def _scale_factor(self):
        return math.exp(self.electron.logx) / self.electron.mass0

    def _vacuum(self, a, device):
        key = (a, device)
        if self._vac_key != key:
            self._vac = self.couplings.vacuum(a, dtype=torch.float64, device=device)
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
            if self.rho_nu_fn is None
            else self.rho_nu_fn().double()
        )
        H = mx.h_eff(
            y64,
            self._vacuum(a, y.device),
            _pad_like(rho_ep, y64),
            rho_nu,
            self.couplings.c_w(a),
            self.couplings.c_z(a),
            y_min=e.tiny,
        )
        return 0.5 * (H + H.mH)

    def frame(self, y: torch.Tensor):
        """(lam (..., 3), V (..., 3, 3)) at `y`, eigenvalues ASCENDING, cast back to y's dtype.

        The column-sign ambiguity of eigh is irrelevant: only V e_i e_i^H V^H and |V_ai|^2 appear.
        """
        lam, V = chunked_eigh(self.h_eff(y))
        return lam.to(y.dtype), V.to(y.dtype)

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
        return V.square() @ U.square().mT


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
        """(V, R, I) at `y` -- one eigh, for the observed leg where the projection also needs V."""
        _, V = self.frame.frame(y)
        f = self.occupancies(y)
        # [HOOK, ATAO-1] the quasi-static coherence enters here: V (diag f + G1) V^H
        R = V @ torch.diag_embed(f) @ V.mH
        return V, R, torch.zeros_like(R)  # delta_CP = 0: V real, F real symmetric

    def matrices(self, y: torch.Tensor):
        """(R, I) the flavour matrix at `y`: the kernels' entry point at every leg."""
        return self.frame_and_matrices(y)[1:]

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
        self, *args, state: ATAOState, species: int, me, GF, gV=-0.040, gA=-0.506, **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.state = state
        self.species = int(species)
        self.me = me
        self.GF = GF
        self.gV, self.gA = gV, gA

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
        V1, R1, I1 = self.state.frame_and_matrices(ys[0])
        i = self.species
        re, _ = mx.collision_re_im(re_g, im_g, re_l, im_l, R1, I1)
        self.results = {"integrand": self.multiplicity * rotated_diag(re, V1)[..., i] * det}
        if with_kappa:
            # kappa_i = Ghat_i + Lhat_i: ONE rotation of K_G + K_L. Affine in f_i because G is
            # diagonal in this basis, which is exactly the structure get_Lambda's Patankar rate has.
            kappa = rotated_diag(re_g + re_l, V1)[..., i]
            self.results["integrand_kappa"] = self.multiplicity * kappa * det
        if breakdown:  # the two anticommutator halves ARE this eigenstate's gain and loss rates
            gain, loss = mx.collision_gain_loss_re(re_g, im_g, re_l, im_l, R1, I1)
            self.results["integrand_pls"] = self.multiplicity * rotated_diag(gain, V1)[..., i] * det
            self.results["integrand_mns"] = self.multiplicity * rotated_diag(loss, V1)[..., i] * det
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
        w = mx.w_nu_electron(s, t, u, me2_t, gf2, self.gV, self.gA)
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
        w = mx.w_nu_annihilation(s, t, u, me2_t, gf2, self.gV, self.gA)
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
