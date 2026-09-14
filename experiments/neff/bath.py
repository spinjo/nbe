"""Collision operator for the Neff system: a learned neutrino plus trained EM-sector equilibrium
particles (electron + photon sharing one temperature dof), coupled by weak processes. The EM sector
marches as one more species, driven by the eq. 243 energy-balance source, not a collision draw."""

import torch

from beans.bath import Bath, CollisionStepTerm, CollisionTerm
from beans.kinematics import minkowski_inner
from beans.quadrature import get_nodes_weights
from experiments.logger import LOGGER
from experiments.neff import atao
from experiments.neff import mixing as mx
from experiments.neff.coupling import EnergyFluxCoupling


class NeffBathBase(EnergyFluxCoupling, Bath):
    """Shared Neff machinery: the weak-coupling constants, the EM energy-balance source (eq. 243)
    and the neutrino -> EM energy-flux cache. Subclasses build the collision operator itself."""

    def __init__(
        self,
        *args,
        me=0.51099895,
        GF=1.1663787e-11,
        gV=-0.040,
        gA=-0.506,
        em_coupling=False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        # effective low-energy NC couplings (Bennett 2012.02726 Table 1, radiatively corrected);
        # the tree-level -1/2 + sin2w / sin2w overstates the nu_e-e rate
        self.couplings = {"me": me, "GF": GF, "gV": gV, "gA": gA}
        self.em_coupling = bool(em_coupling)  # nu->EM energy flux Q in the T_EM source
        self.em_ip = 0  # the EM species' bath index, stepped by the energy-balance source
        self.em_last = None  # last _em_step_term's source channels, on a committed step only
        # each neutrino's per-control-point drho_nu/dlogx, handed over once per Picard iterate
        self._nu_flux = {}
        self.electron = self.particles[0]  # electron is always bath particle 0
        self.process_list_by_particle = {i: [] for i in range(len(self.particles))}
        self.nu_ips = []  # bath indices of the neutrino species, the keys of _nu_flux

    def coupling_source_ips(self):
        # the only gate on the flux: with the coupling off, EnergyFluxCoupling never pushes one
        return tuple(self.nu_ips) if self.em_coupling else ()

    @torch.no_grad()
    def set_coupling_source(self, sources):
        # drho_nu_j/dlogx per control point, exact quadrature of the committed fit change
        self._nu_flux = {ip: q.detach().reshape(-1) for ip, q in sources.items()}

    @torch.no_grad()
    def get_collision_step_term(self, y1, nsamples, ip=0, accumulate=1, for_training=True):
        if ip == self.em_ip:  # EM species: the energy-balance source
            return self._em_step_term(y1)
        return super().get_collision_step_term(
            y1, nsamples, ip=ip, accumulate=accumulate, for_training=for_training
        )

    def _em_step_term(self, y1):
        # the eq. 243 source (rho_e - 3 P_e) - Q, Q = sum_j drho_nu_j/dlogx, per outer slot and
        # noise-free on both parts. Kept per row rather than row-averaged: a broadcast mean is a
        # Jensen error quadratic in the prior width.
        e = self.electron
        src = (e.get_energy_density() - 3.0 * e.get_pressure_density()).detach().reshape(-1)
        # the flux dict is empty unless EnergyFluxCoupling pushed, i.e. unless em_coupling
        Q = sum(self._nu_flux.values(), torch.zeros_like(src))
        ones = torch.ones_like(y1.reshape(-1))
        step_t = (src - Q) * ones
        # the closure books are one scalar per step, so a per-row channel enters as its average
        self.em_last = {"src_new": float(src.mean()), "coupling_source": float(Q.mean())}
        return CollisionStepTerm(step_term=step_t, std=torch.zeros_like(ones), c_over_h=step_t)


class NeffNoMixing(NeffBathBase):
    def __init__(self, *args, processes="self", **kwargs):
        super().__init__(*args, **kwargs)
        assert processes in ("none", "self", "all"), f"processes={processes} not supported"
        # bath layout [e=0, nu_e=1, nu_x=mu+tau=2, photon=3] (PDF Table 1 / B.8-B.11). A collision
        # term evolves only its first incoming leg, so the cross-flavour channels need the mirrored
        # (1,2)/(2,1) pair to transfer energy both ways. "none" is the EM-only bath.
        kw = {"particles": self.particles, **self.couplings}
        # get_amplitude is summed over every partner and final mode the merged species bundles
        # (e = {e^-, e^+}, nu_e = {nu_e, nubar_e}, nu_x = {nu_mu, nu_tau} + bars), so the
        # identical-pair 1/2 rides inside the amplitude and multiplicity stays 1 -- the
        # opposite of NeffATAO, whose unsummed kernels carry it in ATAONuSelf's multiplicity.
        gV, gA = self.couplings["gV"], self.couplings["gA"]
        ge2 = gV**2 + gA**2  # g_{e,2}
        rows = () if processes == "none" else ((1, 2, 1, 2.0, 1.0), (2, 1, 2, 1.0, 0.0))
        for nu, other, n_flavours, w, delta in rows:
            procs = [
                NeutrinoSelfInteraction(
                    idxs_in=(nu, nu), idxs_out=(nu, nu), n_flavours=n_flavours, **kw
                ),
                NeutrinoCrossScattering(
                    idxs_in=(nu, other), idxs_out=(nu, other), flavour_weight=w, **kw
                ),
                NeutrinoFlavourAnnihilation(
                    idxs_in=(nu, nu), idxs_out=(other, other), flavour_weight=w, **kw
                ),
            ]
            if processes == "all":  # "self" is the nu-nu sector alone
                procs += [
                    NeutrinoElectronScattering(
                        idxs_in=(nu, 0),
                        idxs_out=(nu, 0),
                        C_alpha=ge2 + 2.0 * delta * (1.0 + gV + gA),
                        delta=delta,
                        **kw,
                    ),
                    NeutrinoElectronAnnihilation(
                        idxs_in=(nu, nu), idxs_out=(0, 0), delta=delta, **kw
                    ),
                ]
            self.process_list += procs
            self.process_list_by_particle[nu] = procs

        # neutrino species = bath indices with a nonempty process list (the EM sink sums them)
        self.nu_ips = [i for i, v in self.process_list_by_particle.items() if v]
        LOGGER.info(f"Initialized {len(self.process_list)} processes: {self.process_list}")


class NeffCollisionTerm(CollisionTerm):
    def __init__(self, *args, me, GF, gV=-0.040, gA=-0.506, **kwargs):
        super().__init__(*args, **kwargs)
        self.me = me
        self.GF = GF
        # electron couplings to the Z (PDF B.8/B.9), flavour-independent
        self.ge1 = gV + gA  # g_{e,1}
        self.gt1 = gV - gA  # \tilde g_{e,1}

    def _comoving_couplings(self):
        # the bath puts the electron first (NeffBathBase.electron)
        return atao.comoving_couplings(self.particles[0], self.GF, self.me)

    def _electron_couplings(self, p1):
        # (GF^2, me^2) with the electron's thermal mass shift, per row of the (..., 4) leg p1
        return atao.electron_couplings(self.particles[0], self.GF, self.me, p1[..., 0])


class NeutrinoElectronScattering(NeffCollisionTerm):
    """nu_alpha e^-/e^+ -> nu_alpha e^-/e^+ (PDF B.9); legs p1=nu_in, p2=e_in, p3=nu_out, p4=e_out.
    Summing the two targets (the electron species bundles both) symmetrizes gL^2, gR^2 into
    C_alpha = g_{e,2} + 2 delta_{a,e} (1 + g_{e,1}); the m^2 t cross term is swap-invariant."""

    def __init__(self, *, C_alpha, delta, **kwargs):
        super().__init__(**kwargs)
        self.C = C_alpha
        self.delta = delta

    def get_amplitude(self, p):
        p1, p2, p3, _ = p.unbind(dim=-2)
        gf2, me2 = self._electron_couplings(p1)
        s = me2 + 2.0 * minkowski_inner(p1, p2)  # (p1+p2)^2, p1 massless, p2^2 = me2
        t = -2.0 * minkowski_inner(p1, p3)  # (p1-p3)^2, both neutrinos massless
        u = 2.0 * me2 - s - t  # on-shell s+t+u = 2 me^2
        gLgR = (self.ge1 + 2.0 * self.delta) * self.gt1
        return 16.0 * gf2 * (self.C * ((s - me2) ** 2 + (u - me2) ** 2) + 2.0 * gLgR * me2 * t)


class NeutrinoElectronAnnihilation(NeffCollisionTerm):
    """nu nubar <-> e^+ e^- (PDF B.8), the s/u crossing of the scattering form; legs p1,p2=nu,
    p3,p4=e. c_L = g_{e,1} + 2 delta CC-enhances nu_e; c_R = gt_{e,1} is delta-invariant."""

    def __init__(self, *, delta, **kwargs):
        super().__init__(**kwargs)
        self.delta = delta

    def get_amplitude(self, p):
        p1, p2, p3, _ = p.unbind(dim=-2)
        gf2, me2 = self._electron_couplings(p1)
        s = 2.0 * minkowski_inner(p1, p2)  # (p1+p2)^2, massless neutrino pair
        t = me2 - 2.0 * minkowski_inner(p1, p3)  # (p1-p3)^2, p1 massless, p3^2 = me2
        u = 2.0 * me2 - s - t  # on-shell s+t+u = 2 me^2
        cL = self.ge1 + 2.0 * self.delta
        cR = self.gt1
        return (
            8.0 * gf2 * (cL**2 * (u - me2) ** 2 + cR**2 * (t - me2) ** 2 + 2.0 * me2 * cL * cR * s)
        )


class NuNuInteraction(NeffCollisionTerm):
    """Common nu-nu kinematics, all legs massless: 8 G_F^2 (a_s s^2 + a_u u^2) with u = -(s+t).
    Subclasses set (a_s, a_u), summed over the modes their merged species bundles."""

    a_s = 0.0
    a_u = 0.0

    def get_amplitude(self, p):
        p1, p2, p3, _ = p.unbind(dim=-2)
        s = 2.0 * minkowski_inner(p1, p2)  # (p1+p2)^2, massless pair
        t = -2.0 * minkowski_inner(p1, p3)  # (p1-p3)^2, both massless
        gf2, _ = self._comoving_couplings()  # massless: only the GF rescale
        return 8.0 * gf2 * (self.a_s * s**2 + self.a_u * (s + t) ** 2)


class NeutrinoSelfInteraction(NuNuInteraction):
    """Every channel internal to one merged nf-flavour species; sets the re-thermalization rate."""

    def __init__(self, *, n_flavours, **kwargs):
        super().__init__(**kwargs)
        # a_s = 2 same-flavour + (nf-1) distinct nu nu -> nu nu; a_u = 4 + (nf-1) for nu nubar ->
        # nu nubar (s/t interference on the same flavour) plus (nf-1) flavour-changing pairs
        self.a_s = float(n_flavours + 1)
        self.a_u = 2.0 * float(n_flavours + 1)


class NeutrinoCrossScattering(NuNuInteraction):
    """Elastic nu_alpha nu_beta scattering across the species split, at one weight per partner
    flavour seen."""

    def __init__(self, *, flavour_weight, **kwargs):
        super().__init__(**kwargs)
        self.a_s = self.a_u = float(flavour_weight)


class NeutrinoFlavourAnnihilation(NuNuInteraction):
    """Flavour-changing nu_alpha nubar_alpha -> nu_beta nubar_beta: moves number and energy between
    the nu species, at one weight per final flavour."""

    def __init__(self, *, flavour_weight, **kwargs):
        super().__init__(**kwargs)
        self.a_u = float(flavour_weight)


class NeffATAO(NeffBathBase):
    """ATAO-(V,0) bath: the three eigen-occupations of H_eff as ordinary marched species.

    Layout [e=0, nu_1=1, nu_2=2, nu_3=3, photon=4] at dofs=2 each, species i = the i-th eigenvalue
    of H_eff in ascending order. The matrix kernels evaluate the full F = V diag(f) V^H at every leg
    and project the rate onto the observed species' own eigenvector, so the net term and the
    Patankar rate stay scalars and nothing below NeffBathBase needs an override.
    """

    def __init__(
        self,
        *args,
        processes="all",
        dm2_21=mx.DM2_21,
        inverted_ordering=False,
        dm2_3l_no=mx.DM2_3L_NO,
        dm2_3l_io=mx.DM2_3L_IO,
        sin2_th12=mx.SIN2_TH12,
        sin2_th13=mx.SIN2_TH13,
        sin2_th23=mx.SIN2_TH23,
        coupling_scheme="ht_me",
        sin2w_shift=0.0,
        self_potential=True,
        self_potential_num_quad=48,
        self_potential_floor=1e-6,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        assert processes in ("self", "all"), f"processes={processes} not supported"
        me, GF = self.couplings["me"], self.couplings["GF"]
        nu_ips = list(range(1, len(self.particles) - 1))  # between the electron and the photon
        assert len(nu_ips) == mx.N_FLAVOURS, f"ATAO marches {mx.N_FLAVOURS} eigenstates: {nu_ips}"
        dm2_31 = mx.dm2_31(
            inverted_ordering, dm2_21=dm2_21, dm2_3l_no=dm2_3l_no, dm2_3l_io=dm2_3l_io
        )
        self.osc = mx.Couplings(
            GF,
            dm2_21=dm2_21,
            dm2_31=dm2_31,
            sin2_th12=sin2_th12,
            sin2_th13=sin2_th13,
            sin2_th23=sin2_th23,
        )
        # "gv_ga" is the flavour-blind scalar pair; every other scheme is flavour-diagonal
        self.weak = (
            mx.WeakCouplings.from_gv_ga(self.couplings["gV"], self.couplings["gA"])
            if coupling_scheme == "gv_ga"
            else mx.WeakCouplings.from_scheme(coupling_scheme, shift=sin2w_shift)
        )
        self.frame = atao.MatterFrame(
            self.electron,
            self.osc,
            rho_nu_fn=(self._rho_nu if self_potential else None),
            rho_nu_floor=self_potential_floor,
        )
        self.state = atao.ATAOState([self.particles[i] for i in nu_ips], self.frame)
        # Gauss-Laguerre in y for the self-potential's f y^3 average; it only weights the
        # projector, so it is nowhere near the moment quadrature
        nodes, weights = get_nodes_weights(int(self_potential_num_quad), dtype=torch.float64)
        device = next(self.particles.parameters()).device
        self._sp_nodes = nodes.to(device=device)
        self._sp_weights = (weights * nodes.exp() * nodes**3).to(device=device)

        kw = {
            "particles": self.particles,
            "state": self.state,
            "me": me,
            "GF": GF,
            "weak": self.weak,
        }
        em = self.em_ip
        for i, nu in enumerate(nu_ips):  # every free nu leg samples the observed species' law
            procs = [
                atao.ATAONuSelf(
                    idxs_in=(nu, nu), idxs_out=(nu, nu), multiplicity=0.5, species=i, **kw
                ),
                atao.ATAONuPair(idxs_in=(nu, nu), idxs_out=(nu, nu), species=i, **kw),
            ]
            if processes == "all":
                procs += [
                    atao.ATAONuElectron(idxs_in=(nu, em), idxs_out=(nu, em), species=i, **kw),
                    atao.ATAONuAnnihilation(idxs_in=(nu, nu), idxs_out=(em, em), species=i, **kw),
                ]
            self.process_list += procs
            self.process_list_by_particle[nu] = procs
        self.nu_ips = nu_ips
        self._prev_frame = None  # (logx, V) of the last diagnostics call: the frame-rate meter
        LOGGER.info(
            f"Initialized ATAO: {len(self.process_list)} processes on {len(nu_ips)} species"
        )

    # --- the nu self-potential (B21 eq. 2.4) ---------------------------------------------------

    @torch.no_grad()
    def _rho_nu(self):
        """(B, 3, 3) neutrino energy-density matrix for H_eff's self-term, evaluated against the
        frame the previous value built. Called only from MatterFrame.refresh_rho_nu."""
        cond = self.state.particles[0].condition
        # the prepared batch is the outer sample count, not a control-point grid: with no condition
        # axes every row is the same control point, and one row broadcasts against the frame's grids
        y = self._sp_nodes.to(dtype=cond.dtype).unsqueeze(0).expand(cond.shape[0], -1)
        m = self.state.energy_matrix(y, self._sp_weights.to(dtype=y.dtype))
        return m[:1] if cond.shape[1] == 0 else m

    def on_iterate(self):
        self.frame.refresh_rho_nu()

    # --- telemetry: the two ratios ATAO rests on, measured on the solution ----------------------

    @torch.no_grad()
    def atao_diagnostics(self, y: torch.Tensor):
        """Per-step meters, no MC draw: ATAO's two small parameters plus the flavour read-outs. y
        follows the ordinary particle broadcasting rule (the prepared batch must be 1 or len(y))."""
        y = y.reshape(-1)
        lam, V = self.frame.frame(y)
        # these are scalar meters, not the physics path, so row 0's Hubble stands for the batch
        hubble = float(self.get_hubble().reshape(-1)[0])
        omega = (lam.unsqueeze(-1) - lam.unsqueeze(-2)).abs() / hubble  # omega_ij in dlnx units
        gap = (lam[..., 1:] - lam[..., :-1]).abs().amin(dim=-1) / hubble
        # both terms ATAO drops (FPV 3.5, 3.6) vanish on a degenerate state whatever the frame, so
        # the split is per pair and number-weighted: a raw max of (f_max - f_min)/f_mean would read
        # pretrain noise in the exponential tail, where there are no neutrinos to mistreat
        f = self.state.occupancies(y)
        w = y**3
        norm = (w * f.mean(dim=-1)).sum().clamp(min=self.tiny)
        split = w[:, None, None] * (f.unsqueeze(-1) - f.unsqueeze(-2)).abs()  # (N, 3, 3)
        off = 1.0 - torch.eye(mx.N_FLAVOURS, dtype=f.dtype, device=f.device)
        # share of the neutrino number on pair (i, j) over the e-folds that pair takes to oscillate
        risk = (split / omega.clamp(min=self.tiny)).sum(dim=0) / norm * off
        out = {
            "gap_over_H": float(gap.min()),
            "atao_risk": float(risk.max()),
            # ||traceless rho_nu||_F / Tr rho_nu, the share of the self-potential that acts at all
            "rho_nu_split": self.frame.rho_nu_split,
        }
        # |Omega_ij|/|omega_ij|, the adiabaticity condition, by finite difference of the frame
        # between telemetry calls; eigh fixes column signs only up to a flip, so align first
        logx = float(self.electron.logx)
        prev = self._prev_frame
        if prev is not None and prev[1].shape == V.shape and logx > prev[0]:
            sign = (prev[1] * V).sum(dim=-2, keepdim=True).sign()
            dV = (torch.where(sign == 0, V, sign * V) - prev[1]) / (logx - prev[0])
            frame_rate = (V.mH @ dV).abs()
            eye = torch.eye(mx.N_FLAVOURS, dtype=V.dtype, device=V.device)
            out["frame_rate_over_gap"] = float(
                (frame_rate / omega.clamp(min=self.tiny) * (1.0 - eye)).max()
            )
        self._prev_frame = (logx, V)
        # flavour read-outs F_aa = sum_i |V_ai|^2 f_i in comoving energy-density units; basis
        # artefacts once collisions die (FPV 4.4), the marched f_i are the physics. Sorted for the
        # trapezoid only: y may be an unsorted draw
        ys, order = y.sort()
        fl = self.state.flavour_occupancies(y)[order]
        rho = torch.trapezoid(ys[:, None] ** 3 * fl, ys, dim=0)
        out.update({f"rho_nu_{a}": float(v) for a, v in zip(mx.FLAVOURS, rho, strict=True)})
        # T(e->e) at y = 5 (FPV Fig. 5): 0.677 while matter dominates, 0.55 in the vacuum frame
        U = self.frame.vacuum_frame(V.dtype, V.device)
        T = atao.transfer_matrix(V, U)
        out["transfer_ee"] = float(T[(y - 5.0).abs().argmin(), 0, 0])
        return out
