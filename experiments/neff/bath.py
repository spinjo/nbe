"""Collision operator for the Neff system: a learned neutrino + trained EM-sector equilibrium particles
(electron + photon sharing one temperature DOF), coupled by weak processes. T_EM marches as one more
species (EMParticle): get_collision_step_term(ip=em_ip) returns the eq. 243 source (rho_e - 3 P_e) - Q,
driving log(T_EM/T0) via the standard natgrad solve."""

import contextlib
import math

import torch

from beans.bath import Bath, CollisionStepTerm, CollisionTerm
from beans.kinematics import minkowski_inner
from beans.logger import LOGGER
from beans.quadrature import get_nodes_weights
from experiments.neff import atao
from experiments.neff import mixing as mx

_TINY = torch.finfo(torch.float64).tiny


def _mean(v):
    """Scalar view of a quantity that is a float unconditionally and a per-control-point tensor
    under a conditional march."""
    return float(v.mean()) if torch.is_tensor(v) else float(v)


class NeffBathBase(Bath):
    """Shared Neff machinery: the weak-coupling constants, the EM energy-balance source (eq. 243)
    and the neutrino -> EM energy-flux cache. Subclasses build the collision operator itself."""

    def __init__(
        self,
        me=0.51099895,
        GF=1.1663787e-11,
        gV=-0.040,
        gA=-0.506,
        *args,
        em_coupling=False,
        em_marched=False,
        **kwargs,
    ):
        # the couplings lead the signature, so a caller passing `particles` positionally would
        # silently bind it to `me`; every real call site uses keywords
        assert all(isinstance(v, (int, float)) for v in (me, GF, gV, gA)), (
            "me/GF/gV/gA are floats -- pass particles/mP/mass0 by keyword"
        )
        super().__init__(*args, **kwargs)
        self.me = me
        # (gV, gA) are the electron's EFFECTIVE low-energy NC couplings, gL = (gV+gA)/2, gR = (gV-gA)/2:
        # the literature's g_L = -0.273, g_R = 0.233 (Bennett 2012.02726 Table 1, the PDG radiatively
        # corrected values), NOT the tree-level -1/2 + sin2w / sin2w with sin2w(0) = 0.23871, which
        # overstates the nu_e-e rate by 3.4 %
        self.couplings = {"me": me, "GF": GF, "gV": gV, "gA": gA}
        self.em_coupling = bool(em_coupling)  # nu->EM energy flux Q in the T_EM source
        # the experiment wires the EM species in as ip=em_ip, so get_collision_step_term returns the
        # energy-balance source there
        self.em_marched = bool(em_marched)
        self.em_ip = 0  # the electron / EM species' bath index
        self.em_last = None  # last _em_step_term's source channels; see em_source_channels()
        # each neutrino's per-control-point drho_nu/dlogx for the EM source's Q, handed over by the
        # stepper once per Picard iterate (set_coupling_source)
        self._nu_flux = {}
        self.electron = self.particles[0]  # electron is always bath particle 0
        # the photon is the unique boson (electron/neutrinos are fermions); None without one
        self.photon = next((p for p in self.particles if p.is_boson), None)
        self.process_list = []
        self.process_list_by_particle = {i: [] for i in range(len(self.particles))}
        self._nu_ips = []

    @property
    def flux_keys(self):
        # keys of _nu_flux the EM sink sums: one per neutrino species. coupling_source_ips() is this
        # gated on em_coupling -- the ONLY gate; with coupling off nothing is ever pushed.
        return self._nu_ips

    # --- EM sector source = eq. 243 energy balance ---------------------------------------------------
    # d(rho_EM)/dlogx = (rho_e - 3 P_e) - Q, rho_EM = rho_e + rho_gamma, rho_e - 3 P_e = 2 m_e(x)^2 eta_e
    # (exact); Q = sum_j drho_nu_j/dlogx (0 for Runs A/B, active for Run C).
    def em_moments(self, T, m):
        # (rho_e, P_e, rho_gamma) as floats at scalar comoving T, electron mass m, for the closure
        # telemetry only. IDEAL PART ONLY: _get_equi_moments excludes the finite-T QED EoS correction
        # the marched electron carries at qed_order > 0.
        gp = next(self.electron.net.parameters())
        Tt = torch.tensor([[T]], device=gp.device, dtype=gp.dtype)
        mt = torch.tensor([[m]], device=gp.device, dtype=gp.dtype)
        zero = torch.zeros_like(Tt)
        _, _, rho_e, P_e = self.electron._get_equi_moments(
            temperature=Tt, chemical_potential=zero, mass=mt
        )
        # massless boson: dofs * pi^2/30 * T^4, read off the photon so a non-standard photon_dofs
        # (a massless BSM species folded in) carries through; 0 without a photon in the budget
        dofs_g = float(self.photon.dofs) if self.photon is not None else 0.0
        return float(rho_e), float(P_e), dofs_g * math.pi**2 / 30 * T**4

    def coupling_source_ips(self):
        return tuple(self.flux_keys) if self.em_coupling else ()

    @torch.no_grad()
    def set_coupling_source(self, sources):
        # drho_nu_j/dlogx per control point, by the stepper's exact quadrature of the committed fit
        # change. No MC ratio, so no condition strata: every row carries its OWN m_phi and r, and the
        # sink below resolves both exactly rather than through a prior average.
        self._nu_flux = {ip: q.detach().reshape(-1) for ip, q in sources.items()}

    @contextlib.contextmanager
    def diagnostic_eval(self):
        # the EM source channels are per-Picard-iterate solve state; a telemetry redraw must leave
        # them alone
        saved = self.em_last
        try:
            yield
        finally:
            self.em_last = saved

    @torch.no_grad()
    def get_collision_step_term(self, y1, nsamples, ip=0, accumulate=1, for_training=True):
        if self.em_marched and ip == self.em_ip:  # EM species: return the energy-balance source
            return self._em_step_term(y1)
        return super().get_collision_step_term(
            y1, nsamples, ip=ip, accumulate=accumulate, for_training=for_training
        )

    def _em_step_term(self, y1):
        # source = (rho_e - 3 P_e) - Q, one value per outer slot, both parts NOISE-FREE: the electron
        # moments are exact quadrature and Q is the quadrature of the neutrinos' committed fit change.
        # PER ROW, not row-averaged: under a conditional march every control point carries its own
        # m_phi and hence its own T_EM, and a mean-then-broadcast source is a Jensen error quadratic
        # in the prior width.
        e = self.electron
        src = (e.get_energy_density() - 3.0 * e.get_pressure_density()).detach().reshape(-1)
        Q = 0.0
        for q in self._nu_flux.values():  # empty unless the stepper pushed, i.e. unless em_coupling
            Q = Q + q
        ones = torch.ones_like(y1.reshape(-1))
        step_t = (src if src.shape[0] > 1 else src[0]) * ones - Q * ones
        # the closure telemetry is a scalar per step, so a per-control-point channel enters it as its
        # prior average (_mean). Those books are LINEAR, so they read the prior average of the
        # per-row closures and a leak antisymmetric across the control points cancels inside them;
        # the stepper's `drift_E_spread` is what says how much row structure there was to hide.
        self.em_last = {
            "src_new": float(src.mean()),
            "coupling_source": _mean(Q),
            "coupling_source_by_ip": {k: _mean(self._nu_flux.get(k, 0.0)) for k in self.flux_keys},
        }
        return CollisionStepTerm(step_term=step_t, std=torch.zeros_like(ones), c_over_h=step_t)

    def em_source_channels(self):
        """The last _em_step_term's source channels (src_new / coupling_source / _by_ip), or None
        before the EM species has been stepped. The closure telemetry reads it on COMMITTED steps
        only -- on a held slot it is the rejected attempt's state."""
        return self.em_last


class NeffNoMixing(NeffBathBase):
    def __init__(
        self,
        me=0.51099895,
        GF=1.1663787e-11,
        gV=-0.040,
        gA=-0.506,
        *args,
        processes="self",
        **kwargs,
    ):
        super().__init__(me, GF, gV, gA, *args, **kwargs)
        assert processes in ("none", "self", "elastic", "all"), (
            f"processes={processes} not supported"
        )
        if processes != "none":  # "none" is EM-only (Run A): the base's empty lists stand
            # Two flavour species (PDF Table 1/B.8-B.11): nu_e (idx 1, CC+NC), nu_x=mu+tau (idx 2, NC
            # only); bath layout [e=0, nu_e=1, nu_x=2, photon=3]. Cross-flavour nu_e<->nu_x scattering
            # (B.10/B.11) transfers energy between species; a collision term only evolves its first
            # incoming leg, so it needs a mirrored (1,2)/(2,1) pair.
            kw = {"particles": self.particles, **self.couplings}
            ge1 = gV + gA  # g_{e,1}
            ge2 = gV**2 + gA**2  # g_{e,2}
            C_e = ge2 + 2.0 * (1.0 + ge1)  # C_alpha with delta_{alpha,e}=1  (nu_e)
            C_x = ge2  # C_alpha with delta=0  (nu_mu, nu_tau)
            # Convention: get_amplitude returns |M|^2 summed over every partner/final mode the merged
            # species bundles (e = {e^-, e^+}; nu_e = {nu_e, nubar_e}; nu_x = {nu_mu, nu_tau + bars}).
            # The framework applies no symmetry factors (ordered final legs), so the identical-pair
            # 1/2 rides INSIDE the amplitude and multiplicity stays 1 -- NeffATAO carries that 1/2
            # the other way, in ATAONuSelf's multiplicity, since its kernels are unsummed.
            nue_scat = NeutrinoElectronScattering(
                idxs_in=(1, 0), idxs_out=(1, 0), C_alpha=C_e, delta=1.0, **kw
            )
            nue_ann = NeutrinoElectronAnnihilation(idxs_in=(1, 1), idxs_out=(0, 0), delta=1.0, **kw)
            nux_scat = NeutrinoElectronScattering(
                idxs_in=(2, 0), idxs_out=(2, 0), C_alpha=C_x, delta=0.0, **kw
            )
            nux_ann = NeutrinoElectronAnnihilation(idxs_in=(2, 2), idxs_out=(0, 0), delta=0.0, **kw)
            # nu-nu sector (density-matrix eqs. 206-208 / 225-226, diagonal limit): every channel is
            # 8 G_F^2 (a_s s^2 + a_u u^2), with per-mode weights nu nu -> nu nu = 2 same flavour
            # (= 1/2 |M|^2, identical final pair) / 1 distinct, nu nubar -> nu nubar = 4 same (incl.
            # s/t interference) / 1 distinct, and 1 per final flavour for the flavour-changing
            # annihilation. Summed over each species' bundle:
            #   self (nf flavours):  a_s = 2+(nf-1), a_u = 4+(nf-1)+(nf-1)  ->  (2,4) nu_e, (3,6) nu_x
            #   cross scattering:    (w, w),  w = partner flavours seen (nu_e: {mu,tau}=2; nu_x: {e}=1)
            #   fc-annihilation:     (0, w),  w = final flavours (nu_e -> {mu,tau}: 2; nu_x -> {e}: 1)
            nue_self = NeutrinoSelfInteraction(idxs_in=(1, 1), idxs_out=(1, 1), n_flavours=1, **kw)
            nux_self = NeutrinoSelfInteraction(idxs_in=(2, 2), idxs_out=(2, 2), n_flavours=2, **kw)
            nue_cross = NeutrinoCrossScattering(
                idxs_in=(1, 2), idxs_out=(1, 2), flavour_weight=2.0, **kw
            )
            nux_cross = NeutrinoCrossScattering(
                idxs_in=(2, 1), idxs_out=(2, 1), flavour_weight=1.0, **kw
            )
            nue_fcann = NeutrinoFlavourAnnihilation(
                idxs_in=(1, 1), idxs_out=(2, 2), flavour_weight=2.0, **kw
            )
            nux_fcann = NeutrinoFlavourAnnihilation(
                idxs_in=(2, 2), idxs_out=(1, 1), flavour_weight=1.0, **kw
            )
            # "self" = the nu-nu sector alone, "elastic" adds nu-e scattering, "all" adds annihilation
            procs_e = [nue_self, nue_cross, nue_fcann]
            procs_x = [nux_self, nux_cross, nux_fcann]
            if processes != "self":
                procs_e.append(nue_scat)
                procs_x.append(nux_scat)
            if processes == "all":
                procs_e.append(nue_ann)
                procs_x.append(nux_ann)
            self.process_list = procs_e + procs_x
            self.process_list_by_particle = {0: [], 1: procs_e, 2: procs_x, 3: []}

        # neutrino species = bath indices with a nonempty process list (the EM sink sums their fluxes)
        self._nu_ips = [i for i, v in self.process_list_by_particle.items() if v]
        LOGGER.info(f"Initialized {len(self.process_list)} processes: {self.process_list}")


class NeffCollisionTerm(CollisionTerm):
    def __init__(self, *args, me, GF, gV=-0.040, gA=-0.506, **kwargs):
        super().__init__(*args, **kwargs)
        self.me = me
        self.GF = GF
        # electron weak couplings to the Z (PDF B.8/B.9); flavour-independent, effective values
        self.ge1 = gV + gA  # g_{e,1}
        self.gt1 = gV - gA  # \tilde g_{e,1}

    def _comoving_couplings(self):
        # Collision integral runs in COMOVING momenta (y = a*p_phys, a = x/mass0); every dimensionful
        # coupling must be comoving too -- GF_com = GF (mass0/x)^2, me_com = a*me = x*me/mass0 -- else
        # |M|^2 picks up a spurious power of a.
        e = self.particles[0]  # the bath puts the electron first (NeffBathBase.electron)
        a = math.exp(e.logx) / e.mass0
        return self.GF**2 / a**4, (a * self.me) ** 2  # (GF_com^2, me_com^2)


class NeutrinoElectronScattering(NeffCollisionTerm):
    # nu_alpha e^- -> nu_alpha e^-  PLUS  nu_alpha e^+ -> nu_alpha e^+ (the electron species bundles
    # e^-, e^+ into one f). Legs: p1=nu_in, p2=e_in, p3=nu_out, p4=e_out (nu massless, e mass m_e).
    # Per target: |M|^2 = 8 G_F^2 [gL^2 (s-m^2)^2 + gR^2 (u-m^2)^2 + 2 gL gR m^2 t] with
    # gL = g_{e,1}+2 delta_{a,e}, gR = gt_{e,1}; the e^+ amplitude is the L<->R swap. The target sum
    # symmetrizes gL^2, gR^2 -> (gL^2+gR^2)/2 = C_alpha = g_{e,2} + 2 delta_{a,e}(1+g_{e,1}) on both
    # square terms; the m^2 t cross term is swap-invariant.
    def __init__(self, *, C_alpha, delta, **kwargs):
        super().__init__(**kwargs)
        self.C = C_alpha
        self.delta = delta

    def get_amplitude(self, p):
        p1, p2, p3, _ = p.unbind(dim=-2)
        p1_p2 = minkowski_inner(p1, p2)
        p1_p3 = minkowski_inner(p1, p3)

        gf2, me2 = self._comoving_couplings()
        s = me2 + 2.0 * p1_p2  # (p1+p2)^2, p1 massless, p2^2 = me2
        t = -2.0 * p1_p3  # (p1-p3)^2, both neutrinos massless
        u = 2.0 * me2 - s - t  # on-shell s+t+u = 2 me^2
        gLgR = (self.ge1 + 2.0 * self.delta) * self.gt1
        amplitude = 16.0 * gf2 * (self.C * ((s - me2) ** 2 + (u - me2) ** 2) + 2.0 * gLgR * me2 * t)
        return amplitude, 0.0


class NeutrinoElectronAnnihilation(NeffCollisionTerm):
    # nu nu <-> e^+ e^-  (PDF B.8). Legs as coded: p1,p2=nu (massless), p3,p4=e (mass m_e). CC-split
    # like B.9: c_L = g_{e,1} + 2 delta so nu_e (delta=1) is CC-enhanced, nu_x (delta=0) NC-only;
    # c_R = gt_{e,1} = gV - gA is delta-invariant.
    def __init__(self, *, delta, **kwargs):
        super().__init__(**kwargs)
        self.delta = delta

    def get_amplitude(self, p):
        p1, p2, p3, _ = p.unbind(dim=-2)
        p1_p2 = minkowski_inner(p1, p2)  # nu-nu pair (massless) -> s/2
        p1_p3 = minkowski_inner(p1, p3)  # nu-e

        gf2, me2 = self._comoving_couplings()
        s = 2.0 * p1_p2  # (p1+p2)^2, massless neutrino pair
        t = me2 - 2.0 * p1_p3  # (p1-p3)^2, p1 massless, p3^2 = me2
        u = 2.0 * me2 - s - t  # on-shell s+t+u = 2 me^2
        cL = self.ge1 + 2.0 * self.delta
        cR = self.gt1
        # crossed B.9 master: the s/u swap of the scattering form
        amplitude = (
            8.0 * gf2 * (cL**2 * (u - me2) ** 2 + cR**2 * (t - me2) ** 2 + 2.0 * me2 * cL * cR * s)
        )
        return amplitude, 0.0


class NuNuInteraction(NeffCollisionTerm):
    # Common nu-nu sector kinematics (all legs massless): weight = 8 G_F^2 (a_s s^2 + a_u u^2) with
    # s = (p1+p2)^2, u = (p1-p4)^2 = -(s+t). Subclasses set the mode-summed (a_s, a_u); see the
    # weight table at the wiring site (NeffNoMixing.__init__).
    a_s = 0.0
    a_u = 0.0

    def get_amplitude(self, p):
        p1, p2, p3, _ = p.unbind(dim=-2)
        s = 2.0 * minkowski_inner(p1, p2)  # (p1+p2)^2, massless pair
        t = -2.0 * minkowski_inner(p1, p3)  # (p1-p3)^2, both massless

        gf2, _ = self._comoving_couplings()  # massless: only the GF rescale
        amplitude = 8.0 * gf2 * (self.a_s * s**2 + self.a_u * (s + t) ** 2)
        return amplitude, 0.0


class NeutrinoSelfInteraction(NuNuInteraction):
    # every channel internal to one merged nf-flavour species. Energy-conserving within the species;
    # sets the re-thermalization rate (spectral distortion / Pauli-blocking).
    def __init__(self, *, n_flavours, **kwargs):
        super().__init__(**kwargs)
        self.a_s = float(n_flavours + 1)
        self.a_u = 2.0 * float(n_flavours + 1)


class NeutrinoCrossScattering(NuNuInteraction):
    # elastic nu_alpha nu_beta / nu_alpha nubar_beta scattering across the species split; the mirrored
    # (1,2)/(2,1) pair balances the e<->x energy transfer.
    def __init__(self, *, flavour_weight, **kwargs):
        super().__init__(**kwargs)
        self.a_s = self.a_u = float(flavour_weight)


class NeutrinoFlavourAnnihilation(NuNuInteraction):
    # flavour-changing nu_alpha nubar_alpha -> nu_beta nubar_beta across the species split; the
    # mirrored (1,1)->(2,2)/(2,2)->(1,1) pair moves number+energy between the nu species (sector
    # totals conserved).
    def __init__(self, *, flavour_weight, **kwargs):
        super().__init__(**kwargs)
        self.a_u = float(flavour_weight)


class NeffATAO(NeffBathBase):
    """ATAO-(V,0) bath: the three eigen-occupations of H_eff as ordinary marched species.

    Layout ``[e=0, nu_1=1, nu_2=2, nu_3=3, photon=4]`` at dofs=2 each, species i = the i-th
    eigenvalue of H_eff in ASCENDING order (see experiments/neff/atao.py). Each species runs the
    standard per-species entry point on its own outer draw; the matrix kernels evaluate the full
    F = V diag(f) V^H at every leg and the observed species' rate is the projection onto its own
    eigenvector.

    Nothing is overridden below `NeffBathBase`: the net term and the Patankar rate are scalars, so
    the base step term, the pins and the exact EM-flux identity apply unchanged -- which is why
    `em_coupling` and conditional marches, both refused by the V8 flavour-basis closure, need no
    special case here.
    """

    def __init__(
        self,
        me=0.51099895,
        GF=1.1663787e-11,
        gV=-0.040,
        gA=-0.506,
        *args,
        processes="all",
        m_W=mx.M_W,
        m_Z=mx.M_Z,
        dm2_21=mx.DM2_21,
        inverted_ordering=False,
        dm2_3l_no=mx.DM2_3L_NO,
        dm2_3l_io=mx.DM2_3L_IO,
        sin2_th12=mx.SIN2_TH12,
        sin2_th13=mx.SIN2_TH13,
        sin2_th23=mx.SIN2_TH23,
        coupling_scheme="ht_me",
        coupling_shift=0.0,
        self_potential=True,
        self_potential_num_quad=48,
        self_potential_floor=1e-6,
        **kwargs,
    ):
        super().__init__(me, GF, gV, gA, *args, **kwargs)
        assert processes in ("self", "elastic", "all"), f"processes={processes} not supported"
        # the neutrinos are the particles between the electron and the photon
        nu_ips = list(range(1, len(self.particles) - 1))
        assert len(nu_ips) == atao.N_FLAVOURS, (
            f"ATAO marches {atao.N_FLAVOURS} eigenstates, so bath indices {nu_ips} must be "
            f"{atao.N_FLAVOURS} neutrino species"
        )
        dm2_31 = mx.dm2_31(
            inverted_ordering, dm2_21=dm2_21, dm2_3l_no=dm2_3l_no, dm2_3l_io=dm2_3l_io
        )
        self.osc = mx.Couplings(
            GF,
            m_W=m_W,
            m_Z=m_Z,
            dm2_21=dm2_21,
            dm2_31=dm2_31,
            sin2_th12=sin2_th12,
            sin2_th13=sin2_th13,
            sin2_th23=sin2_th23,
        )
        # `gv_ga` is the flavour-blind scalar pair; every other key is a row of
        # mx.COUPLING_SCHEMES, flavour-diagonal
        self.weak = (
            mx.WeakCouplings.from_gv_ga(gV, gA)
            if coupling_scheme == "gv_ga"
            else mx.WeakCouplings.from_scheme(coupling_scheme, shift=coupling_shift)
        )
        self.frame = atao.MatterFrame(
            self.electron,
            self.osc,
            rho_nu_fn=(self._rho_nu if self_potential else None),
            rho_nu_floor=self_potential_floor,
        )
        self.state = atao.ATAOState([self.particles[i] for i in nu_ips], self.frame)
        # Gauss-Laguerre in y for the self-potential's f y^3 average; the rule only has to weight
        # the projector (see ATAOState.energy_matrix), so it is nowhere near the moment quadrature
        self._sp_num_quad = int(self_potential_num_quad)
        self._sp_rule = None  # (nodes, weights), built on the first call at the live device

        kw = {"particles": self.particles, "state": self.state, "me": me, "GF": GF}
        kw["weak"] = self.weak
        em = self.em_ip
        self.process_list = []
        self.process_list_by_particle = {i: [] for i in range(len(self.particles))}
        for i, nu in enumerate(nu_ips):  # every free nu leg samples the OBSERVED species' law
            procs = [
                atao.ATAONuSelf(
                    idxs_in=(nu, nu), idxs_out=(nu, nu), multiplicity=0.5, species=i, **kw
                ),
                atao.ATAONuPair(idxs_in=(nu, nu), idxs_out=(nu, nu), species=i, **kw),
            ]
            if processes in ("elastic", "all"):
                procs.append(
                    atao.ATAONuElectron(idxs_in=(nu, em), idxs_out=(nu, em), species=i, **kw)
                )
            if processes == "all":
                procs.append(
                    atao.ATAONuAnnihilation(idxs_in=(nu, nu), idxs_out=(em, em), species=i, **kw)
                )
            self.process_list += procs
            self.process_list_by_particle[nu] = procs
        self._nu_ips = nu_ips
        self._prev_frame = None  # (logx, V) of the last diagnostics call: the frame-rate meter
        self._alarmed = set()
        LOGGER.info(
            f"Initialized ATAO: {len(self.process_list)} processes on {len(nu_ips)} eigenstates, "
            f"angles {self.osc.angles}, {'inverted' if inverted_ordering else 'normal'} ordering, "
            f"dm2 ({dm2_21:.3g}, {dm2_31:.3g}), "
            f"couplings {coupling_scheme}{f'{coupling_shift:+g} sigma' if coupling_shift else ''} "
            f"{self.weak}, self-potential {'on' if self_potential else 'off'}"
        )

    # --- the nu self-potential (B21 eq. 2.4) -------------------------------------------------------

    @torch.no_grad()
    def _rho_nu(self):
        """(B, 3, 3) the neutrino energy-density matrix H_eff's self-term reads.

        Called only from `MatterFrame.refresh_rho_nu`, against the frame the previous value built.
        """
        nu = self.state.particles[0]
        if self._sp_rule is None:
            nodes, weights = get_nodes_weights(self._sp_num_quad, dtype=torch.float64)
            device = nu.get_energy_density().device
            self._sp_rule = (
                nodes.to(device=device),
                (weights * nodes.exp() * nodes**3).to(device=device),
            )
        nodes, weights = self._sp_rule
        cond = nu.condition
        # the neutrinos' prepared batch is the outer sample count, not a control-point grid, so
        # the quadrature is laid out over it and then collapsed: with no condition axes every row
        # is the same control point, and a single row broadcasts against the other grids the frame
        # is evaluated on
        y = nodes.to(dtype=cond.dtype).unsqueeze(0).expand(cond.shape[0], -1)
        m = self.state.energy_matrix(y, weights.to(dtype=y.dtype))
        return m[:1] if cond.shape[1] == 0 else m

    def on_iterate(self):
        self.frame.refresh_rho_nu()

    # --- telemetry: the two ratios ATAO rests on, measured on the solution --------------------------

    @torch.no_grad()
    def atao_diagnostics(self, y: torch.Tensor):
        """Per-step meters, no MC draw: ATAO's two small parameters plus the flavour read-outs.
        `y` follows the ordinary particle broadcasting rule (the prepared batch must be 1 or
        len(y)), like every other telemetry grid."""
        y = y.reshape(-1)
        lam, V = self.frame.frame(y)
        # row 0's Hubble stands for the batch: these are scalar meters, not the physics path
        hubble = float(self.get_hubble().reshape(-1)[0])
        omega = (lam.unsqueeze(-1) - lam.unsqueeze(-2)).abs() / hubble  # omega_ij in dlnx units
        gap = (lam[..., 1:] - lam[..., :-1]).abs().amin(dim=-1) / hubble
        # both dropped terms of ATAO -- [U_m^H dU_m, rho_m] (FPV 3.5) and the off-diagonal rho_m
        # (3.6) -- vanish IDENTICALLY on a degenerate state, for any frame whatsoever. So a slow
        # frame only threatens the scheme once the three occupations have separated, which is what
        # gates the alarm: at x0 (T ~ 50 MeV) omega/H < 1 for the top-y modes AND Gamma/omega ~ 1e3
        # holds f_1 = f_2 = f_3, so the premise is not thin there, it is empty.
        # PER PAIR, and NUMBER-WEIGHTED: a raw max of (f_max - f_min)/f_mean reads the pretrain
        # noise in the exponential tail, where there are no neutrinos -- a null arm whose frame is
        # the identity to machine precision reads 2.9 on that meter.
        f = self.state.occupancies(y)
        w = y**3
        norm = (w * f.mean(dim=-1)).sum().clamp(min=self.tiny)
        split = w[:, None, None] * (f.unsqueeze(-1) - f.unsqueeze(-2)).abs()  # (N, 3, 3)
        off = 1.0 - torch.eye(atao.N_FLAVOURS, dtype=f.dtype, device=f.device)
        # the share of the neutrino number carried by pair (i, j), over how many e-folds that pair
        # takes to oscillate: small either because the pair is degenerate or because its frame is
        # fast. The threshold is provisional, not calibrated against the measured imprint.
        risk = (split / omega.clamp(min=self.tiny)).sum(dim=0) / norm * off
        out = {
            "gap_over_H": float(gap.min()),
            "f_split": float((split.sum(dim=0) / norm * off).max()),
            "atao_risk": float(risk.max()),
            # ||traceless rho_nu||_F / Tr rho_nu: the share of the self-potential that acts at
            # all. Below `self_potential_floor` the frame reads it as zero.
            "rho_nu_split": self.frame.rho_nu_split,
        }
        self._alarm(
            "atao_risk",
            out["atao_risk"] > 1e-2,
            f"{out['atao_risk']:.2g} of the neutrino number sits on an eigenstate pair that needs "
            f"more than an e-fold to oscillate (min gap/H = {out['gap_over_H']:.3g}, split "
            f"{out['f_split']:.2g}): the averaged-oscillation premise is thin",
        )
        # |Omega_ij|/|omega_ij| -- the adiabaticity condition, by finite difference of the frame
        # between telemetry calls. eigh fixes column signs only up to a flip, so align first.
        logx = float(self.electron.logx)
        prev = self._prev_frame
        if prev is not None and prev[1].shape == V.shape and logx > prev[0]:
            sign = (prev[1] * V).sum(dim=-2, keepdim=True).sign()
            dV = (torch.where(sign == 0, V, sign * V) - prev[1]) / (logx - prev[0])
            frame_rate = (V.mH @ dV).abs()
            eye = torch.eye(atao.N_FLAVOURS, dtype=V.dtype, device=V.device)
            out["frame_rate_over_gap"] = float(
                (frame_rate / omega.clamp(min=self.tiny) * (1.0 - eye)).max()
            )
        self._prev_frame = (logx, V)
        # flavour read-outs: F_aa = sum_i |V_ai|^2 f_i, in comoving energy-density units. Basis
        # artefacts once collisions die (FPV §4.4) -- the marched f_i are the physics.
        # sort for the trapezoid only: y may be an unsorted draw, and under the B == len(y)
        # broadcast rule its ROW order is what the occupancies were evaluated at
        ys, order = y.sort()
        fl = self.state.flavour_occupancies(y)[order]
        rho = torch.trapezoid(ys[:, None] ** 3 * fl, ys, dim=0)
        out.update({f"rho_nu_{a}": float(v) for a, v in zip(mx.FLAVOURS, rho, strict=True)})
        # T(e->e) at y = 5, the FPV Fig. 5 curve: |U_e1|^2 = 0.677 while matter dominates (the
        # e-like state IS an eigenstate then), sum_i |U_ei|^4 = 0.55 once the frame is the vacuum one
        U = self.frame.vacuum_frame(dtype=V.dtype, device=V.device)
        out["transfer_ee"] = float((V.square() @ U.square().mT)[(y - 5.0).abs().argmin(), 0, 0])
        return out

    def _alarm(self, key, fired, message):
        # one warning per meter per run: these fire on a REGIME, so they would repeat every step
        if fired and key not in self._alarmed:
            self._alarmed.add(key)
            LOGGER.warning(f"ATAO: {message}")
