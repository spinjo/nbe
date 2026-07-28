"""Collision operator for the Neff system: a learned neutrino + trained EM-sector equilibrium particles
(electron + photon sharing one temperature DOF), coupled by weak processes. T_EM marches as one more
species (EMParticle): get_collision_step_term(ip=_em_ip) returns the eq. 243 source (rho_e - 3 P_e) - Q,
driving log(T_EM/T0) via the standard natgrad solve. The photon is a real bath particle;
EMParticle.get_energy_density stays electron-only to avoid double counting."""

import contextlib
import math

import torch

from beans.bath import Bath, CollisionStepTerm, CollisionTerm
from beans.kinematics import minkowski_inner
from beans.particle import G_MEASURE_POWERS
from experiments.logger import LOGGER


class NeffNoMixing(Bath):
    def __init__(
        self,
        me=0.5110,
        GF=1.1664e-11,
        sin2w=0.231,
        *args,
        processes="self",
        em_coupling=False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        assert processes in ["none", "self", "elastic", "all"], (
            f"processes={processes} not supported"
        )
        self.processes = processes
        self.me = me
        self.couplings = {"me": me, "GF": GF, "sin2w": sin2w}
        self.em_coupling = bool(
            em_coupling
        )  # include the nu->EM energy flux Q in the T_EM source (Run C)
        # em_marched: EM species wired in as ip=_em_ip (set by the experiment). _nu_flux caches each
        # neutrino's drho_nu/dlogx (+SE) per Picard iterate for the EM source's Q: the COMMITTED flux
        # once the stepper hands it back, the live one until then. _nu_flux_raw keeps the live value.
        self.em_marched = False
        self._em_ip = 0  # the electron / EM species' bath index
        self._nu_flux = {}
        self._nu_flux_raw = {}
        self.electron = self.particles[0]  # electron is always bath particle 0
        # the photon is the unique boson (electron/neutrino are fermions); None in configs without one
        self.photon = next((p for p in self.particles if p.is_boson), None)

        if processes == "none":  # EM-only (Run A): no collisions at all
            self.process_list = []
            self.process_list_by_particle = {i: [] for i in range(len(self.particles))}
        else:
            # Two flavour species (PDF Table 1/B.8-B.11): nu_e (idx 1, CC+NC), nu_x=mu+tau (idx 2, NC
            # only); bath layout [e=0, nu_e=1, nu_x=2, photon=3]. Cross-flavour nu_e<->nu_x scattering
            # (B.10/B.11) transfers energy between species; a collision term only evolves its first
            # incoming leg, so it needs a mirrored (1,2)/(2,1) pair.
            kwargs = {"particles": self.particles, **self.couplings}
            gV = -0.5 + 2.0 * sin2w
            gA = -0.5
            ge1 = gV + gA  # g_{e,1}
            ge2 = gV**2 + gA**2  # g_{e,2}
            C_e = ge2 + 2.0 * (1.0 + ge1)  # C_alpha with delta_{alpha,e}=1  (nu_e)
            C_x = ge2  # C_alpha with delta=0  (nu_mu, nu_tau)
            # Convention: get_amplitude returns the full COLLISION-TERM weight for the observed leg --
            # the physical |M|^2 summed over every partner/final mode the merged species bundles
            # (e = {e^-, e^+}; nu_e = {nu_e, nubar_e}; nu_x = {nu_mu, nu_tau + bars}), including the
            # 1/2 for identical final-state pairs. The framework applies no symmetry factors (ordered
            # final legs), and multiplicity stays 1 everywhere.
            nue_scat = NeutrinoElectronScattering(
                idxs_in=(1, 0), idxs_out=(1, 0), C_alpha=C_e, delta=1.0, **kwargs
            )
            nue_ann = NeutrinoElectronAnnihilation(
                idxs_in=(1, 1), idxs_out=(0, 0), delta=1.0, **kwargs
            )
            nux_scat = NeutrinoElectronScattering(
                idxs_in=(2, 0), idxs_out=(2, 0), C_alpha=C_x, delta=0.0, **kwargs
            )
            nux_ann = NeutrinoElectronAnnihilation(
                idxs_in=(2, 2), idxs_out=(0, 0), delta=0.0, **kwargs
            )
            # nu-nu sector (density-matrix eqs. 206-208 / 225-226, diagonal limit): every channel is
            # 8 G_F^2 (a_s s^2 + a_u u^2). Per-mode weights in these units:
            #   nu nu -> nu nu          same flavour 2 (= 1/2 |M|^2, identical final pair), distinct 1
            #   nu nubar -> nu nubar    same flavour 4 (incl. s/t interference), distinct 1
            #   nu nubar -> nu' nubar'  (flavour-changing annihilation) 1 per final flavour
            # Mode sums over each species' bundle:
            #   self (nf flavours):  a_s = 2+(nf-1), a_u = 4+(nf-1)+(nf-1)  ->  (2,4) nu_e, (3,6) nu_x
            #   cross scattering:    (w, w),  w = partner flavours seen (nu_e: {mu,tau}=2; nu_x: {e}=1)
            #   fc-annihilation:     (0, w),  w = final flavours (mirrored (1,1)->(2,2) / (2,2)->(1,1))
            nue_self = NeutrinoSelfInteraction(
                idxs_in=(1, 1), idxs_out=(1, 1), n_flavours=1, **kwargs
            )
            nux_self = NeutrinoSelfInteraction(
                idxs_in=(2, 2), idxs_out=(2, 2), n_flavours=2, **kwargs
            )
            nue_cross = NeutrinoCrossScattering(
                idxs_in=(1, 2), idxs_out=(1, 2), flavour_weight=2.0, **kwargs
            )
            nux_cross = NeutrinoCrossScattering(
                idxs_in=(2, 1), idxs_out=(2, 1), flavour_weight=1.0, **kwargs
            )
            nue_fcann = NeutrinoFlavourAnnihilation(
                idxs_in=(1, 1), idxs_out=(2, 2), flavour_weight=2.0, **kwargs
            )
            nux_fcann = NeutrinoFlavourAnnihilation(
                idxs_in=(2, 2), idxs_out=(1, 1), flavour_weight=1.0, **kwargs
            )
            procs_e = [nue_self, nue_cross, nue_fcann]
            procs_x = [nux_self, nux_cross, nux_fcann]
            if processes in ["elastic", "all"]:
                procs_e += [nue_scat]
                procs_x += [nux_scat]
            if processes == "all":
                procs_e += [nue_ann]
                procs_x += [nux_ann]
            self.process_list = procs_e + procs_x
            self.process_list_by_particle = {0: [], 1: procs_e, 2: procs_x, 3: []}

        # neutrino species = bath indices with a nonempty process list (the EM sink sums their fluxes)
        self._nu_ips = [i for i, v in self.process_list_by_particle.items() if v]
        LOGGER.info(f"Initialized {len(self.process_list)} processes: {self.process_list}")

    # --- EM sector source = eq. 243 energy balance ---------------------------------------------------
    # d(rho_EM)/dlogx = (rho_e - 3 P_e) - Q, rho_EM = rho_e + rho_gamma, rho_e - 3 P_e = 2 m_e(x)^2 eta_e
    # (exact); Q = sum_j drho_nu_j/dlogx (0 for Runs A/B, active for Run C).
    def _em_moments(self, T, m):
        # (rho_e, P_e, rho_gamma) as floats at scalar comoving T, electron mass m; used by the closure
        # telemetry / analytic reference only (the marched source reads live moments below).
        # IDEAL PART ONLY: this calls _get_equi_moments directly, so it excludes any finite-T QED EoS
        # correction the marched electron carries (model.background.qed_order > 0).
        gp = self.electron.net.generator_params
        Tt = torch.tensor([[T]], device=gp.device, dtype=gp.dtype)
        mt = torch.tensor([[m]], device=gp.device, dtype=gp.dtype)
        zero = torch.zeros_like(Tt)
        _, _, rho_e, P_e, _ = self.electron._get_equi_moments(
            temperature=Tt, chemical_potential=zero, mass=mt
        )
        rho_gamma = math.pi**2 / 15 * T**4
        return float(rho_e), float(P_e), rho_gamma

    @staticmethod
    def _ratio_flux(h, num_per, den_per):
        # F = sum(h num)/sum(h den) with a linearized ratio-estimator SE (mirror of stepper._ratio_flux)
        u = h * num_per
        v = h * den_per
        den = v.sum()
        if den.abs() < 1e-300:
            return 0.0, 0.0
        F = u.sum() / den
        se = (u - F * v).pow(2).sum().sqrt() / den.abs()
        return float(F), float(se)

    def _resolve_measure(self, p):
        # the OUTER measure is the particle's own g_measure (matches the stepper's _draw_outer)
        return p.g_measure

    def _nu_flux_of(self, ip, y, step):
        # neutrino energy flow drho_nu/dlogx (+ SE) from the SAME outer samples / step term the neutrino
        # fit consumes, so the energy the EM sink removes equals what the neutrino absorbs (per step,
        # same MC realization): flux_E = sum(E step/q)/sum(E g/q); drho_nu/dlogx = flux_E * rho_nu.
        p = self.particles[ip]
        y = y.reshape(-1)
        E = p.get_energy(y).reshape(-1)
        # q must match the resolved outer measure (density the OUTER y were drawn from), else the ratio
        # picks up a spurious factor of E (get_log_prob is q propto y^2 f/E; under a tilt, q_power propto
        # y^2 E^(power-1) f = outer_log_prob). Resolved from the particle's own g_measure.
        power = G_MEASURE_POWERS[self._resolve_measure(p)]
        q = (
            (p.get_log_prob(y) if power == 0 else p.outer_log_prob(y, power=power))
            .reshape(-1)
            .exp()
        )
        g = y**2 * p.get_f(y).reshape(-1)  # live y^2*f, NUMBER units (the IS integrand for rho)
        # step is in the particle's NATIVE g_measure units (y^2*E^(power-1)*C/H); boundary-convert to
        # number units (power=1 fast path: no-op) before pairing it with the number-units g above,
        # per the pin/telemetry convention in ode/stepper.py.
        step = step.reshape(-1)
        if power != 1:
            step = step * E.clamp(min=p.tiny) ** (1 - power)
        flux_E, se_frac = self._ratio_flux(E, step / q, g / q)
        rho_nu = float(p.get_energy_density().mean())
        return flux_E * rho_nu, se_frac * abs(rho_nu)

    def set_committed_step_term(self, ip, y, step_term):
        # s_eff replaces the live term in Q: the sink removes exactly what the fit absorbs.
        if self.em_coupling and ip in self._nu_ips:
            self._nu_flux[ip] = self._nu_flux_of(ip, y, step_term)

    @contextlib.contextmanager
    def diagnostic_eval(self):
        # the flux cache is per-Picard-iterate solve state; a telemetry redraw must leave it alone
        saved = (dict(self._nu_flux), dict(self._nu_flux_raw))
        try:
            yield
        finally:
            self._nu_flux, self._nu_flux_raw = saved

    def get_collision_step_term(self, y1, nsamples, ip=0, accumulate=1):
        if self.em_marched and ip == self._em_ip:  # EM species: return the energy-balance source
            return self._em_step_term(y1)
        term = super().get_collision_step_term(y1, nsamples, ip=ip, accumulate=accumulate)
        if self.em_coupling and ip in self._nu_ips:  # cache this species' flux for the EM sink
            self._nu_flux[ip] = self._nu_flux_raw[ip] = self._nu_flux_of(ip, y1, term.step_term)
        return term

    def _em_step_term(self, y1):
        # source = (rho_e - 3 P_e) - Q, a per-outer-slot scalar broadcast to y1's Ns dummy nodes; std
        # from the MC part (Q) only -- the analytic (rho_e - 3 P_e) contributes zero variance.
        e = self.electron
        src = float(e.get_energy_density().mean()) - 3.0 * float(e.get_pressure_density().mean())
        Q, Q_raw, var = 0.0, 0.0, 0.0
        if self.em_coupling:
            for ip in self._nu_ips:
                q_j, se_j = self._nu_flux.get(ip, (0.0, 0.0))
                Q += q_j
                var += se_j * se_j
                Q_raw += self._nu_flux_raw.get(ip, (0.0, 0.0))[0]
        ones = y1.reshape(-1).new_ones(y1.reshape(-1).shape[0])
        step_t = float(src - Q) * ones
        std_t = math.sqrt(var) * ones
        # stash the source channels for the closure telemetry (em_closure debug; read on committed steps
        # only, where the last _em_step_term call is the accepted iterate).
        self._em_last = {"src_new": src, "coupling_source": Q, "coupling_source_raw": Q_raw}
        return CollisionStepTerm(step_term=step_t, std=std_t, c_over_h=step_t)


class NeffCollisionTerm(CollisionTerm):
    def __init__(self, *args, me, GF, sin2w=0.231, **kwargs):
        super().__init__(*args, **kwargs)
        self.me = me
        self.GF = GF
        # electron weak couplings to the Z (PDF B.8/B.9); flavour-independent
        gV = -0.5 + 2.0 * sin2w
        gA = -0.5
        self.gA = gA
        self.ge1 = gV + gA  # g_{e,1}
        self.gt1 = gV - gA  # \tilde g_{e,1}

    def _comoving_couplings(self):
        # Collision integral runs in COMOVING momenta (y = a*p_phys, a = x/mass0); every dimensionful
        # coupling must be comoving too -- GF_com = GF (mass0/x)^2, me_com = a*me = x*me/mass0 -- else
        # |M|^2 picks up a spurious power of a.
        e = self.particles[0]  # electron is always bath particle 0
        a = math.exp(e._logx) / e.mass0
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
    # all channels internal to one merged nf-flavour species: same/distinct-flavour nu nu (incl. the
    # identical-final-pair 1/2), same/distinct-flavour nu nubar (incl. s/t interference), and the
    # within-species flavour-changing annihilation. Energy-conserving within the species; sets the
    # re-thermalization rate (spectral distortion / Pauli-blocking).
    def __init__(self, *, n_flavours, **kwargs):
        super().__init__(**kwargs)
        self.n_flavours = int(n_flavours)
        self.a_s = float(n_flavours + 1)
        self.a_u = 2.0 * float(n_flavours + 1)


class NeutrinoCrossScattering(NuNuInteraction):
    # elastic nu_alpha nu_beta / nu_alpha nubar_beta scattering across the species split, alpha != beta:
    # (a_s, a_u) = (w, w). flavour_weight w = number of partner flavours the observed leg sees (2 for
    # nu_e's {mu,tau}; 1 for nu_x's {e}); the mirrored (1,2)/(2,1) pair balances e<->x energy transfer.
    def __init__(self, *, flavour_weight, **kwargs):
        super().__init__(**kwargs)
        self.flavour_weight = flavour_weight
        self.a_s = self.a_u = float(flavour_weight)


class NeutrinoFlavourAnnihilation(NuNuInteraction):
    # flavour-changing nu_alpha nubar_alpha -> nu_beta nubar_beta across the species split, beta !=
    # alpha: (a_s, a_u) = (0, w). flavour_weight w = number of final flavours (nu_e -> {mu,tau}: 2;
    # nu_x -> {e}: 1); the mirrored (1,1)->(2,2)/(2,2)->(1,1) pair moves number+energy between the
    # nu species (sector totals conserved).
    def __init__(self, *, flavour_weight, **kwargs):
        super().__init__(**kwargs)
        self.flavour_weight = flavour_weight
        self.a_u = float(flavour_weight)
