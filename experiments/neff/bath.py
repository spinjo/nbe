"""Collision operator for the Neff system: a learned neutrino + trained EM-sector equilibrium particles
(electron + photon sharing one temperature DOF), coupled by weak processes. T_EM marches as one more
species (EMParticle): get_collision_step_term(ip=em_ip) returns the eq. 243 source (rho_e - 3 P_e) - Q,
driving log(T_EM/T0) via the standard natgrad solve. The photon is a real bath particle, so
EMParticle.get_energy_density carries the electron (plus any QED/BSM addition), never the photon."""

import contextlib
import math

import torch

from beans.bath import Bath, CollisionStepTerm, CollisionTerm
from beans.estimators import ratio_flux
from beans.kinematics import minkowski_inner
from beans.logger import LOGGER
from beans.particle import G_MEASURE_POWERS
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
        sin2w=0.23871,
        *args,
        em_coupling=False,
        em_marched=False,
        **kwargs,
    ):
        # the three couplings lead the signature, so a caller passing `particles` positionally would
        # silently bind it to `me`; every real call site uses keywords
        assert all(isinstance(v, (int, float)) for v in (me, GF, sin2w)), (
            "me/GF/sin2w are floats -- pass particles/mP/mass0 by keyword"
        )
        super().__init__(*args, **kwargs)
        self.me = me
        self.couplings = {"me": me, "GF": GF, "sin2w": sin2w}
        self.em_coupling = bool(
            em_coupling
        )  # include the nu->EM energy flux Q in the T_EM source (Run C)
        # em_marched: the experiment wires the EM species in as ip=em_ip, so get_collision_step_term
        # returns the energy-balance source there. _nu_flux caches each neutrino's drho_nu/dlogx (+SE)
        # per Picard iterate for the EM source's Q: the COMMITTED flux once the stepper hands it back,
        # the live one until then. _nu_flux_raw keeps the live value.
        self.em_marched = bool(em_marched)
        self.em_ip = 0  # the electron / EM species' bath index
        self.em_last = None  # last _em_step_term's source channels; see em_source_channels()
        self._nu_flux = {}
        self._nu_flux_raw = {}
        self.flux_min_rows = (
            4  # rows per rho stratum below which the per-point ratio is warned about
        )
        self._flux_rows_warned = False
        self.electron = self.particles[0]  # electron is always bath particle 0
        # the photon is the unique boson carrying real energy (electron/neutrinos are fermions; a
        # signed flavour component is is_boson but opts out of the energy budget). None without one.
        self.photon = next(
            (p for p in self.particles if p.is_boson and p.in_energy_budget),
            None,
        )
        self.process_list = []
        self.process_list_by_particle = {i: [] for i in range(len(self.particles))}
        self._nu_ips = []

    @property
    def flux_keys(self):
        # keys of _nu_flux the EM sink sums: one per neutrino species. Under mixing the oscillation
        # source is excluded from each species' flux before it lands here -- it moves zero NET
        # neutrino energy analytically, so summing the collision parts is exact.
        return self._nu_ips

    # --- EM sector source = eq. 243 energy balance ---------------------------------------------------
    # d(rho_EM)/dlogx = (rho_e - 3 P_e) - Q, rho_EM = rho_e + rho_gamma, rho_e - 3 P_e = 2 m_e(x)^2 eta_e
    # (exact); Q = sum_j drho_nu_j/dlogx (0 for Runs A/B, active for Run C).
    def em_moments(self, T, m):
        # (rho_e, P_e, rho_gamma) as floats at scalar comoving T, electron mass m; used by the closure
        # telemetry / analytic reference only (the marched source reads live moments below).
        # IDEAL PART ONLY: this calls _get_equi_moments directly, so it excludes any finite-T QED EoS
        # correction the marched electron carries (model.background.qed_order > 0).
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

    @staticmethod
    def _ratio_flux(h, num_per, den_per, groups=None):
        # `groups` (inverse indices, n_groups) generalizes beans.estimators.ratio_flux's single
        # ratio to one INDEPENDENT scalar ratio per control point: unbiased per point (the scalar
        # estimator validated on unconditional runs), no basis, no truncation. A global polynomial
        # projection in rho was measured biased -- the flux's Legendre spectrum decays too slowly
        # across the annihilation front for any usable order. None -> the shared scalar estimator.
        if groups is None:
            return ratio_flux(h, num_per, den_per)
        inv, n_groups = groups
        u = h * num_per
        v = h * den_per
        den = v.sum()
        if den.abs() < _TINY:
            return 0.0, 0.0
        us = u.new_zeros(n_groups).index_add_(0, inv, u)
        vs = v.new_zeros(n_groups).index_add_(0, inv, v)
        Fg = torch.where(vs.abs() > _TINY, us / vs, us.new_zeros(()))
        F = Fg[inv].detach()  # a cached flux must never pin the previous iterate's autograd graph
        # This SE is a WITHIN-stratum spread, so it carries no information about a stratum of one:
        # (u - F v) vanishes identically there (the ratio interpolates its single point), and the
        # flux reads perfectly precise exactly where it is least trustworthy. It feeds the step
        # term's std, so it must stay finite -- _flux_groups warns on thin strata instead. Bessel:
        # n/(n-1) per row, inert at n=1 and a 5% correction by n=10.
        rows = torch.bincount(inv, minlength=n_groups).to(v.dtype)[inv]
        resid = ((u - F * v).pow(2) * rows / (rows - 1.0).clamp(min=1.0)).sum()
        return F, float(resid.sqrt() / den.abs())

    def _flux_groups(self, p):
        """(inverse indices, n_groups) of the outer batch's rho strata -- rows sharing a control
        point EXACTLY, on every rho column -- or None when the flux is the plain scalar ratio
        (unconditional march).

        The flux is a ratio of two y-integrals at fixed rho, so a stratum needs several rows to
        average the y direction over. A continuous prior gives one row per stratum, which estimates
        the ratio of the integrands rather than the ratio of the integrals; `flux_min_rows` warns
        once when that is what the run is doing."""
        rho = p.rho
        if rho is None or rho.shape[-1] == 0:
            return None
        vals, inv = torch.unique(rho, dim=0, return_inverse=True)
        n_groups = vals.shape[0]
        if n_groups == 1:
            return None
        rows = rho.shape[0] / n_groups
        if rows < self.flux_min_rows and not self._flux_rows_warned:
            self._flux_rows_warned = True
            LOGGER.warning(
                f"nu->EM flux: {n_groups} control points in a batch of {rho.shape[0]} "
                f"({rows:.1f} rows each). The per-point ratio averages the y integral over that "
                f"many samples; below {self.flux_min_rows} it is a ratio of integrands, not of "
                "integrals. Set model.bsm.mass_support to stratify, or raise training.batchsize."
            )
        return inv.reshape(-1), n_groups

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
            step = step * E.clamp(min=self.eps) ** (1 - power)
        groups = self._flux_groups(p)
        flux_E, se_frac = self._ratio_flux(E, step / q, g / q, groups)
        if groups is None:
            rho_nu = float(p.get_energy_density().mean())
            return flux_E * rho_nu, se_frac * abs(rho_nu)
        # conditional: both factors are per control point (each row has its own m_phi -> its own
        # T_EM, hence its own flux and its own rho_nu)
        rho_nu = p.get_energy_density().detach().reshape(-1)
        return flux_E * rho_nu, se_frac * float(rho_nu.abs().mean())

    @torch.no_grad()
    def set_committed_step_term(self, ip, y, step_term):
        # s_eff replaces the live term in Q: the sink removes exactly what the fit absorbs.
        if self.em_coupling and ip in self._nu_ips:
            self._nu_flux[ip] = self._nu_flux_of(ip, y, step_term)

    @contextlib.contextmanager
    def diagnostic_eval(self):
        # flux cache and EM source channels are per-Picard-iterate solve state; a telemetry redraw
        # must leave them alone
        saved = (dict(self._nu_flux), dict(self._nu_flux_raw), self.em_last)
        try:
            yield
        finally:
            self._nu_flux, self._nu_flux_raw, self.em_last = saved

    @torch.no_grad()
    def get_collision_step_term(self, y1, nsamples, ip=0, accumulate=1, for_training=True):
        if self.em_marched and ip == self.em_ip:  # EM species: return the energy-balance source
            return self._em_step_term(y1)
        term = super().get_collision_step_term(
            y1, nsamples, ip=ip, accumulate=accumulate, for_training=for_training
        )
        if self.em_coupling and ip in self._nu_ips:  # cache this species' flux for the EM sink
            self._nu_flux[ip] = self._nu_flux_raw[ip] = self._nu_flux_of(ip, y1, term.step_term)
        return term

    def _em_step_term(self, y1):
        # source = (rho_e - 3 P_e) - Q, one value per outer slot; std from the MC part (Q) only -- the
        # analytic (rho_e - 3 P_e) contributes zero variance. PER ROW, not row-averaged: under a
        # conditional march every control point carries its own m_phi and hence its own T_EM, and a
        # mean-then-broadcast source is a Jensen error quadratic in the prior width.
        e = self.electron
        src = (e.get_energy_density() - 3.0 * e.get_pressure_density()).detach().reshape(-1)
        Q, Q_raw, var = 0.0, 0.0, 0.0
        if self.em_coupling:
            for key in self.flux_keys:
                q_j, se_j = self._nu_flux.get(key, (0.0, 0.0))
                Q = Q + q_j
                var += se_j * se_j
                Q_raw += self._nu_flux_raw.get(key, (0.0, 0.0))[0]
        ones = y1.reshape(-1).new_ones(y1.reshape(-1).shape[0])
        step_t = (src if src.shape[0] > 1 else src[0]) * ones - Q * ones
        std_t = math.sqrt(var) * ones
        # source channels for the closure telemetry, which is a scalar per step: a per-control-point
        # channel enters it as its prior average (_mean)
        self.em_last = {
            "src_new": float(src.mean()),
            "coupling_source": _mean(Q),
            "coupling_source_raw": _mean(Q_raw),
            "coupling_source_by_ip": {
                k: _mean(self._nu_flux.get(k, (0.0, 0.0))[0]) for k in self.flux_keys
            },
        }
        return CollisionStepTerm(step_term=step_t, std=std_t, c_over_h=step_t)

    def em_source_channels(self):
        """The last _em_step_term's source channels (src_new / coupling_source[_raw] / _by_ip), or
        None before the EM species has been stepped. The closure telemetry reads it on COMMITTED
        steps only -- on a held slot it is the rejected attempt's state."""
        return self.em_last


class NeffNoMixing(NeffBathBase):
    def __init__(
        self,
        me=0.51099895,
        GF=1.1663787e-11,
        sin2w=0.23871,
        *args,
        processes="self",
        **kwargs,
    ):
        super().__init__(me, GF, sin2w, *args, **kwargs)
        assert processes in [
            "none",
            "self",
            "sc",
            "elastic",
            "all",
            "weak",
            "no_fcann",
            "no_cross",
        ], f"processes={processes} not supported"

        if processes == "none":  # EM-only (Run A): no collisions at all
            self.process_list = []
            self.process_list_by_particle = {i: [] for i in range(len(self.particles))}
        else:
            # Two flavour species (PDF Table 1/B.8-B.11): nu_e (idx 1, CC+NC), nu_x=mu+tau (idx 2, NC
            # only); bath layout [e=0, nu_e=1, nu_x=2, photon=3]. Cross-flavour nu_e<->nu_x scattering
            # (B.10/B.11) transfers energy between species; a collision term only evolves its first
            # incoming leg, so it needs a mirrored (1,2)/(2,1) pair.
            kw = {"particles": self.particles, **self.couplings}
            gV = -0.5 + 2.0 * sin2w
            gA = -0.5
            ge1 = gV + gA  # g_{e,1}
            ge2 = gV**2 + gA**2  # g_{e,2}
            C_e = ge2 + 2.0 * (1.0 + ge1)  # C_alpha with delta_{alpha,e}=1  (nu_e)
            C_x = ge2  # C_alpha with delta=0  (nu_mu, nu_tau)
            # Convention: get_amplitude returns the full COLLISION-TERM weight for the observed leg --
            # the physical |M|^2 summed over every partner/final mode the merged species bundles
            # (e = {e^-, e^+}; nu_e = {nu_e, nubar_e}; nu_x = {nu_mu, nu_tau + bars}). The framework
            # applies no symmetry factors of its own (ordered final legs), so the identical-pair 1/2
            # rides INSIDE the amplitude here and multiplicity stays 1 -- NeffMixing carries the same
            # 1/2 the other way, in MixingNuSelf's multiplicity, since its kernels are unsummed.
            nue_scat = NeutrinoElectronScattering(
                idxs_in=(1, 0), idxs_out=(1, 0), C_alpha=C_e, delta=1.0, **kw
            )
            nue_ann = NeutrinoElectronAnnihilation(idxs_in=(1, 1), idxs_out=(0, 0), delta=1.0, **kw)
            nux_scat = NeutrinoElectronScattering(
                idxs_in=(2, 0), idxs_out=(2, 0), C_alpha=C_x, delta=0.0, **kw
            )
            nux_ann = NeutrinoElectronAnnihilation(idxs_in=(2, 2), idxs_out=(0, 0), delta=0.0, **kw)
            # nu-nu sector (density-matrix eqs. 206-208 / 225-226, diagonal limit): every channel is
            # 8 G_F^2 (a_s s^2 + a_u u^2). Per-mode weights in these units:
            #   nu nu -> nu nu          same flavour 2 (= 1/2 |M|^2, identical final pair), distinct 1
            #   nu nubar -> nu nubar    same flavour 4 (incl. s/t interference), distinct 1
            #   nu nubar -> nu' nubar'  (flavour-changing annihilation) 1 per final flavour
            # Mode sums over each species' bundle:
            #   self (nf flavours):  a_s = 2+(nf-1), a_u = 4+(nf-1)+(nf-1)  ->  (2,4) nu_e, (3,6) nu_x
            #   cross scattering:    (w, w),  w = partner flavours seen (nu_e: {mu,tau}=2; nu_x: {e}=1)
            #   fc-annihilation:     (0, w),  w = final flavours (mirrored (1,1)->(2,2) / (2,2)->(1,1))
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
            # "weak" = e-channels only (no nu-nu): model-identical to the deterministic
            # FortEPiaNO-reference integrations (scratchpad_runs/neff_fd_relax*.py).
            # "sc" = nu-e scattering ONLY (no nu-nu, no annihilation): model-identical to the
            # sc-only reference integration. "elastic" = sc + full nu-nu sector.
            # "no_fcann"/"no_cross" = all minus one cross-flavour nu-nu channel (leak ladder).
            procs_e, procs_x = [], []
            if processes not in ("weak", "sc"):
                procs_e += [nue_self] + ([nue_cross] if processes != "no_cross" else [])
                procs_e += [nue_fcann] if processes != "no_fcann" else []
                procs_x += [nux_self] + ([nux_cross] if processes != "no_cross" else [])
                procs_x += [nux_fcann] if processes != "no_fcann" else []
            if processes != "self":
                procs_e += [nue_scat]
                procs_x += [nux_scat]
            if processes in ["all", "weak", "no_fcann", "no_cross"]:
                procs_e += [nue_ann]
                procs_x += [nux_ann]
            self.process_list = procs_e + procs_x
            self.process_list_by_particle = {0: [], 1: procs_e, 2: procs_x, 3: []}

        # neutrino species = bath indices with a nonempty process list (the EM sink sums their fluxes)
        self._nu_ips = [i for i, v in self.process_list_by_particle.items() if v]
        LOGGER.info(f"Initialized {len(self.process_list)} processes: {self.process_list}")


class NeffCollisionTerm(CollisionTerm):
    def __init__(self, *args, me, GF, sin2w=0.23871, **kwargs):
        super().__init__(*args, **kwargs)
        self.me = me
        self.GF = GF
        # electron weak couplings to the Z (PDF B.8/B.9); flavour-independent
        gV = -0.5 + 2.0 * sin2w
        gA = -0.5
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


class NeffMixing(NeffBathBase):
    """QKE bath: the flavour DIAGONALS as ordinary marched species, the six off-diagonals derived
    from the adiabatic closure.

    Two layouts, both driven by the neutrino particles' dofs (2 per flavour):

    * TWO-STATE ``[e=0, nu_e=1, nu_x=2, photon=3]`` with dofs 2/4 -- the same layout as the no-mixing
      Run C. ``f_mu = f_tau`` is imposed, which is what makes the flavour source non-stiff and so
      lets the committed exchange stay zero-sum.
    * three separate diagonals ``[e=0, nu_e=1, nu_mu=2, nu_tau=3, photon=4]`` with dofs 2/2/2, which
      makes NO mu-tau approximation.

    Each marched species runs the standard per-species entry point on its own outer draw; the matrix
    kernels evaluate the full flavour matrix (diagonals + closure off-diagonals) at the drawn legs
    and return that species' collision term plus every pair's damping D_ab, from which the
    oscillation source is built.
    """

    def __init__(
        self,
        me=0.51099895,
        GF=1.1663787e-11,
        sin2w=0.23871,
        *args,
        processes="self",
        osc_scale=1.0,
        m_W=mx.M_W,
        m_Z=mx.M_Z,
        dm2_21=mx.DM2_21,
        dm2_31=mx.DM2_31,
        sin2_th12=mx.SIN2_TH12,
        sin2_th13=mx.SIN2_TH13,
        sin2_th23=mx.SIN2_TH23,
        psd_cap=1.0,
        kernel_offdiag=True,
        osc_implicit=0.0,
        **kwargs,
    ):
        super().__init__(me, GF, sin2w, *args, **kwargs)
        assert processes in ("self", "elastic", "all"), f"processes={processes} not supported"
        # the flavour slot map, from the dofs: neutrinos are the particles between the electron and
        # the photon, and each carries dofs/2 flavours (nu + nubar per flavour)
        nu_ips = list(range(1, len(self.particles) - 1))
        n_slots = [int(self.particles[i].dofs) // 2 for i in nu_ips]
        assert nu_ips and sum(n_slots) == len(mx.DIAG_COMPONENTS), (
            f"NeffMixing needs {len(mx.DIAG_COMPONENTS)} flavour slots across bath indices "
            f"{nu_ips} (2 dofs per flavour); got dofs "
            f"{[int(self.particles[i].dofs) for i in nu_ips]}"
        )
        ips = [
            ip for ip, n in zip(nu_ips, n_slots, strict=True) for _ in range(n)
        ]  # per SLOT, with repeats
        # the exchange's share of the per-species Patankar rate. 0 (default) leaves the flavour
        # source fully EXPLICIT, which makes the committed exchange exactly zero-sum and the energy
        # leak vanish by construction, at the price of a nonzero Picard radius; 1.0 puts the
        # own-slope back in the rate, trading that for a residual leak linear in this value.
        # `osc_picard_rho` is the meter that says which regime a run is in.
        self.osc_implicit = float(osc_implicit)
        assert 0.0 <= self.osc_implicit <= 1.0, f"osc_implicit={osc_implicit} outside [0, 1]"
        self.osc = mx.Couplings(
            GF,
            m_W=m_W,
            m_Z=m_Z,
            dm2_21=dm2_21,
            dm2_31=dm2_31,
            osc_scale=osc_scale,
            sin2_th12=sin2_th12,
            sin2_th13=sin2_th13,
            sin2_th23=sin2_th23,
        )
        self.closure = mx.AdiabaticClosure(
            [self.particles[i] for i in ips],
            ips,
            electron=self.electron,
            couplings=self.osc,
            hubble=self.get_hubble,
            psd_cap=psd_cap,
            kernel_offdiag=kernel_offdiag,
        )
        # per-species oscillation source of the live iterate, in the species' fitted g units; the EM
        # sink subtracts it (the flavour exchange moves zero NET neutrino energy, analytically)
        self._osc_step = {}
        # per-species (y, D) of the live iterate: the step term computes all nine dampings anyway, so
        # the closure's Delta >> D margin is free telemetry (mixing_diagnostics) instead of a redraw
        self._mixing_D = {}
        # per-species live step term + the oscillation's share of the Patankar rate: only needed on
        # the osc_implicit > 0 branch, where the committed flux has a `frac` term to undo
        self._live_step = {}
        self._osc_frac = {}
        # per-species energy-moment flux of the oscillation source and of the committed collision
        # term: their dof-weighted sum is the `osc_trace_E` meter
        self._osc_flux = {}
        self._coll_flux = {}
        self._alarmed = set()
        if processes == "self" and osc_scale:
            LOGGER.warning(
                "processes='self' makes the nu-nu kernels flavour-BLIND: the three diagonals stay "
                "degenerate, dF == 0, and the closure and its source are inert. Use "
                "processes='elastic' or 'all' to exercise the mixing."
            )
        kw = {
            "particles": self.particles,
            "closure": self.closure,
            "me": me,
            "GF": GF,
            "sin2w": sin2w,
        }
        em = self.em_ip
        self.process_list = []
        self.process_list_by_particle = {i: [] for i in range(len(self.particles))}
        for nu in self.closure.species_ips:  # every free nu leg samples the OBSERVED species' law
            procs = [
                mx.MixingNuSelf(idxs_in=(nu, nu), idxs_out=(nu, nu), multiplicity=0.5, **kw),
                mx.MixingNuPair(idxs_in=(nu, nu), idxs_out=(nu, nu), **kw),
            ]
            if processes in ("elastic", "all"):
                procs.append(mx.MixingNuElectron(idxs_in=(nu, em), idxs_out=(nu, em), **kw))
            if processes == "all":
                procs.append(mx.MixingNuAnnihilation(idxs_in=(nu, nu), idxs_out=(em, em), **kw))
            self.process_list += procs
            self.process_list_by_particle[nu] = procs
        self._nu_ips = list(self.closure.species_ips)
        LOGGER.info(
            f"Initialized mixing: {len(self.process_list)} processes on {len(self._nu_ips)} marched "
            f"species carrying flavour slots {self.closure.slots}, osc_scale={osc_scale}, "
            f"kernel_offdiag={kernel_offdiag}, osc_implicit={self.osc_implicit}"
        )

    _CACHES = ("_osc_step", "_mixing_D", "_live_step", "_osc_frac", "_osc_flux", "_coll_flux")

    @contextlib.contextmanager
    def diagnostic_eval(self):
        saved = {k: dict(getattr(self, k)) for k in self._CACHES}
        with super().diagnostic_eval():
            try:
                yield
            finally:
                for k, v in saved.items():
                    setattr(self, k, v)

    # --- the per-diagonal step term ------------------------------------------------------------------

    @torch.no_grad()
    def _mixing_step_term(self, y1, nsamples, ip, accumulate, for_training=True):
        """Bath.get_collision_step_term for a flavour diagonal: the same inner-MC machinery, but the
        kappa integrand carries ALL NINE dampings (the closure needs the off-diagonal D_ab at these
        nodes) and the deterministic oscillation source S_a is added to the step."""
        y1 = y1.reshape(-1, 1)
        self._ensure_madnis(y1.device)
        p = self.particles[ip]
        E1 = p.get_energy(y1)
        H = self.get_hubble().reshape(-1, 1)
        n_local = self._split_nsamples(nsamples)
        for proc in self.process_list_by_particle[ip]:
            # deliverable row weight needs the step term's own 2*E1*H (see Bath.get_collision_step_term)
            proc._train_denom = 2 * E1 * H

        def chunk():  # -> (net (Ns, N), kappa (Ns, 9, N)), both already divided by 2*E1*H
            integrand, kappa = 0.0, 0.0
            for proc in self.process_list_by_particle[ip]:
                proc.collision_contribution(
                    n_local, y1=y1, breakdown=False, with_kappa=True, for_training=for_training
                )
                integrand = integrand + proc.results["integrand"]
                kappa = kappa + proc.results["integrand_kappa"]
            denom = 2 * E1 * H
            return integrand / denom, kappa / denom.unsqueeze(-1)

        if accumulate == 1:
            net_ch, kappa_ch = chunk()
            c_over_h, std = self._reduce_mc(net_ch)
            kappa_over_h = self._reduce_kappa(kappa_ch.mean(dim=-1))
        else:
            stats, kappas = None, []
            for _ in range(accumulate):
                net_ch, kappa_ch = chunk()
                new_stats = self._chunk_stats(net_ch)
                stats = new_stats if stats is None else self._combine_stats(stats, new_stats)
                kappas.append(kappa_ch.mean(dim=-1))
            c_over_h, std = self._reduce_mc_stats(*stats)
            kappa_over_h = self._reduce_kappa(torch.stack(kappas).mean(dim=0))

        y = y1.squeeze(-1)
        y2 = y**2
        if p.g_power == 1:
            weight = y2
        else:
            E1_flat = E1.reshape(-1).clamp(min=self.tiny)
            weight = y2 / E1_flat if p.g_power == 0 else y2 * E1_flat
        slots = self.closure.index_of(ip)
        i = self.closure.species_index(ip)
        D = kappa_over_h.clamp(min=0.0)  # (Ns, 9), all nine component dampings
        self._mixing_D[ip] = (y.detach(), D)  # the closure's margin meter, for free
        step = weight * c_over_h
        # the species' own collision damping: the mean over its flavour slots, matching the mean the
        # kernels take for the observed diagonal (mx.MixingCollisionTerm._observed)
        D_coll = torch.stack([D[..., a] for a in slots], dim=-1).mean(dim=-1)
        # The flavour source is EXPLICIT by default: kappa = D_coll is the only per-species scalar rate
        # whose committed flux s_eff = live - kappa*dg keeps the exchange zero-sum. Legal on the merged
        # two-state layout, NOT at three separate diagonals. osc_implicit > 0 trades that zero-sum for
        # a zero Picard residual (see __init__). S is linear in the MC-estimated D but unbiased and
        # |S| << |C| where dF is real, so it stays out of `std`.
        source, slope = self.closure.osc_source_at(y, D)
        osc = weight * source[..., i]
        # clamped like the base term's: the scheme divides by 1 + coef*kappa, and a negative
        # (growth) direction falls back to explicit-in-f. `slope` is not sign-constrained here.
        kappa = (D_coll + self.osc_implicit * slope[..., i]).clamp(min=0.0)
        self._osc_step[ip] = osc
        if self.osc_implicit:
            # s_eff = live - (D_coll + osc_implicit*slope)*dg, so the oscillation's share of the
            # limiter is frac*(live - s_eff); adding it back leaves live_C - D_coll*dg, and
            # subtracting S_live then gives the sink the energy the neutrino absorbed. Both
            # corrections vanish at the Picard fixed point (dg -> 0), and so does the leak they carry.
            self._live_step[ip] = step + osc
            # a kappa clamped away to zero limits nothing, so none of it is the exchange's share
            self._osc_frac[ip] = torch.where(
                kappa > 0.0,
                self.osc_implicit * slope[..., i] / kappa.clamp(min=self.tiny),
                torch.zeros_like(kappa),
            )
        return CollisionStepTerm(
            step_term=step + osc,
            std=weight * std,
            c_over_h=c_over_h,
            kappa=kappa,
        )

    @torch.no_grad()
    def get_collision_step_term(self, y1, nsamples, ip=0, accumulate=1, for_training=True):
        if ip not in self.closure.species_ips:  # EM source / any non-mixing species
            return super().get_collision_step_term(
                y1, nsamples, ip=ip, accumulate=accumulate, for_training=for_training
            )
        term = self._mixing_step_term(y1, nsamples, ip, accumulate, for_training=for_training)
        if self.em_coupling:  # COLLISION flux only; the flavour exchange moves no net nu energy
            coll = term.step_term - self._osc_step[ip]
            self._nu_flux[ip] = self._nu_flux_raw[ip] = self._nu_flux_of(ip, y1, coll)
        return term

    @torch.no_grad()
    def set_committed_step_term(self, ip, y, step_term):
        if ip not in self.closure.species_ips:
            super().set_committed_step_term(ip, y, step_term)
            return
        # s_eff = live - kappa*dg. With the exchange explicit (kappa = D_coll) the committed
        # COLLISION flux is just s_eff - S_live: nothing of the exchange sits in the limiter, so
        # what the species commits and what the sink is debited differ by the exchange alone --
        # which is zero-sum pointwise. `osc_implicit` > 0 puts frac*kappa*dg back in the rate, and
        # that term has to be undone here; it is also exactly the residual leak.
        coll = step_term - self._osc_step[ip]
        if self.osc_implicit:
            frac = self._osc_frac[ip]
            coll = coll + frac * (self._live_step[ip] - step_term)
        # both fluxes cached unconditionally: their dof-weighted sum is the `osc_trace_E` meter, and
        # it is worth reading on runs that do not couple the sectors at all
        coll_flux = self._nu_flux_of(ip, y, coll)
        self._osc_flux[ip] = self._nu_flux_of(ip, y, self._osc_step[ip])[0]
        self._coll_flux[ip] = coll_flux[0]
        if self.em_coupling:
            self._nu_flux[ip] = coll_flux

    @torch.no_grad()
    def mixing_diagnostics(self, y, nsamples=0):
        """Per-step meters: the adiabaticity margin, the PSD/Cauchy-Schwarz guard, the perturbativity
        parameter h/Delta and the Delta >> D margin the closure rests on.

        `nsamples > 0` re-draws the damping at `y` and needs the particles prepared at B == len(y);
        the default reuses the live step term's own D (one Picard iterate old, on the MARCHING draw),
        so `max_D_over_gap` is read on a different grid than every other meter, by design."""
        y = y.reshape(-1)
        kappa = None
        if nsamples:  # optional shadow draw: the D/Delta margin needs a damping estimate
            y1 = y.reshape(-1, 1)
            ip = self.closure.species_ips[0]
            with self.diagnostic_eval():
                kap = 0.0
                for proc in self.process_list_by_particle[ip]:
                    # for_training=False: an off-solution shadow draw must not arm the madnis stash
                    proc.collision_contribution(
                        nsamples, y1=y1, breakdown=False, with_kappa=True, for_training=False
                    )
                    kap = kap + proc.results["integrand_kappa"]
            denom = 2 * self.particles[ip].get_energy(y1) * self.get_hubble().reshape(-1, 1)
            kappa = (kap / denom.unsqueeze(-1)).mean(dim=-1).clamp(min=0.0)
        out = self.closure.diagnostics(y, kappa)
        ip0 = self.closure.species_ips[0]
        if kappa is None and ip0 in self._mixing_D:
            y_D, D = self._mixing_D[ip0]
            out["max_D_over_gap"] = self.closure.damping_margin(y_D, D)
        if ip0 in self._mixing_D:
            rho, rho_max = self._picard_radius(*self._mixing_D[ip0])
            out["osc_picard_rho"], out["osc_picard_rho_max"] = rho, rho_max
        if self._osc_flux:
            out["osc_trace_E"] = self._trace_residual()
        if self.osc.osc_scale:
            # osc_scale=0 (the null) leaves H_eff diagonal with mu and tau degenerate (their matter
            # potentials are identical), so the eigenvalue gap is zero by construction -- there is
            # nothing to be adiabatic about.
            self._alarm(
                "gap_over_H", out["gap_over_H"] < 30.0, f"gap/H = {out['gap_over_H']:.3g} < 30"
            )
            # h/Delta is what the pairwise attractor expands in, but a pair's error only counts in
            # proportion to what it transfers: mu-tau sits far above the threshold forever and
            # carries dF ~ 0, so the threshold goes on the dF-weighted meter. The raw max stays in
            # the telemetry.
            self._alarm(
                "h_over_delta_weighted",
                out["h_over_delta_weighted"] > 0.3,
                f"dF-weighted |h/Delta| = {out['h_over_delta_weighted']:.3g} > 0.3: the pairwise "
                "closure is no longer perturbative where it actually transfers; the trace is safe, "
                "per-flavour spectra are not",
            )
            # the MEAN is on the nodes the fit is actually weighted by (they are drawn from its own
            # outer measure), so it is the radius the residual experiences; the max is one node's
            # worst case and runs ~2x higher, which would make the alarm fire on every transfer-band
            # run. Both stay in the telemetry.
            self._alarm(
                "osc_picard_rho",
                out.get("osc_picard_rho", 0.0) > 0.7,
                f"Picard radius {out.get('osc_picard_rho', 0.0):.3g} > 0.7 (worst node "
                f"{out.get('osc_picard_rho_max', 0.0):.3g}): the explicit flavour source is close to "
                "non-contractive, so the controller will hold dt down to keep h*kappa small. "
                f"model.mixing.osc_implicit (now {self.osc_implicit}) trades this for a residual "
                "energy leak",
            )
            self._alarm(  # what psd_clamp's pairwise+Gershgorin bounds are trying to achieve
                "min_eig_F",
                out["min_eig_F"] < -1e-12 or out["max_eig_F"] > 1.0 + 1e-12,
                f"F is not a density matrix: eig in [{out['min_eig_F']:.3g}, "
                f"{out['max_eig_F']:.3g}], outside [0, 1]",
            )
        return out

    @torch.no_grad()
    def _picard_radius(self, y, D):
        """(mean, max) over nodes of the Picard contraction radius the explicit flavour source costs.

        One Picard sweep is a Jacobi iteration on the reduced generator, `dg^(k+1) =
        diag(h/(1 + h*kappa_i)) What dg^(k)`, so the h-free spectral radius rho(What/kappa) bounds it
        rigorously. The MEAN is the radius the residual experiences (`y` are drawn from the fit's own
        outer measure); the max is one node's worst case. `osc_implicit` moves the own-species rate
        into kappa, leaving only the cross terms lagged.
        """
        if not self.osc.osc_scale:
            return 0.0, 0.0
        Hh = self.closure.h_eff_over_hubble(y)
        W = mx.reduce_generator(mx.exact_generator(Hh, mx.damping_matrix(D)), self.closure.slots)
        rate = W.diagonal(dim1=-2, dim2=-1)
        kappa = (
            torch.stack(
                [
                    torch.stack([D[..., a] for a in slots], dim=-1).mean(dim=-1)
                    for slots in self.closure.slots
                ],
                dim=-1,
            )
            - self.osc_implicit * rate
        )
        # _mixing_step_term clamps this same rate at 0, where the step is explicit-in-f and the h-free
        # radius is undefined; dividing by `tiny` there instead reports ~1/tiny and trips the alarm.
        live = (kappa > 0).all(dim=-1)
        if not bool(live.any()):
            return math.inf, math.inf
        M = W[live] / kappa[live].clamp(min=self.tiny).unsqueeze(-1)
        if self.osc_implicit:  # the own-species rate is implicit: only the cross terms are lagged
            M = M - torch.diag_embed(M.diagonal(dim1=-2, dim2=-1))
        rho = torch.linalg.eigvals(M).abs().amax(dim=-1)
        return float(rho.mean()), float(rho.max())

    def _trace_residual(self):
        """`osc_trace_E`: the dof-weighted energy-moment trace residual of the flavour exchange.

        The exchange is zero-sum POINTWISE, but each species estimates its own share on its own outer
        draw with its own MC damping, so the sector sum of the energy moments is not: zero-mean
        noise, not a drain.
        """
        osc = _mean(sum(self._osc_flux.values()))
        scale = _mean(sum(abs(f) for f in self._coll_flux.values()))
        return osc / scale if scale else 0.0

    def _alarm(self, key, fired, message):
        # one warning per meter per run: these fire on a REGIME, so they would repeat every step
        if fired and key not in self._alarmed:
            self._alarmed.add(key)
            LOGGER.warning(f"mixing closure: {message}")
