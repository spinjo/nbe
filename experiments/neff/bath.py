"""Collision operator for the Neff system: a learned neutrino plus trained EM-sector equilibrium
particles (electron + photon sharing one temperature dof), coupled by weak processes. The EM sector
marches as one more species, driven by the energy-balance source, not a collision draw."""

import torch

from beans.bath import Bath, CollisionStepTerm
from beans.kinematics import minkowski_inner
from experiments.logger import LOGGER
from experiments.neff import adiabatic_mixing as am
from experiments.neff import mixing as mx
from experiments.neff.coupling import EnergyFluxCoupling


class NeffBathBase(EnergyFluxCoupling, Bath):
    """Shared Neff machinery: the weak-coupling constants, the EM energy-balance source
    and the neutrino -> EM energy-flux cache. Subclasses build the collision operator itself."""

    def __init__(
        self,
        *args,
        me=0.51099895,
        GF=1.1663787e-11,
        em_coupling=False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.me = me
        self.GF = GF
        self.em_coupling = bool(em_coupling)  # nu->EM energy flux Q in the T_EM source
        self.em_ip = 0  # the electron carries the EM sector, stepped by the energy-balance source
        self.electron = self.particles[self.em_ip]
        self.em_last = None  # last _em_step_term's source channels, on a committed step only
        self._nu_flux = {}  # each neutrino's per-control-point drho_nu/dlogx, once per iterate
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
    def get_collision_step_term(self, y1, nsamples, ip=0, accumulate=1):
        if ip == self.em_ip:  # EM species: the energy-balance source
            return self._em_step_term(y1)
        return super().get_collision_step_term(y1, nsamples, ip=ip, accumulate=accumulate)

    def _em_step_term(self, y1):
        # (rho_e - 3 P_e) - Q, Q = sum_j drho_nu_j/dlogx, per row: a mean is a Jensen error
        e = self.electron
        src = (e.get_energy_density() - 3.0 * e.get_pressure_density()).detach().reshape(-1)
        Q = sum(self._nu_flux.values(), torch.zeros_like(src))
        ones = torch.ones_like(y1.reshape(-1))
        self.em_last = {"src_new": float(src.mean()), "coupling_source": float(Q.mean())}
        return CollisionStepTerm(step_term=(src - Q) * ones, std=torch.zeros_like(ones))


class NeffNoMixing(NeffBathBase):
    def __init__(self, *args, processes="self", **kwargs):
        super().__init__(*args, **kwargs)
        assert processes in ("none", "self", "all"), f"processes={processes} not supported"
        # layout [e, nu_e, nu_mu+nu_tau, photon]; a term evolves only its first incoming leg
        kw = {"particles": self.particles, "me": self.me, "GF": self.GF}
        # rows (nu, other, n_flavours, flavour_weight, WEAK flavours); "none" is the EM-only bath
        rows = () if processes == "none" else ((1, 2, 1, 2.0, (0,)), (2, 1, 2, 1.0, (1, 2)))
        for nu, other, n_flavours, w, flavours in rows:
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
                gs = mx.WEAK.bilinears(flavours)
                procs += [
                    NeutrinoElectronScattering(idxs_in=(nu, 0), idxs_out=(nu, 0), g=gs, **kw),
                    NeutrinoElectronAnnihilation(idxs_in=(nu, nu), idxs_out=(0, 0), g=gs, **kw),
                ]
            self.process_list += procs
            self.process_list_by_particle[nu] = procs
            self.nu_ips.append(nu)
        LOGGER.info(f"Initialized {len(self.process_list)} processes on {len(self.nu_ips)} species")


class NuElectronTerm(am.NeffCollisionTerm):
    """A nu-e process of one merged neutrino species at bilinears (g_L^2, g_R^2, 2 g_L g_R)."""

    def __init__(self, *, g, **kwargs):
        super().__init__(**kwargs)
        self.ll, self.rr, self.lr = (float(v) for v in g)


class NeutrinoElectronScattering(NuElectronTerm):
    """nu_alpha e^-/e^+ -> nu_alpha e^-/e^+; legs p1=nu_in, p2=e_in, p3=nu_out, p4=e_out."""

    def get_amplitude(self, p):
        p1, p2, p3, _ = p.unbind(dim=-2)
        gf2, me2 = self._electron_couplings(p1)
        s = me2 + 2.0 * minkowski_inner(p1, p2)  # (p1+p2)^2, p1 massless, p2^2 = me2
        t = -2.0 * minkowski_inner(p1, p3)  # (p1-p3)^2, both neutrinos massless
        u = 2.0 * me2 - s - t  # on-shell s+t+u = 2 me^2
        w = mx.nu_electron_weight(s, t, u, me2, gf2, self.ll, self.rr, self.lr)
        return self.g1 * w


class NeutrinoElectronAnnihilation(NuElectronTerm):
    """nu nubar <-> e^+ e^-, the s/u crossing of the scattering form; legs p1,p2=nu,
    p3,p4=e."""

    def get_amplitude(self, p):
        p1, p2, p3, _ = p.unbind(dim=-2)
        gf2, me2 = self._electron_couplings(p1)
        s = 2.0 * minkowski_inner(p1, p2)  # (p1+p2)^2, massless neutrino pair
        t = me2 - 2.0 * minkowski_inner(p1, p3)  # (p1-p3)^2, p1 massless, p3^2 = me2
        u = 2.0 * me2 - s - t  # on-shell s+t+u = 2 me^2
        w = mx.nu_annihilation_weight(s, t, u, me2, gf2, self.ll, self.rr, self.lr)
        return self.g1 * w


class NuNuInteraction(am.NeffCollisionTerm):
    """Common nu-nu kinematics, all legs massless: 8 G_F^2 g1 (a_s s^2 + a_u u^2), u = -(s+t).
    Subclasses set (a_s, a_u): one observed state's sum over the partner modes."""

    a_s = 0.0
    a_u = 0.0

    def get_amplitude(self, p):
        p1, p2, p3, _ = p.unbind(dim=-2)
        s = 2.0 * minkowski_inner(p1, p2)  # (p1+p2)^2, massless pair
        t = -2.0 * minkowski_inner(p1, p3)  # (p1-p3)^2, both massless
        gf2, _ = self._comoving_couplings()  # massless: only the GF rescale
        return 8.0 * gf2 * self.g1 * (self.a_s * s**2 + self.a_u * (s + t) ** 2)


class NeutrinoSelfInteraction(NuNuInteraction):
    """Every channel internal to one merged nf-flavour species; sets the re-thermalization rate."""

    def __init__(self, *, n_flavours, **kwargs):
        super().__init__(**kwargs)
        # a_s = 2 same-flavour + (nf-1) distinct; a_u = 4 same-flavour + (nf-1) flavour changes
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
    `self_potential` keeps H_eff's nu self-potential -y c_z rho_nu (nbe.pdf eq. 39, B21 eq. 2.4);
    FPV drop it.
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
        self_potential=True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        assert processes in ("self", "all"), f"processes={processes} not supported"
        nu_ips = list(range(1, len(self.particles) - 1))  # between the electron and the photon
        assert len(nu_ips) == mx.N_FLAVOURS, f"ATAO marches {mx.N_FLAVOURS} eigenstates: {nu_ips}"
        dm2_31 = mx.dm2_31(
            inverted_ordering, dm2_21=dm2_21, dm2_3l_no=dm2_3l_no, dm2_3l_io=dm2_3l_io
        )
        self.osc = mx.Couplings(
            self.GF,
            dm2_21=dm2_21,
            dm2_31=dm2_31,
            sin2_th12=sin2_th12,
            sin2_th13=sin2_th13,
            sin2_th23=sin2_th23,
        )
        self.frame = am.MatterFrame(self.electron, self.osc)
        self.state = am.ATAOState([self.particles[i] for i in nu_ips], self.frame)
        if self_potential:
            self.frame.rho_nu_fn = self.state.energy_matrix

        kw = {
            "particles": self.particles,
            "state": self.state,
            "me": self.me,
            "GF": self.GF,
            "weak": mx.WEAK,
        }
        em = self.em_ip
        for i, nu in enumerate(nu_ips):  # every free nu leg samples the observed species' law
            procs = [
                am.ATAONuSelf(
                    idxs_in=(nu, nu), idxs_out=(nu, nu), multiplicity=0.5, species=i, **kw
                ),
                am.ATAONuPair(idxs_in=(nu, nu), idxs_out=(nu, nu), species=i, **kw),
            ]
            if processes == "all":
                procs += [
                    am.ATAONuElectron(idxs_in=(nu, em), idxs_out=(nu, em), species=i, **kw),
                    am.ATAONuAnnihilation(idxs_in=(nu, nu), idxs_out=(em, em), species=i, **kw),
                ]
            self.process_list += procs
            self.process_list_by_particle[nu] = procs
        self.nu_ips = nu_ips
        self._prev_frame = None  # (logx, V) of the last diagnostics call: the frame-rate meter
        LOGGER.info(
            f"Initialized ATAO: {len(self.process_list)} processes on {len(nu_ips)} species, "
            f"nu self-potential {'on' if self_potential else 'off'}"
        )

    @torch.no_grad()
    def atao_diagnostics(self, y: torch.Tensor):
        """Per-step meters, no MC draw: ATAO's two small parameters plus the flavour read-outs. y
        follows the ordinary particle broadcasting rule (the prepared batch must be 1 or len(y))."""
        y = y.reshape(-1)
        lam, V = self.frame.frame(y)
        # scalar meters: row 0's Hubble stands for the batch
        hubble = float(self.get_hubble().reshape(-1)[0])
        omega = (lam.unsqueeze(-1) - lam.unsqueeze(-2)).abs() / hubble  # omega_ij in dlnx units
        gap = (lam[..., 1:] - lam[..., :-1]).abs().amin(dim=-1) / hubble
        # the terms ATAO drops (FPV 3.5, 3.6) scale with the number-weighted split per pair
        f = self.state.occupancies(y)
        w = y**3
        norm = (w * f.mean(dim=-1)).sum().clamp(min=self.tiny)
        split = w[:, None, None] * (f.unsqueeze(-1) - f.unsqueeze(-2)).abs()  # (N, 3, 3)
        off = 1.0 - torch.eye(mx.N_FLAVOURS, dtype=f.dtype, device=f.device)
        risk = (split / omega.clamp(min=self.tiny)).sum(dim=0) / norm * off
        out = {
            "gap_over_H": float(gap.min()),
            "atao_risk": float(risk.max()),
        }
        # adiabaticity |Omega_ij|/|omega_ij| by finite difference; align eigh's column sign flips.
        # Not weighted by the occupation split: at high T the self-potential's mu-tau frame flips
        # inside f_2 = f_3 and this reads >> 1 while atao_risk stays put (see MatterFrame)
        logx = float(self.electron.logx)
        prev = self._prev_frame
        if prev is not None and logx > prev[0]:
            sign = (prev[1] * V).sum(dim=-2, keepdim=True).sign()
            dV = (torch.where(sign == 0, V, sign * V) - prev[1]) / (logx - prev[0])
            frame_rate = (V.mH @ dV).abs()
            eye = torch.eye(mx.N_FLAVOURS, dtype=V.dtype, device=V.device)
            out["frame_rate_over_gap"] = float(
                (frame_rate / omega.clamp(min=self.tiny) * (1.0 - eye)).max()
            )
        self._prev_frame = (logx, V)
        # flavour read-outs F_aa = sum_i |V_ai|^2 f_i (FPV 4.4), sorted for the trapezoid
        ys, order = y.sort()
        fl = (V.square() * f.unsqueeze(-2)).sum(dim=-1)[order]
        rho = torch.trapezoid(ys[:, None] ** 3 * fl, ys, dim=0)
        out.update({f"rho_nu_{a}": float(v) for a, v in zip(mx.FLAVOURS, rho, strict=True)})
        # T(e->e) at y = 5 (FPV Fig. 5) tells the matter frame from the vacuum one
        U = self.frame.vacuum_frame(V.dtype, V.device)
        T = am.transfer_matrix(V, U)
        out["transfer_ee"] = float(T[(y - 5.0).abs().argmin(), 0, 0])
        return out
