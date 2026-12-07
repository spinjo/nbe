"""Collision operator for the Neff system: a learned neutrino plus trained EM-sector equilibrium
particles (electron + photon sharing one temperature dof), coupled by weak processes. The EM sector
marches as one more species, driven by the energy-balance source, not a collision draw."""

import torch

from beans.bath import Bath, CollisionStepTerm, MomentSource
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
        # the EM node's fluxes, drho/dlogx per control point: each neutrino's, plus a mixin's (X's)
        self._node_flux = {}
        self.nu_ips = []  # bath indices of the neutrino species, keys of _node_flux

    def coupling_source_ips(self):
        # the only gate on the flux: with the coupling off, EnergyFluxCoupling never pushes one
        return tuple(self.nu_ips) if self.em_coupling else ()

    @torch.no_grad()
    def set_coupling_source(self, sources):
        # drho_nu_j/dlogx per control point, exact quadrature of the committed fit change
        self._node_flux = {ip: q.detach().reshape(-1) for ip, q in sources.items()}

    @torch.no_grad()
    def get_collision_step_term(self, y1, nsamples, ip=0, accumulate=1, rows=None):
        if ip == self.em_ip:  # EM species: the energy-balance source
            return self._em_step_term(y1)
        return super().get_collision_step_term(y1, nsamples, ip, accumulate, rows)

    @torch.no_grad()
    def before_assemble(self, stepper, condition, dlogx, frozen, history, it):
        super().before_assemble(stepper, condition, dlogx, frozen, history, it)
        if self.node_joined():  # eos_slopes' jvp must run before the QKE response jvp
            self.electron.eos_slopes()

    def node_joined(self):
        """Whether the EM node is in the joint moment step: beside any pinned species."""
        return self.em_ip in {ip for ip, _ in self.pinned}

    def _em_step_term(self, y1):
        # (rho_EM - 3 P_EM) - Q per row, Q = sum_j drho_j/dlogx of its fluxes (a mean is a Jensen
        # error); joined, it states its response to the fluxes' unknowns and to its own
        e = self.electron
        src = (e.get_energy_density() - 3.0 * e.get_pressure_density()).detach().reshape(-1)
        Q = sum(self._node_flux.values(), torch.zeros_like(src))
        ones = torch.ones_like(y1.reshape(-1))
        moments = None
        if self.node_joined():
            response = dict(self.source_moments(ones).response)
            response[e] = (e.trace_response().reshape(-1) * ones).unsqueeze(-1)
            moments = MomentSource(response)
        return CollisionStepTerm(
            step_term=(src - Q) * ones, std=self.source_std(ones), moments=moments
        )


class NeffNoMixing(NeffBathBase):
    def __init__(self, *args, processes="self", **kwargs):
        super().__init__(*args, **kwargs)
        assert processes in ("none", "self", "electron", "all"), f"processes={processes}?"
        # layout [e, nu_e, nu_mu+nu_tau, photon]; every reaction listed once, observed at each nu
        # leg (Bath.set_reactions); the electron is the EM node's, never observed.
        # "self": the nu-nu sector alone; "electron": nu-e alone (the FortEPiaNO low-reheating ini)
        kw = {"particles": self.particles, "me": self.me, "GF": self.GF}
        reactions = []
        if processes != "none":
            nu_e, nu_x = 1, 2
            nunu = processes in ("self", "all")
            if nunu:
                reactions += [
                    NeutrinoCrossScattering(idxs_in=(nu_e, nu_x), idxs_out=(nu_e, nu_x), **kw),
                    NeutrinoFlavourAnnihilation(idxs_in=(nu_e, nu_e), idxs_out=(nu_x, nu_x), **kw),
                ]
            for nu, flavours in ((nu_e, (0,)), (nu_x, (1, 2))):
                assert _flavours(self.particles[nu]) == len(flavours), "2 dofs per flavour"
                if nunu:
                    reactions.append(
                        NeutrinoSelfInteraction(idxs_in=(nu, nu), idxs_out=(nu, nu), **kw)
                    )
                if processes in ("electron", "all"):
                    gs = mx.WEAK.bilinears(flavours)
                    reactions += [
                        NeutrinoElectronScattering(idxs_in=(nu, 0), idxs_out=(nu, 0), g=gs, **kw),
                        NeutrinoElectronAnnihilation(idxs_in=(nu, nu), idxs_out=(0, 0), g=gs, **kw),
                    ]
            self.nu_ips = [nu_e, nu_x]
        self.set_reactions(reactions, observed=self.nu_ips)
        LOGGER.info(f"Initialized {len(self.process_list)} processes on {len(self.nu_ips)} species")


def _observed_dofs(reaction):
    """The reaction's |M|^2 over one state of its first in-leg's rate there: that species' states
    over its identical in-legs (g1 / count), so |M|^2 is the dof sum over every leg."""
    i = reaction.idxs_in
    return reaction.particles[i[0]].dofs / i.count(i[0])


def _flavours(particle):
    """The flavours a merged neutrino species holds: nu and nubar of each, one helicity (2 dofs)."""
    return particle.dofs / 2


class NuElectronTerm(am.NeffReaction):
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
        return _observed_dofs(self) * w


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
        return _observed_dofs(self) * w


class NuNuInteraction(am.NeffReaction):
    """Common nu-nu kinematics, all legs massless: |M|^2 = 8 G_F^2 (A s^2 + B u^2), u = -(s+t),
    summed over every leg's states (coefficients, from each species' flavours _flavours): its view
    at a species of n flavours gives one state's rate count/g |M|^2 there."""

    def coefficients(self):
        raise NotImplementedError

    def _n(self, k):
        return _flavours(self.particles[(self.idxs_in + self.idxs_out)[k]])

    def get_amplitude(self, p):
        p1, p2, p3, _ = p.unbind(dim=-2)
        s = 2.0 * minkowski_inner(p1, p2)  # (p1+p2)^2, massless pair
        t = -2.0 * minkowski_inner(p1, p3)  # (p1-p3)^2, both massless
        gf2, _ = self._comoving_couplings()  # massless: only the GF rescale
        a_s, a_u = self.coefficients()
        return 8.0 * gf2 * (a_s * s**2 + a_u * (s + t) ** 2)


class NeutrinoSelfInteraction(NuNuInteraction):
    """a a -> a a, every channel internal to one merged species of n flavours; sets the
    re-thermalization rate. One state's rate sums 2 same-flavour + (n - 1) distinct partners in s^2
    and 4 same-flavour + (n - 1) flavour changes in u^2, over g/2 = n of them (two in-legs)."""

    def coefficients(self):
        n = self._n(0)
        return n * (n + 1), 2 * n * (n + 1)


class NeutrinoCrossScattering(NuNuInteraction):
    """a b -> a b, elastic across the species split: one state of a sees n_b partner flavours in
    s^2 and u^2, over its g_a = 2 n_a states (and symmetrically from b)."""

    def coefficients(self):
        c = 2 * self._n(0) * self._n(1)
        return c, c


class NeutrinoFlavourAnnihilation(NuNuInteraction):
    """a a -> b b, flavour-changing nu_alpha nubar_alpha -> nu_beta nubar_beta: moves number and
    energy between the nu species; one state of a has n_b final flavours in u^2, over g_a/2 = n_a
    (two in-legs)."""

    def coefficients(self):
        return 0.0, self._n(0) * self._n(2)


class NeffATAO(NeffBathBase):
    """ATAO-(V,0) bath: the three eigen-occupations of H_eff as ordinary marched species.

    Layout [e=0, nu_1=1, nu_2=2, nu_3=3, photon=4] at dofs=2 each, species i = the i-th eigenvalue
    of H_eff in ascending order. The matrix kernels evaluate the full F = V diag(f) V^H at every leg
    and project the rate onto the observed species' own eigenvector, so the net term and the
    Patankar rate stay scalars and nothing below NeffBathBase needs an override. `self_potential`
    keeps H_eff's nu self-potential -y c_z rho_nu (nbe.pdf eq. 39, B21 eq. 2.4); FPV drop it.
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
        diagonal_partners=False,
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
        self.state = am.ATAOState(
            [self.particles[i] for i in nu_ips], self.frame, diagonal_partners=diagonal_partners
        )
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
                am.ATAONuSelf((nu, nu), (nu, nu), eigenstate=i, **kw),
                am.ATAONuPair((nu, nu), (nu, nu), eigenstate=i, **kw),
            ]
            if processes == "all":
                procs += [
                    am.ATAONuElectron((nu, em), (nu, em), eigenstate=i, **kw),
                    am.ATAONuAnnihilation((nu, nu), (em, em), eigenstate=i, **kw),
                ]
            for term in procs:
                self.add_term(nu, term)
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
