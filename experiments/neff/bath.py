"""The Neff baths: learned neutrinos and the EM sector (e+- and photon at one T_EM), which marches
as one more species driven by the energy-balance source."""

import torch

from experiments.logger import LOGGER
from experiments.neff import adiabatic_mixing as am
from experiments.neff import mixing as mx
from experiments.neff.coupling import EnergyFluxCoupling
from nbe.bath import Bath, CollisionStepTerm, MomentSource
from nbe.kinematics import minkowski_inner


class NeffBathBase(EnergyFluxCoupling, Bath):
    """Shared Neff machinery: the weak-coupling constants, the EM energy-balance source
    and the neutrino -> EM energy-flux cache. Subclasses build the collision operator itself."""

    def __init__(self, *args, me, GF, **kwargs):
        super().__init__(*args, **kwargs)
        self.me = me
        self.GF = GF
        self.em_ip = 0  # the electron carries the EM sector, stepped by the energy-balance source
        self.electron = self.particles[self.em_ip]
        # the EM node's fluxes, drho/dlogx per control point: each neutrino's, plus a mixin's (X's)
        self._node_flux = {}
        self.nu_ips = []  # bath indices of the neutrino species, keys of _node_flux

    def coupling_source_ips(self):
        return tuple(self.nu_ips)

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
    def __init__(self, *args, processes, **kwargs):
        super().__init__(*args, **kwargs)
        assert processes in ("none", "electron", "all"), f"processes={processes}?"
        # layout [e, nu_e, nu_mu+nu_tau, photon]; every reaction listed once, observed at each nu
        # leg (Bath.set_reactions); the electron is the EM node's, never observed.
        # "electron": nu-e alone (the FortEPiaNO low-reheating ini); "none": em_only
        kw = {"particles": self.particles, "me": self.me, "GF": self.GF}
        reactions = []
        if processes != "none":
            nu_e, nu_x = 1, 2
            nunu = processes == "all"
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
    """Massless nu-nu kinematics, |M|^2 = 8 G_F^2 (A s^2 + B u^2) with u = -(s+t), summed over
    every leg's states; (A, B) from coefficients()."""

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
    """a a -> a a within one merged species of n flavours: one state's rate sums 2 same-flavour +
    (n - 1) other partners in s^2, 4 + (n - 1) in u^2, over g/2 = n of them (two in-legs)."""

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
    """a a -> b b (nu_alpha nubar_alpha -> nu_beta nubar_beta): one state of a has n_b final
    flavours in u^2, over g_a/2 = n_a (two in-legs)."""

    def coefficients(self):
        return 0.0, self._n(0) * self._n(2)


class NeffATAO(NeffBathBase):
    """ATAO-(V,0) bath, layout [e, nu_1, nu_2, nu_3, photon]: species i is H_eff's i-th eigenvalue
    (ascending), its rate the full-F kernel projected on its eigenvector. self_potential keeps the
    nu self-potential -y c_z rho_nu (2608.23022 eq. 39, B21 eq. 2.4); FPV drop it."""

    def __init__(
        self,
        *args,
        processes,
        dm2_21,
        inverted_ordering,
        dm2_3l_no,
        dm2_3l_io,
        sin2_th12,
        sin2_th13,
        sin2_th23,
        self_potential,
        diagonal_partners=False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        assert processes == "all", f"ATAO runs every process, not processes={processes}"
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
        }
        em = self.em_ip
        for i, nu in enumerate(nu_ips):  # every free nu leg samples the observed species' law
            procs = [
                am.ATAONuSelf((nu, nu), (nu, nu), eigenstate=i, **kw),
                am.ATAONuPair((nu, nu), (nu, nu), eigenstate=i, **kw),
                am.ATAONuElectron((nu, em), (nu, em), eigenstate=i, **kw),
                am.ATAONuAnnihilation((nu, nu), (em, em), eigenstate=i, **kw),
            ]
            for term in procs:
                self.add_term(nu, term)
        self.nu_ips = nu_ips
        LOGGER.info(
            f"Initialized ATAO: {len(self.process_list)} processes on {len(nu_ips)} species, "
            f"nu self-potential {'on' if self_potential else 'off'}"
        )
