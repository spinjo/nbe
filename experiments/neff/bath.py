"""Collision operator for the Neff system: a learned neutrino + a fixed-T equilibrium electron, coupled by
weak processes. The electron/photon temperature evolution and the N_eff observable are not yet wired."""

import math

from beans.bath import Bath, CollisionTerm
from beans.kinematics import minkowski_inner
from experiments.logger import LOGGER


class NeffNoMixing(Bath):
    def __init__(
        self,
        me=0.5110,
        GF=1.1664e-11,
        *args,
        processes="self",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        assert processes in ["self", "elastic", "all"], f"processes={processes} not supported"
        self.processes = processes
        self.electron = self.particles[0]
        self.couplings = {"me": me, "GF": GF}

        kwargs = {"particles": self.particles, **self.couplings}
        nue_nue = NeutrinoElectronScattering(**kwargs)
        nunu_ee = NeutrinoElectronAnnihilation(**kwargs)
        nunu_nunu = NeutrinoSelfInteraction(**kwargs)
        self.process_list = [nunu_nunu]
        if processes in ["elastic", "all"]:
            self.process_list += [nue_nue]
        if processes == "all":
            self.process_list += [nunu_ee]
        self.process_list_by_particle = {0: [], 1: self.process_list}

        LOGGER.info(f"Initialized {len(self.process_list)} processes: {self.process_list}")

    def get_hubble(self):
        # Bath.get_hubble plus the photon energy density pi^2/15 * T_EM^4 (no bath particle for the photon)
        rho = self.particles[0].rho
        x = math.exp(self.particles[0]._logx) * rho.new_ones(rho.shape[0]).view(-1, 1, 1)
        mP = (self.mP * x / self.mass0).clamp(min=self.tiny)
        grav = 1 / mP**2
        rho_total = 0.0
        for particle in self.particles:
            rho_total += particle.get_energy_density().view(-1, 1, 1)
        T_EM = self.electron.get_temperature()
        rho_total = rho_total + math.pi**2 / 15 * T_EM.view(-1, 1, 1) ** 4
        hubble = (8 * math.pi / 3 * grav * rho_total).clamp(min=self.tiny).sqrt()
        return hubble


class NeffCollisionTerm(CollisionTerm):
    def __init__(self, *args, me, GF, **kwargs):
        super().__init__(*args, **kwargs)
        self.me = me
        self.GF = GF


class NeutrinoElectronScattering(NeffCollisionTerm):
    def __init__(self, **kwargs):
        super().__init__(
            idxs_in=(1, 0),
            idxs_out=(1, 0),
            **kwargs,
        )

    def get_amplitude(self, p):
        p1, p2, p3, p4 = p.unbind(dim=-2)
        p1_p2 = minkowski_inner(p1, p2)
        p1_p3 = minkowski_inner(p1, p3)
        p1_p4 = minkowski_inner(p1, p4)
        p2_p3 = minkowski_inner(p2, p3)
        p3_p4 = minkowski_inner(p3, p4)

        amplitude = 8 * self.GF**2 * (p1_p4 * p2_p3 + p1_p2 * p3_p4 - self.me**2 * p1_p3)
        return amplitude, 0.0


class NeutrinoElectronAnnihilation(NeffCollisionTerm):
    def __init__(self, **kwargs):
        super().__init__(
            idxs_in=(1, 1),
            idxs_out=(0, 0),
            **kwargs,
        )

    def get_amplitude(self, p):
        p1, p2, p3, p4 = p.unbind(dim=-2)
        p1_p2 = minkowski_inner(p1, p2)
        p1_p3 = minkowski_inner(p1, p3)
        p1_p4 = minkowski_inner(p1, p4)
        p2_p3 = minkowski_inner(p2, p3)
        p2_p4 = minkowski_inner(p2, p4)

        amplitude = 8 * self.GF**2 * (p1_p4 * p2_p3 + p1_p3 * p2_p4 + self.me**2 * p1_p2)
        return amplitude, 0.0


class NeutrinoSelfInteraction(NeffCollisionTerm):
    def __init__(self, **kwargs):
        super().__init__(
            idxs_in=(1, 1),
            idxs_out=(1, 1),
            **kwargs,
        )

    def get_amplitude(self, p):
        p1, p2, p3, p4 = p.unbind(dim=-2)
        p1_p2 = minkowski_inner(p1, p2)
        p3_p4 = minkowski_inner(p3, p4)

        amplitude = 32 * self.GF**2 * p1_p2 * p3_p4
        return amplitude, 0.0
