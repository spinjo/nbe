"""Collision operator for simple Neff system."""

import math

import torch

from beans.bath import Bath, CollisionTerm
from beans.kinematics import minkowski_inner
from experiments.logger import LOGGER


class NeffNoMixing(Bath):
    def __init__(
        self,
        me=0.5110,
        GF=1.1664e-11,
        sin2thetaW=0.22305,
        *args,
        processes="self",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        assert processes in ["self", "elastic", "all"], f"processes={processes} not supported"
        self.processes = processes
        self.electron = self.particles[0]
        self.couplings = {"me": me, "GF": GF, "sin2thetaW": sin2thetaW}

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

    def get_dTdx_residual(self, cache: str = "default"):
        hubble, x = self.get_hubble_x(cache=cache)
        T_EM = self.electron.get_temperature(cache=cache)
        dT_EM_dlogx = self.get_dT_dlogx(cache=cache)
        rho_e = self.electron.get_energy_density(cache=cache)
        n_e = self.electron.get_number_density(cache=cache)
        Fdeg_e = self.electron.get_Fdeg(cache=cache)

        prefactor = 15 * T_EM / hubble
        denominator = (
            4 * math.pi**2 * T_EM**5 + 15 * rho_e
        )  # TODO: T_EM**5?; implement xi moment (and Fdeg)
        bracket = hubble * self.coupling["me"] ** 2 * n_e * Fdeg_e
        if self.process in ["elastic", "all"]:
            collision = 0.0
            bracket = bracket - 6 * T_EM * collision

        residual = dT_EM_dlogx - prefactor * bracket / denominator
        return residual

    def get_dT_dlogx(self, cache: str = "default"):
        logx0 = self.electron.cache[cache]["x"].log().detach()

        def fwd(logx):
            self.electron.fill_cache(logx.exp(), cache="dT_dx")
            return self.electron.temperature(cache="dT_dx")

        _, dT_dlogx = torch.func.jvp(fwd, (logx0,), (torch.ones_like(logx0),))
        self.electron.clear_cache(cache="dT_dx")
        return dT_dlogx

    def get_hubble_x(self, cache: str = "default"):
        # overwrite to include photon contribution
        x = self.particles[0].cache[cache]["x"].view(-1, 1, 1, 1)
        mP = (self.mP * x / self.mass0).clamp(min=self.tiny)
        grav = 1 / mP**2
        rho_total = 0.0
        for particle in self.particles:
            rho_total += particle.get_energy_density(cache).view(-1, 1, 1, 1)

        # manually add photon contribution
        T_EM = self.electron.get_temperature(cache=cache)
        rho_total = rho_total + math.pi**2 / 15 * T_EM**4

        hubble = (8 * math.pi / 3 * grav * rho_total).clamp(min=self.tiny).sqrt()
        return hubble, x


class NeffCollisionTerm(CollisionTerm):
    def __init__(self, *args, me, GF, sin2thetaW, **kwargs):
        super().__init__(*args, **kwargs)
        self.me = me
        self.GF = GF
        gV = 2 * sin2thetaW - 0.5
        gA = -0.5
        self.gL = gV + gA
        self.gR = gV - gA


class NeutrinoElectronScattering(NeffCollisionTerm):
    def __init__(self, **kwargs):
        super().__init__(
            idxs_in=(1, 0),
            idxs_out=(1, 0),
            **kwargs,
        )

    def get_amplitude(self, p, cache: str = "default"):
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

    def get_amplitude(self, p, cache: str = "default"):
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

    def get_amplitude(self, p, cache: str = "default"):
        p1, p2, p3, p4 = p.unbind(dim=-2)
        p1_p2 = minkowski_inner(p1, p2)
        p3_p4 = minkowski_inner(p3, p4)

        amplitude = 32 * self.GF**2 * p1_p2 * p3_p4
        return amplitude, 0.0
