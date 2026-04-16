"""Collision operator for phi4 theory."""

import random

import torch

from beans.bath import Bath, CollisionTerm
from experiments.logger import LOGGER
from experiments.phi4.amplitude import get_amp_NLO


class SingleParticle(Bath):
    def __init__(
        self,
        coupling,
        *args,
        include_NLO=False,
        cfg_NLO=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        assert len(self.particles) == 1

        if include_NLO:

            def thermal_mass(cache: str = "default"):
                return coupling * self.particles[0].get_eta_density(cache=cache).detach()

            self.particles[0].set_thermal_mass_func(thermal_mass)

        self.process_list = []
        self.process_list_by_particle = {0: []}
        process = Phi4CollisionTerm(
            idxs_in=(0, 0),
            idxs_out=(0, 0),
            particles=self.particles,
            couplings={(0, 0): coupling},
            include_NLO=include_NLO,
            cfg_NLO=cfg_NLO,
        )
        self.process_list.append(process)
        self.process_list_by_particle[0].append(process)


class NParticles(Bath):
    def __init__(
        self,
        coupling_mean,
        coupling_std_rel,
        coupling_seed,
        *args,
        include_NLO=False,
        cfg_NLO=None,
        processes="all",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        assert processes in ["self", "elastic", "all"], f"processes={processes} not supported"

        self.couplings = {}
        rng = random.Random(coupling_seed)
        for i in range(len(self.particles)):
            for j in range(i, len(self.particles)):
                coupling = max(0, rng.gauss(coupling_mean, coupling_std_rel * coupling_mean))
                self.couplings[(i, j)] = coupling
                self.couplings[(j, i)] = coupling

        if include_NLO:
            for ip, particle in enumerate(self.particles):

                def thermal_mass(cache: str = "default", ip=ip):
                    contributions = []
                    for j in range(len(self.particles)):
                        coupling = self.couplings[(ip, j)]
                        eta = self.particles[j].get_eta_density(cache=cache).detach()
                        contributions.append(coupling * eta)
                    return sum(contributions)

                particle.set_thermal_mass_func(thermal_mass)

        self.process_list = []
        self.process_list_by_particle = {i: [] for i in range(len(self.particles))}
        kwargs = {
            "particles": self.particles,
            "couplings": self.couplings,
            "include_NLO": include_NLO,
            "cfg_NLO": cfg_NLO,
        }
        for i in range(len(self.particles)):
            for j in range(len(self.particles)):
                if processes == "self" and i != j:
                    continue
                idxs_in, idxs_out = (i, j), (i, j)
                proc = Phi4CollisionTerm(idxs_in=idxs_in, idxs_out=idxs_out, **kwargs)
                self.process_list.append(proc)
                self.process_list_by_particle[i].append(proc)
                if processes == "all" and i != j:
                    idxs_in, idxs_out = (i, i), (j, j)
                    proc = Phi4CollisionTerm(idxs_in=idxs_in, idxs_out=idxs_out, **kwargs)
                    self.process_list.append(proc)
                    self.process_list_by_particle[i].append(proc)
        LOGGER.info(f"Initialized {len(self.process_list)} processes: {self.process_list}")


class Phi4CollisionTerm(CollisionTerm):
    def __init__(self, couplings, include_NLO, cfg_NLO, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.couplings = couplings
        self.include_NLO = include_NLO
        self.cfg_NLO = cfg_NLO

        i1, i2 = self.idxs_in
        i3, i4 = self.idxs_out
        if i1 == i2 == i3 == i4:
            self.amp_kwargs = {"process_type": "self", "idxa": i1, "idxb": i2}
        elif i1 == i2 and i3 == i4:
            self.amp_kwargs = {"process_type": "annihilation", "idxa": i1, "idxb": i3}
        elif i1 == i3 and i2 == i4 or i1 == i4 and i2 == i3:
            self.amp_kwargs = {"process_type": "scattering", "idxa": i1, "idxb": i2}
        else:
            raise ValueError(
                f"Invalid process with idxs_in={self.idxs_in}, idxs_out={self.idxs_out}"
            )

    def get_amplitude(self, p, cache="default"):
        i1, i2 = self.idxs_in
        i3, i4 = self.idxs_out

        idxa, idxb = self.amp_kwargs["idxa"], self.amp_kwargs["idxb"]
        process_type = self.amp_kwargs["process_type"]
        symmetry_factor = 2 if i3 == i4 else 1

        coupling = self.couplings[(idxa, idxb)]
        amp_LO = coupling**2 / symmetry_factor
        if self.include_NLO:
            mu2 = self.particles[i1].temperature ** 2
            amp_NLO, log_prob = get_amp_NLO(
                p,
                process_type,
                self.couplings,
                self.particles,
                idxa,
                idxb,
                mu2,
                cache,
                cfg_NLO=self.cfg_NLO,
            )
            assert torch.isfinite(amp_NLO).all()
        else:
            amp_NLO = 0.0
            log_prob = 0.0
        return amp_LO + amp_NLO, log_prob
