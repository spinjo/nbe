"""Collision operator for phi4 theory."""

import random

from beans.bath import Bath, CollisionTerm
from beans.logger import LOGGER
from experiments.phi4.amplitude import get_amp_NLO


def _align_lagged(eta, batchsize):
    """`eta` from the PREVIOUS prepare, aligned to a `batchsize`-row condition, or None when the two
    batches cannot be mapped onto each other. The march alternates B=1 with B=Ns, so a plain
    shape-equality test would reject every transition."""
    if eta.shape[0] in (1, batchsize):
        return eta  # equal, or a single row that broadcasts
    if batchsize == 1 and bool((eta == eta[0]).all()):
        return eta[:1]  # condition0.expand(Ns, -1): identical rows collapse exactly
    return None


def _lagged_self_energy_eta(particle, condition):
    """Source eta for the NLO thermal self-energy Pi = coupling * eta, detached.

    Pretrain sources the self-consistent equilibrium partner; the march lags the learned in-medium
    eta by one prepare (the lag vanishes at convergence), falling back to the partner before the
    first prepare and whenever the lagged rows cannot be aligned."""
    partner = particle.equilibrium_partner
    state = particle._state
    if not particle.use_equilibrium_self_energy and state is not None:
        eta = _align_lagged(particle.get_eta_density().detach(), condition.shape[0])
        if eta is not None:
            return eta
    if partner.eta_density is None or partner.eta_density.shape[0] != condition.shape[0]:
        partner.prepare(condition)
    return partner.get_eta_density().detach()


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
            p0 = self.particles[0]
            p0.set_self_energy_func(lambda: coupling * _lagged_self_energy_eta(p0, p0.condition))
            # the partner solves its OWN self-consistent thermal mass, so its n_eq/eta_equi
            # references sit at m_eff* and the pretrain self-energy source is exact
            partner = p0.equilibrium_partner
            partner.set_self_energy_func(lambda: coupling * partner.get_eta_density())

        self.process_list = [
            Phi4CollisionTerm(
                idxs_in=(0, 0),
                idxs_out=(0, 0),
                particles=self.particles,
                couplings={(0, 0): coupling},
                include_NLO=include_NLO,
                cfg_NLO=cfg_NLO,
            )
        ]
        self.process_list_by_particle = {0: list(self.process_list)}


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
            # Pi_i = sum_j coupling_ij * eta_j (in-medium tadpole, summed over the bath)
            for ip in range(len(self.particles)):

                def self_energy(ip=ip):
                    condition = self.particles[ip].condition
                    return sum(
                        self.couplings[(ip, j)] * _lagged_self_energy_eta(pj, condition)
                        for j, pj in enumerate(self.particles)
                    )

                self.particles[ip].set_self_energy_func(self_energy)
                # the partner keeps only the self term (an O(coupling) approximation that avoids a
                # coupled multi-species solve); the marched particles carry the full sum above
                partner = self.particles[ip].equilibrium_partner
                c_ii = self.couplings[(ip, ip)]
                partner.set_self_energy_func(
                    lambda partner=partner, c_ii=c_ii: c_ii * partner.get_eta_density()
                )

        # "self": (i,i)<->(i,i); "elastic": all (i,j)<->(i,j); "all": elastic + (i,i)<->(j,j)
        self.process_list = []
        self.process_list_by_particle = {i: [] for i in range(len(self.particles))}
        proc_kwargs = {
            "particles": self.particles,
            "couplings": self.couplings,
            "include_NLO": include_NLO,
            "cfg_NLO": cfg_NLO,
        }
        for i in range(len(self.particles)):
            for j in range(len(self.particles)):
                if processes == "self" and i != j:
                    continue
                proc = Phi4CollisionTerm(idxs_in=(i, j), idxs_out=(i, j), **proc_kwargs)
                self.process_list.append(proc)
                self.process_list_by_particle[i].append(proc)
                if processes == "all" and i != j:
                    proc = Phi4CollisionTerm(idxs_in=(i, i), idxs_out=(j, j), **proc_kwargs)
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
            self.process_type, self.idxa, self.idxb = "self", i1, i2
        elif i1 == i2 and i3 == i4:
            self.process_type, self.idxa, self.idxb = "annihilation", i1, i3
        elif i1 == i3 and i2 == i4 or i1 == i4 and i2 == i3:
            self.process_type, self.idxa, self.idxb = "scattering", i1, i2
        else:
            raise ValueError(
                f"Invalid process with idxs_in={self.idxs_in}, idxs_out={self.idxs_out}"
            )
        # 1/S! for identical FINAL-state particles, applied to the full amplitude; the /2's inside
        # get_amp_NLO are the separate loop symmetry factor for identical internal lines
        self.symmetry_factor = 2 if i3 == i4 else 1

    def get_amplitude(self, p):
        amp = self.couplings[(self.idxa, self.idxb)] ** 2
        if self.include_NLO:
            amp = amp + get_amp_NLO(
                p,
                self.process_type,
                self.couplings,
                self.particles,
                self.idxa,
                self.idxb,
                self.particles[self.idxs_in[0]].temperature ** 2,
                cfg_NLO=self.cfg_NLO,
            )
        return amp / self.symmetry_factor, 0.0  # slot 2 = the unused log-prob channel
