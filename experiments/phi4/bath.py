"""Collision operator for phi4 theory."""

import random

from beans.bath import Bath, CollisionTerm
from experiments.logger import LOGGER
from experiments.phi4.amplitude import get_amp_NLO


def _align_lagged(eta, batchsize):
    """`eta` from the previous prepare, aligned to a `batchsize`-row condition, or None when the two
    batches cannot be mapped onto each other. The march alternates B=1 with B=Ns."""
    if eta.shape[0] in (1, batchsize):
        return eta  # equal, or a single row that broadcasts
    if batchsize == 1 and bool((eta == eta[0]).all()):
        return eta[:1]  # condition0.expand(Ns, -1): identical rows collapse exactly
    return None


def _lagged_self_energy_eta(particle, condition, self_energy_from_partner=False):
    """Detached source eta for the NLO thermal self-energy Pi = coupling * eta: the learned
    in-medium eta lagged by one prepare, falling back to the equilibrium partner under
    self_energy_from_partner (the pretrain), before the first prepare, and whenever the lagged rows
    cannot be aligned."""
    if not self_energy_from_partner and particle._state is not None:
        eta = _align_lagged(particle.get_eta_density().detach(), condition.shape[0])
        if eta is not None:
            return eta
    partner = particle.equilibrium_partner
    if partner.eta_density is None or partner.eta_density.shape[0] != condition.shape[0]:
        partner.prepare(condition)
    return partner.get_eta_density().detach()


def _solve_thermal_mass(particle):
    """Self-consistent m^2 = m_vac^2 + Pi(eta_eq(m)), by damped fixed-point on the exact eta_eq."""
    omega, tol = 0.5, 1e-12
    temperature = particle.get_temperature().unsqueeze(-1)
    chem_pot = particle.get_chemical_potential().unsqueeze(-1)
    mass = particle.get_mass(vacuum=True)
    for _ in range(50):
        # eta_eq at the trial mass, scratch state read back by the mass_shift closure
        particle.eta_density = particle._get_equi_moments(
            temperature=temperature, chemical_potential=chem_pot, mass=mass.unsqueeze(-1)
        )[0]
        update = (1 - omega) * mass + omega * particle.get_mass()
        converged = (update - mass).abs().max() <= tol * mass.abs().clamp(min=tol).max()
        mass = update
        if converged:
            break
    return mass


def _bind_partner_self_energy(particle, coupling):
    """The equilibrium partner solves its own self-consistent thermal mass, so its n_eq/eta_equi
    references sit at m_eff* and the pretrain self-energy source is exact."""
    partner = particle.equilibrium_partner
    partner.mass_shift = lambda: coupling * partner.get_eta_density()
    partner.mass_solver = _solve_thermal_mass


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
        self.self_energy_from_partner = False  # the pretrain sets it, read live by mass_shift

        if include_NLO:
            p0 = self.particles[0]
            p0.mass_shift = lambda: coupling * _lagged_self_energy_eta(
                p0, p0.condition, self.self_energy_from_partner
            )
            _bind_partner_self_energy(p0, coupling)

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
        self.self_energy_from_partner = False  # the pretrain sets it, read live by mass_shift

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
                        self.couplings[(ip, j)]
                        * _lagged_self_energy_eta(pj, condition, self.self_energy_from_partner)
                        for j, pj in enumerate(self.particles)
                    )

                self.particles[ip].mass_shift = self_energy
                # only the self term: an O(coupling) approximation that avoids a coupled solve
                _bind_partner_self_energy(self.particles[ip], self.couplings[(ip, ip)])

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
        elif (i1 == i3 and i2 == i4) or (i1 == i4 and i2 == i3):
            self.process_type, self.idxa, self.idxb = "scattering", i1, i2
        else:
            raise ValueError(
                f"Invalid process with idxs_in={self.idxs_in}, idxs_out={self.idxs_out}"
            )
        # 1/S! for identical final-state particles, applied to the full amplitude; the /2's inside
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
        return amp / self.symmetry_factor
