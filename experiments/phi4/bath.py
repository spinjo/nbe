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
    def __init__(self, coupling, *args, include_NLO=False, nlo_mc_samples=32, **kwargs):
        super().__init__(*args, **kwargs)
        assert len(self.particles) == 1
        self.self_energy_from_partner = False  # the pretrain sets it, read live by mass_shift
        p0 = self.particles[0]
        if include_NLO:
            p0.mass_shift = lambda: (
                coupling * _lagged_self_energy_eta(p0, p0.condition, self.self_energy_from_partner)
            )
            _bind_partner_self_energy(p0, coupling)

        self.process_list = [
            Phi4CollisionTerm(
                coupling,
                idxs_in=(0, 0),
                idxs_out=(0, 0),
                particles=self.particles,
                nlo_mc_samples=nlo_mc_samples if include_NLO else None,
            )
        ]
        self.process_list_by_particle = {0: list(self.process_list)}


class NParticles(Bath):
    def __init__(
        self, coupling_mean, coupling_std_rel, coupling_seed, *args, processes="all", **kwargs
    ):
        super().__init__(*args, **kwargs)
        assert processes in ["elastic", "all"], f"processes={processes} not supported"
        n = len(self.particles)

        couplings = {}
        rng = random.Random(coupling_seed)
        for i in range(n):
            for j in range(i, n):
                coupling = max(0, rng.gauss(coupling_mean, coupling_std_rel * coupling_mean))
                couplings[(i, j)] = couplings[(j, i)] = coupling

        # "elastic": all (i,j)<->(i,j); "all": elastic + (i,i)<->(j,j)
        self.process_list = []
        self.process_list_by_particle = {i: [] for i in range(n)}
        for i in range(n):
            for j in range(n):
                idxs = [((i, j), (i, j))]
                if processes == "all" and i != j:
                    idxs.append(((i, i), (j, j)))
                for idxs_in, idxs_out in idxs:
                    proc = Phi4CollisionTerm(
                        couplings[(i, j)],
                        idxs_in=idxs_in,
                        idxs_out=idxs_out,
                        particles=self.particles,
                    )
                    self.process_list.append(proc)
                    self.process_list_by_particle[i].append(proc)
        LOGGER.info(f"Initialized {len(self.process_list)} processes: {self.process_list}")


class Phi4CollisionTerm(CollisionTerm):
    def __init__(self, coupling, *args, nlo_mc_samples=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.coupling = coupling
        self.nlo_mc_samples = nlo_mc_samples  # None = LO; the NLO amplitude is single-species
        # 1/S! for identical final-state particles; the loop symmetry factor sits in get_amp_NLO
        self.symmetry_factor = 2 if self.idxs_out[0] == self.idxs_out[1] else 1

    def get_amplitude(self, p):
        amp = self.coupling**2
        if self.nlo_mc_samples is not None:
            particle = self.particles[0]
            mu2 = particle.temperature**2
            amp = amp + get_amp_NLO(p, particle, self.coupling, mu2, self.nlo_mc_samples)
        return amp / self.symmetry_factor
