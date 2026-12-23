"""Bath of 1910.01549: psi1, the triplet psi2 and their SM partners at the bath temperature, one
reaction per process of processes.processes. Masses are in units of the clock mass m, per
condition row under the box; the amplitudes take GeV."""

import math

import torch

from nbe.bath import Bath, Reaction
from nbe.kinematics import minkowski_inner
from nbe.particle import EquilibriumParticle

from . import amplitudes as amp
from .processes import DARK, STATE_OF, names, processes, species_of


def _ln_n_eq(M, T):
    """MB ln n_eq per state up to a constant, and its d / dM."""
    z = M / T
    k1e = torch.special.scaled_modified_bessel_k1(z)
    k2e = torch.special.scaled_modified_bessel_k0(z) + 2 * k1e / z
    return 2 * M.log() + k2e.log() - z, -k1e / (k2e * T)


class Psi2Sector:
    """The triplet psi2 as one species in internal chemical equilibrium: its states share one mu,
    and the species sits at the mass M_eff with g_psi2 n_eq(M_eff) = sum_s g_s n_eq(M_s). M_of:
    psi2_0's mass, T_of: the bath T, both GeV."""

    def __init__(self, M_of, T_of, psi2_split):
        self.M_of, self.T_of, self.psi2_split = M_of, T_of, bool(psi2_split)

    def states(self, condition):
        """name -> (mass [GeV], dofs), amplitudes.psi2_species on the rows of condition."""
        M0 = torch.as_tensor(self.M_of(condition), dtype=torch.float64, device=condition.device)
        return amp.psi2_species(M0, self.psi2_split)

    def mass(self, condition, logx):
        """M_eff [GeV], (B,) or 0-d."""
        states = self.states(condition)
        if len(states) == 1:
            return states["psi2"][0]
        M0 = states["psi2_0"][0]
        T = torch.as_tensor(self.T_of(logx, condition), dtype=M0.dtype, device=M0.device)
        ln0 = _ln_n_eq(M0, T)[0]
        target = torch.logsumexp(
            torch.stack(
                [math.log(g / amp.G_PSI2) + _ln_n_eq(M, T)[0] - ln0 for M, g in states.values()]
            ),
            0,
        )
        M = M0
        for _ in range(4):  # Newton on ln n_eq(M) - ln n_eq(M0) = target
            ln, slope = _ln_n_eq(M, T)
            M = M - (ln - ln0 - target) / slope
        return M


class Psi2State(EquilibriumParticle):
    """One state of a split psi2 at the bath T: its own mass, and psi2's mu read off psi2's head (no
    gradient)."""

    def __init__(self, psi2, clock, **kwargs):
        super().__init__(mass0=1.0, temperature=1.0, statistics=amp.DARK_STATISTICS, **kwargs)
        self._psi2 = (psi2,)  # a tuple, so psi2 is not a submodule
        self.clock = clock

    @torch.no_grad()
    def get_chemical_potential(self):
        psi2 = self._psi2[0]
        mass, T = psi2.constants_at(self.logx, self.condition)
        return psi2._T_mu_from_params(psi2.net(self.condition), mass, T)[1]


def partner(name, clock, m_gev, mb):
    """The SM partner `name` of amplitudes.PARTNERS at the bath T, its mass in units of m_gev;
    Maxwell-Boltzmann with mb. Its dofs only label it: H runs on g*."""
    statistics, mass, dofs = amp.PARTNERS[name]
    particle = EquilibriumParticle(
        mass0=1.0,
        temperature=1.0,
        statistics="boltzmann" if mb else statistics,
        mass=mass / m_gev,
        dofs=dofs,
    )
    particle.clock = clock
    return particle


def rows(value, condition):
    """A float, or value(condition) per row."""
    return value(condition) if callable(value) else value


def set_row_mass(particle, m_of, M_of):
    """Give a species and its n_eq partner the mass M_of(condition, logx) / m per row, as a
    mass_shift."""
    for p in (particle, particle.equilibrium_partner):
        if p is not None:
            base = float(p._mass) / float(p.mass0)
            p.mass_shift = lambda p=p, base=base: (
                math.exp(2 * p.logx)
                * ((M_of(p.condition, p.logx) / rows(m_of, p.condition)) ** 2 - base**2)
            )
            p.constants_per_row = True


class Term(Reaction):
    """One process a b -> c d as a reaction: the spin-summed |M|^2 times its multiplicity, / 2
    for identical in-states. m_of (the clock mass, GeV) and theta are floats or functions of the
    condition row."""

    def __init__(self, process, particles, index, m_of, theta):
        a, b, c, d = (index[name] for name in process.legs)
        super().__init__((a, b), (c, d), particles)
        self.process, self.m_of, self.theta = process, m_of, theta
        self.factor = process.multiplicity / (2 if a == b else 1)
        self.psi1 = particles[index["psi1"]]
        states = [n for n in index if n in STATE_OF] or ["psi2"]
        self.dark = {n: particles[index[n]] for n in ("psi1", *states)}
        self.per_row = callable(m_of) or any(p.mass_shift is not None for p in self.dark.values())
        self.msq = (
            None
            if self.per_row
            else process.msq({n: m_of * p._mass / p.mass0 for n, p in self.dark.items()})
        )

    def __repr__(self):
        a, b, c, d = self.process.legs
        return f"{a} {b} -> {c} {d}"

    def _gev(self):
        """GeV per momentum unit: a float, or (B, 1) per row."""
        m = rows(self.m_of, self.psi1.condition)
        return (m.reshape(-1, 1) if torch.is_tensor(m) else m) / math.exp(self.psi1.logx)

    def get_amplitude(self, p):
        a, b, c, d = p.unbind(-2)
        gev = self._gev()
        q = a - (c, d)[self.process.t_leg - 2]
        s, t = minkowski_inner(a + b, a + b) * gev**2, minkowski_inner(q, q) * gev**2
        msq = self.msq
        if self.per_row:  # the prepared masses the kinematics read
            msq = self.process.msq(
                {n: particle.mass.reshape(-1, 1) * gev for n, particle in self.dark.items()}
            )
        out = self.factor * msq(s, t)
        if not self.process.mixing:
            return out
        theta = rows(self.theta, self.psi1.condition)
        return (theta.reshape(-1, 1) if torch.is_tensor(theta) else theta) ** 2 * out


class CoscatteringBath(Bath):
    """particles in processes.names' order; one Term per process, observed at psi1 and psi2's
    states."""

    def __init__(self, particles, clock, m_of, theta, madnis=None, **setup):
        super().__init__(particles, madnis=madnis, clock=clock)
        procs = processes(**setup)
        index = {name: i for i, name in enumerate(names(procs))}
        assert len(self.particles) == len(index), (len(self.particles), list(index))
        reactions = [Term(process, self.particles, index, m_of, theta) for process in procs]
        species = {index[n]: index[species_of(n)] for n in index}
        self.set_reactions(reactions, observed=[index[n] for n in DARK], species=species)
