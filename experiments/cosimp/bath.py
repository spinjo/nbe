"""Electrophilic Co-SIMP bath (2002.04038): chi (index 0; chi and chibar merged, g = 2) against
one electron species (index 1; e-+e+, 4 dofs, Maxwell-Boltzmann at the photon T, not marched).
Units T = 1, chi mass z = M/T, mP = M_Pl/M."""

import math

from beans.bath import ConstantAmplitude, RadiationBath, Reaction
from beans.particle import EquilibriumParticle

from . import reference


class Electron(EquilibriumParticle):
    """e-+e+ at the photon T with mu = T ln xi(T) (reference.log_electron_fugacity): the pairs
    plus the eta asymmetry."""

    def __init__(self, m_gev, **kwargs):
        super().__init__(
            mass=reference.ME / m_gev, mass0=1.0, temperature=1.0, dofs=reference.DOFS_E,
            statistics="boltzmann", **kwargs
        )
        self.m_gev = m_gev
        self.log_xi = 0.0

    def set_logx(self, logx):
        super().set_logx(logx)
        self.log_xi = reference.log_electron_fugacity(self.m_gev / math.exp(self.logx))

    def get_chemical_potential(self):
        return self.condition.new_full((self.condition.shape[0],), self.log_xi)


class ChiChiE(Reaction):
    """chi chi e -> chibar e from chi^3 ebar e / Lambda^2: Sum|M|^2 = c (4 m_e^2 - t) / 2, t of the
    electron legs, c = reference.amplitude_coefficient, 1/2 for the identical chi pair; observed at
    the two chi in-legs and the chibar out-leg (the old hand multiplicities 1 and 1/2)."""

    def __init__(self, particles, coefficient, m_gev):
        super().__init__((0, 0, 1), (0, 1), particles)
        self.e_in, self.e_out = 2, 4
        self.coefficient, self.m_gev = coefficient, m_gev

    def get_amplitude(self, p):
        z = math.exp(self.particles[0].logx)
        me = reference.ME / self.m_gev * z
        q = p[..., self.e_in, :] - p[..., self.e_out, :]
        t = q[..., 0].square() - q[..., 1:].square().sum(-1)
        scale = self.coefficient * (self.m_gev / z) ** 4  # GeV^4 -> T units
        return scale * (4 * me * me - t) / 2


class CosimpBath(RadiationBath):
    """chi chi e <-> chibar e, plus chi chi <-> chi chi at the constant self_amplitude (the
    per-view weight: |M|^2 = self_amplitude / 2 at count 2; no term at 0). Only chi is marched."""

    def __init__(self, particles, mP, gstar, coefficient, m_gev, self_amplitude=0.0, madnis=None):
        super().__init__(particles, mP=mP, gstar=gstar, madnis=madnis)
        assert len(self.particles) == 2
        reactions = [ChiChiE(self.particles, coefficient, m_gev)]
        if self_amplitude > 0:
            reactions.append(ConstantAmplitude((0, 0), (0, 0), self.particles, self_amplitude / 2))
        self.set_reactions(reactions, observed=(0,))
