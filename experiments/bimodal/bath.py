"""Bath of 2611.25812: phi1 (learned f), phi2 (marched (T, mu)) and phi3 (massless at the bath T),
all real scalars with g = 1. Units T = 1, clock x = m_phi2/T. Reactions, |M|^2 with 1/n! per
identical legs (2611 (A.1)):
  phi1 phi1 <-> phi2            amp_decay / 2
  phi1 phi1 <-> phi1 phi1 phi1    m23 / 12   (phi1's views: 2 x 1/12 = 1/6 and 3 x 1/12 = 1/4)
  phi2 phi2 <-> phi3 phi3        amp_annihilation / 4
amp_decay 0: the handover bath, phi1 alone with its self-interaction."""

import math

from nbe.bath import ConstantAmplitude, RadiationBath, Reaction

PHI1, PHI2, PHI3 = 0, 1, 2


class ScaledAmplitude(Reaction):
    """|M|^2 = amplitude [GeV^power] x T^-power in T units, T = m_gev/x: a decay (power 2) or the
    dimension-five phi1^5 contact term (power -2)."""

    def __init__(self, idxs_in, idxs_out, particles, amplitude, power, m_gev):
        super().__init__(idxs_in, idxs_out, particles)
        self.amplitude, self.power, self.m_gev = amplitude, power, m_gev

    def get_amplitude(self, p):
        t_gev = self.m_gev / math.exp(self.particles[0].logx)
        return self.amplitude * t_gev ** (-self.power)


class BimodalBath(RadiationBath):
    def __init__(self, particles, mP, gstar, m_gev, amp_decay, amp_annihilation, m23, madnis=None):
        super().__init__(particles, mP=mP, gstar=gstar, madnis=madnis)
        with_phi2 = amp_decay > 0
        assert len(self.particles) == (3 if with_phi2 else 1)

        def scaled(i, o, amp, power):
            return ScaledAmplitude(i, o, self.particles, amp, power, m_gev)

        reactions = []
        if with_phi2:
            reactions.append(scaled((PHI1, PHI1), (PHI2,), amp_decay / 2, 2))
        if m23 > 0:
            reactions.append(scaled((PHI1, PHI1), (PHI1, PHI1, PHI1), m23 / 12, -2))
        if with_phi2:
            reactions.append(
                ConstantAmplitude((PHI2, PHI2), (PHI3, PHI3), self.particles, amp_annihilation / 4)
            )
        self.set_reactions(reactions, observed=(PHI1, PHI2) if with_phi2 else (PHI1,))
