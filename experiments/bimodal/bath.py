"""Bath of 2611.25812: rho (index 0, learned f), phi (index 1: marched (T, mu) species or thermal at
the bath T) and psi (index 2, massless at the bath T, only beside a marched phi), all real scalars,
Maxwell-Boltzmann. Units T = 1, clock x = m_phi/T, masses x m/m_phi. Reactions, |M|^2 with 1/n! per
identical legs (2611 (A.1)), observed at rho (and phi when marched) by Bath.set_reactions:
  rho rho <-> phi            amp_decay / 2
  rho rho <-> rho rho rho    m23 / 12   (rho's views: 2 x 1/12 = 1/6 and 3 x 1/12 = 1/4)
  rho rho <-> rho rho        m22 / 4
  phi phi <-> psi psi        amp_annihilation / 4  (when phi is marched)
|M|^2 summed over every leg's states (all g = 1). A reaction at amplitude 0 is left out."""

import math

from beans.bath import ConstantAmplitude, RadiationBath, Reaction

RHO, PHI, PSI = 0, 1, 2


class ScaledAmplitude(Reaction):
    """|M|^2 = amplitude [GeV^power] x T^-power in T units, T = m_gev/x: a decay (power 2) or the
    dimension-five rho^5 contact term (power -2)."""

    def __init__(self, idxs_in, idxs_out, particles, amplitude, power, m_gev):
        super().__init__(idxs_in, idxs_out, particles)
        self.amplitude, self.power, self.m_gev = amplitude, power, m_gev

    def get_amplitude(self, p):
        t_gev = self.m_gev / math.exp(self.particles[0].logx)
        return self.amplitude * t_gev ** (-self.power)


class BimodalBath(RadiationBath):
    def __init__(self, particles, mP, gstar, m_gev, amp_decay, amp_annihilation, m23, m22,
                 phi_marched, madnis=None):
        super().__init__(particles, mP=mP, gstar=gstar, madnis=madnis)
        # rho, phi, psi | rho, thermal phi | rho alone (no decay)
        assert len(self.particles) == (3 if phi_marched else 2 if amp_decay > 0 else 1)

        def scaled(i, o, amp, power):
            return ScaledAmplitude(i, o, self.particles, amp, power, m_gev)

        reactions = []
        if amp_decay > 0:
            reactions.append(scaled((RHO, RHO), (PHI,), amp_decay / 2, 2))
        if m23 > 0:
            reactions.append(scaled((RHO, RHO), (RHO, RHO, RHO), m23 / 12, -2))
        if m22 > 0:
            reactions.append(ConstantAmplitude((RHO, RHO), (RHO, RHO), self.particles, m22 / 4))
        if phi_marched:
            reactions.append(
                ConstantAmplitude((PHI, PHI), (PSI, PSI), self.particles, amp_annihilation / 4)
            )
        self.set_reactions(reactions, observed=(RHO, PHI) if phi_marched else (RHO,))
