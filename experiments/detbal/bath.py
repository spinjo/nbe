"""Collision operator for fixed-time systems."""

import math

from beans.bath import CollisionTerm
from beans.kinematics import UNIFORM_ANGLE_DENSITY


class SingleParticleBath(CollisionTerm):
    """One species scattering off itself, 2<->2, at fixed time: no logx clock, no Hubble.

    Both incoming legs are integrated, so this is the fully-integrated operator rather than a march
    term's one observed leg plus free partners. The base draw pins leg 1 along +z, which the
    integrand's rotation invariance makes exact, so only leg 1's own measure has to be added."""

    def __init__(self, particle):
        super().__init__(idxs_in=(0, 0), idxs_out=(0, 0), particles=[particle])
        self.particle = particle

    def prepare(self, condition):
        self.particle.prepare(condition)

    def get_collision_operator(self, nsamples):
        y1, log_prob_y1 = self.particle.sample_partner(nsamples=nsamples)
        p, det = self.sample_phase_space(nsamples, y1=y1)
        prob_y1 = (log_prob_y1.exp() * UNIFORM_ANGLE_DENSITY).clamp(min=self.tiny)
        energy = self.particle.get_energy(y1)
        det = det * y1**2 / ((2 * math.pi) ** 3 * 2 * energy) / prob_y1
        return self.get_amplitude(p) * self.get_Lambda(p)[0] * det

    def get_amplitude(self, p):
        # flat |M|^2 = 1, normalized by the analytic expectation without any cancellation
        expectation = self.particle.temperature**4 / (18432 * math.pi)
        expectation *= 4 if self.particle.is_boson else 1
        return 1 / expectation
