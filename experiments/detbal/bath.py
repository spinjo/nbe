import math

from beans.bath import CollisionTerm
from beans.kinematics import UNIFORM_ANGLE_DENSITY


class SingleParticleBath(CollisionTerm):
    """One species 2<->2 at fixed time, with both incoming legs integrated.

    sample_phase_space pins leg 1 along +z, exact by rotation invariance, so only leg 1's own
    measure is added here."""

    def __init__(self, particle):
        super().__init__(idxs_in=(0, 0), idxs_out=(0, 0), particles=[particle])
        self.particle = particle

    def get_collision_operator(self, nsamples):
        y1, log_prob_y1 = self.particle.sample(nsamples)
        p, det = self.sample_phase_space(nsamples, y1=y1)
        prob_y1 = (log_prob_y1.exp() * UNIFORM_ANGLE_DENSITY).clamp(min=self.tiny)
        energy = self.particle.get_energy(y1)
        det = det * y1**2 / ((2 * math.pi) ** 3 * 2 * energy) / prob_y1
        return self.get_amplitude(p) * self.get_Lambda(p)[0] * det

    def get_amplitude(self, p):
        # flat |M|^2 = 1, normalized by the massless unblocked loss rate
        expectation = self.particle.temperature**4 / (18432 * math.pi)
        expectation *= 4 if self.particle.is_boson else 1
        return 1 / expectation
