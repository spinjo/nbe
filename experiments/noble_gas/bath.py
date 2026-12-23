"""Noble gas in a flat box (2608.23022 App. E): N species under hard-sphere elastic
scattering, no Hubble."""

import math

from nbe.bath import Bath, Reaction


class HardSphere(Reaction):
    """a + b -> a + b, dsigma/dOmega = d_ab^2/4 in the CM frame: |M|^2 = 16 pi^2 s d_ab^2 at the
    NR s = (m_a + m_b)^2 (2608.23022 Eq. 74), / 2 for a = b (observed at both legs)."""

    def __init__(self, d_ab, idxs, particles):
        super().__init__(idxs, idxs, particles)
        s = sum(particles[i]._mass / particles[i].mass0 for i in idxs) ** 2
        self.amplitude = 16 * math.pi**2 * s * d_ab**2 / (2 if idxs[0] == idxs[1] else 1)

    def get_amplitude(self, p):
        return self.amplitude


class ElasticGas(Bath):
    """Every species scatters off every species, d_ab = (d_a + d_b)/2; get_hubble = 1 turns Bath's
    C/H into dg/dt."""

    def __init__(self, diameters, **kwargs):
        super().__init__(mP=None, mass0=None, **kwargs)
        n = len(self.particles)
        assert len(diameters) == n, f"{len(diameters)} diameters for {n} species"
        reactions = [
            HardSphere((diameters[a] + diameters[b]) / 2, (a, b), self.particles)
            for a in range(n)
            for b in range(a, n)
        ]
        self.set_reactions(reactions, observed=range(n))

    def get_hubble(self):
        condition = self.particles[0].condition
        return condition.new_ones(condition.shape[0], 1, 1)
