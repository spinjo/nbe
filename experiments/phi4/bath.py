"""Collision operator for phi4 theory."""

import math

from nbe.bath import Bath, Reaction


class SingleParticle(Bath):
    def __init__(self, coupling, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert len(self.particles) == 1
        reaction = Phi4Reaction(coupling, idxs_in=(0, 0), idxs_out=(0, 0), particles=self.particles)
        self.set_reactions([reaction], observed=(0,))


class Phi4Reaction(Reaction):
    def __init__(self, coupling, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.coupling = coupling
        # 1/n! per identical legs on each side
        self.symmetry_factor = math.prod(
            math.factorial(side.count(i))
            for side in (self.idxs_in, self.idxs_out)
            for i in set(side)
        )

    def get_amplitude(self, p):
        return self.coupling**2 / self.symmetry_factor
