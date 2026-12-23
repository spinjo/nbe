"""H=0 thermalisation-in-a-box bath: dg/dt = y^2 * integrand/(2E), no Hubble.

BEST's |M|^2 = coupling^2 is the reaction's, its 1/n! included (BEST Eq. 7): phi^n_in <-> phi^n_out
observed at its n_in in-legs and its n_out out-legs gives n_in C_n_in + n_out C_n_out.
"""

from nbe.bath import Bath, CollisionTerm, Reaction
from nbe.particle import LearnedParticle


class StaticParticle(LearnedParticle):
    """T is constant in the H=0 box, so mass_T = m/T must stay fixed across the stepper's calls."""

    def set_logx(self, logx: float):
        super().set_logx(0.0)


class ThermalisationReaction(Reaction):
    def __init__(self, idxs_in, idxs_out, particles, coupling, condition_prior):
        super().__init__(idxs_in, idxs_out, particles)
        self.coupling = coupling
        self.condition_prior = condition_prior

    def get_amplitude(self, p):
        """coupling^2 at the live particle's condition rows, so a row's coupling and f agree."""
        if "coupling" not in self.condition_prior:
            return self.coupling**2
        factor = self.condition_prior.value("coupling", self.particles[0].condition)
        return self.coupling**2 * factor.reshape(-1, 1)


class StaticBox(Bath):
    """H=0 box: pinning get_hubble to 1 turns Bath's C/H into the primitive RHS."""

    def __init__(self, coupling, condition_prior, **kwargs):
        super().__init__(mP=None, mass0=None, **kwargs)
        assert len(self.particles) == 1
        reactions = [
            ThermalisationReaction(
                (0,) * n_in, (0,) * n_out, self.particles, coupling, condition_prior
            )
            for n_in, n_out in self.leg_counts
        ]
        self.add_views(reactions)
        for term in self.process_list:
            term.f_eval_floor = 1e-2  # f=g/y^2 blows up near rest, where 2->3 final states can land

    def add_views(self, reactions):
        self.set_reactions(reactions, observed=(0,))

    def get_hubble(self):
        condition = self.particles[0].condition
        return condition.new_ones(condition.shape[0], 1, 1)


class Elastic2to2(StaticBox):
    """BEST Fig 3: phi phi -> phi phi."""

    leg_counts = [(2, 2)]


class Cannibal2to3(StaticBox):
    """BEST Fig 4: phi phi <-> phi phi phi, C = 2*C2 + 3*C3, one reaction observed at both sides."""

    leg_counts = [(2, 3)]


class SideTerm(StaticBox):
    """n_in * C_{n_in} of phi^n_in <-> phi^n_out alone: the reaction observed at its in side."""

    def __init__(self, n_in, n_out, **kwargs):
        self.leg_counts = [(n_in, n_out)]
        super().__init__(**kwargs)

    def add_views(self, reactions):
        (reaction,) = reactions
        self.add_term(0, CollisionTerm(reaction, self.particles, 0))
