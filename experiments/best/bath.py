"""H=0 thermalization-in-a-box bath: dg/dt = y^2 * integrand/(2E), no Hubble.

BEST's collision convention is |M|^2 = coupling^2, flat, with no identical-particle symmetry
divisor -- experiments/phi4 divides by one instead, so do not mix the two; here the multiplicity
carries BEST's rate factor.
"""

import torch

from beans.bath import Bath, CollisionTerm
from beans.particle import LearnedParticle


class StaticParticle(LearnedParticle):
    """T is constant in the H=0 box, so mass_T = m/T must stay fixed across the stepper's calls."""

    def set_logx(self, logx: float):
        super().set_logx(0.0)


class BestCollisionTerm(CollisionTerm):
    """Raises the per-leg |p| floor: f=g/y^2 diverges numerically as |p|->0 (a parametrization
    artifact -- the true f(0) is finite) and a 2->3 final state can put a leg near rest."""

    def __init__(self, idxs_in, idxs_out, particles, multiplicity, coupling, condition_prior):
        super().__init__(idxs_in, idxs_out, particles, multiplicity=multiplicity)
        self.f_eval_floor = 1e-2
        self.coupling = coupling
        self.condition_prior = condition_prior

    def get_amplitude(self, p):
        """coupling^2 per outer row, read off the live prepared particle so that a row's coupling
        and its f are the same physical point."""
        shape_carrier = torch.ones_like(p[..., 0, 0])  # (B, N)
        if "coupling" not in self.condition_prior:
            return self.coupling**2 * shape_carrier
        factor = self.condition_prior.value("coupling", self.particles[0].condition)
        return self.coupling**2 * factor.reshape(-1, 1) * shape_carrier


class StaticBox(Bath):
    """H=0 box: pinning get_hubble to 1 turns Bath's C/H into the primitive RHS. multiplicity is
    the incoming-leg count, BEST Eq. 7's identical-particle decomposition."""

    def __init__(self, coupling, condition_prior, **kwargs):
        super().__init__(**kwargs)
        assert len(self.particles) == 1
        self.process_list = [
            BestCollisionTerm(
                idxs_in=(0,) * n_in,
                idxs_out=(0,) * n_out,
                particles=self.particles,
                multiplicity=float(n_in),
                coupling=coupling,
                condition_prior=condition_prior,
            )
            for n_in, n_out in self.leg_counts
        ]
        self.process_list_by_particle = {0: self.process_list}

    def get_hubble(self):
        condition = self.particles[0].condition
        return condition.new_ones(condition.shape[0], 1, 1)


class Elastic2to2(StaticBox):
    """BEST Fig 3: phi phi -> phi phi."""

    leg_counts = [(2, 2)]


class Cannibal2to3(StaticBox):
    """BEST Fig 4: phi phi <-> phi phi phi, C = 2*C2 + 3*C3, C2 observed on the 2-side."""

    leg_counts = [(2, 3), (3, 2)]
