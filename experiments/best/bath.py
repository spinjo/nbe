"""H=0 thermalization-in-a-box bath: dg/dt = y^2*C_phys, C_phys = integrand/(2E) (no Hubble).

Bath.get_collision_step_term always divides by get_hubble(), so pinning H=1 identically turns it
into the H=0 primitive RHS. BEST's collision convention is |M|^2 = coupling^2, flat, with NO
identical-particle symmetry divisor -- experiments/phi4 divides by one instead, so do not mix the
two; `multiplicity` carries BEST's rate factor here.
"""

import torch

from beans.bath import Bath, CollisionTerm
from beans.conditioning import ConditionPrior


class BestCollisionTerm(CollisionTerm):
    """Raises the per-leg |p| floor: f=g/y^2 diverges numerically as |p|->0 (a parametrization
    artifact -- the true f(0) is finite) and a 2->3 final state can put a leg near rest."""

    def __init__(self, *args, coupling=1.0, condition_prior=None, f_eval_floor=1e-2, **kwargs):
        super().__init__(*args, f_eval_floor=f_eval_floor, **kwargs)
        self.coupling = coupling
        self.condition_prior = condition_prior or ConditionPrior()

    def coupling_sq(self):
        """coupling^2 per outer row: a float without a coupling axis, else a (B, 1) column read off
        the LIVE prepared particle, so a row's coupling and its f are the same physical point."""
        if "coupling" not in self.condition_prior:
            return self.coupling**2
        factor = self.condition_prior.value("coupling", self.particles[0].condition)
        return self.coupling**2 * factor.reshape(-1, 1)

    def get_amplitude(self, p):
        s = p[..., 0, 0]  # (B, N) shape carrier
        return self.coupling_sq() * torch.ones_like(s), 0.0


class StaticBox(Bath):
    def get_hubble(self):
        condition = self.particles[0].condition
        return condition.new_ones(condition.shape[0], 1, 1)


class Elastic2to2(StaticBox):
    """BEST Fig 3: phi phi -> phi phi, |M|^2=coupling^2 flat. multiplicity counts phi on the pinned
    side, independent of |M|^2's symmetry convention."""

    def __init__(self, coupling, condition_prior=None, **kwargs):
        super().__init__(**kwargs)
        assert len(self.particles) == 1
        proc = BestCollisionTerm(
            idxs_in=(0, 0),
            idxs_out=(0, 0),
            particles=self.particles,
            coupling=coupling,
            condition_prior=condition_prior,
            multiplicity=2.0,
        )
        self.process_list = [proc]
        self.process_list_by_particle = {0: [proc]}


class Cannibal2to3(StaticBox):
    """BEST Fig 4: phi phi <-> phi phi phi, C = 2*C2 + 3*C3 (identical-particle decomposition, BEST
    Eq. 7): C2 observed on the 2-side, C3 on the 3-side. Both share |M|^2=coupling^2."""

    def __init__(self, coupling, condition_prior=None, **kwargs):
        super().__init__(**kwargs)
        assert len(self.particles) == 1
        c2 = BestCollisionTerm(
            idxs_in=(0, 0),
            idxs_out=(0, 0, 0),
            particles=self.particles,
            coupling=coupling,
            condition_prior=condition_prior,
            multiplicity=2.0,
        )
        c3 = BestCollisionTerm(
            idxs_in=(0, 0, 0),
            idxs_out=(0, 0),
            particles=self.particles,
            coupling=coupling,
            condition_prior=condition_prior,
            multiplicity=3.0,
        )
        self.process_list = [c2, c3]
        self.process_list_by_particle = {0: [c2, c3]}
