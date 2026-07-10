"""H=0 thermalization-in-a-box bath: dg/dt = y^2*C_phys, C_phys = integrand/(2E) (no Hubble).

Bath.get_collision_step_term always divides by get_hubble() (H*df/dlogx = integrand/(2E) in the
freeze-out clock). Pinning H=1 identically turns that into C/H = C_phys, exactly the H=0 primitive RHS
-- see BEST_BENCHMARK_PLAN.md sec. 2. No other beans/bath.py machinery needs touching."""

from beans.bath import Bath
from experiments.best.collisions import BestCollisionTerm


class StaticBox(Bath):
    def get_hubble(self):
        rho = self.particles[0].rho
        return rho.new_ones(rho.shape[0], 1, 1)


class Elastic2to2(StaticBox):
    """BEST Fig 3: phi phi -> phi phi, |M|^2=coupling^2 flat, multiplicity=2. The rate multiplicity is
    a factor separate from |M|^2's symmetry convention: BEST's solver scales the observed-phi rate by
    the count of phi on the pinned side (n_in_s=2 for this symmetric process, besthep.py's
    _compute_rates_vegas/_compute_rates_all_species) regardless of how |M|^2 is defined. Matches
    Cannibal2to3's multiplicity convention below (2 and 3)."""

    def __init__(self, coupling, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert len(self.particles) == 1
        proc = BestCollisionTerm(
            idxs_in=(0, 0),
            idxs_out=(0, 0),
            particles=self.particles,
            coupling=coupling,
            multiplicity=2.0,
        )
        self.process_list = [proc]
        self.process_list_by_particle = {0: [proc]}


class Cannibal2to3(StaticBox):
    """BEST Fig 4: phi phi <-> phi phi phi, C = 2*C2 + 3*C3 (identical-particle decomposition, BEST
    Eq. 7): C2 = observed on the 2-side (idxs_in=(0,0), idxs_out=(0,0,0), multiplicity 2), C3 = observed
    on the 3-side (idxs_in=(0,0,0), idxs_out=(0,0), multiplicity 3). Both share |M|^2=coupling^2."""

    def __init__(self, coupling, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert len(self.particles) == 1
        c2 = BestCollisionTerm(
            idxs_in=(0, 0),
            idxs_out=(0, 0, 0),
            particles=self.particles,
            coupling=coupling,
            multiplicity=2.0,
        )
        c3 = BestCollisionTerm(
            idxs_in=(0, 0, 0),
            idxs_out=(0, 0),
            particles=self.particles,
            coupling=coupling,
            multiplicity=3.0,
        )
        self.process_list = [c2, c3]
        self.process_list_by_particle = {0: [c2, c3]}
