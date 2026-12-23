"""Bringmann et al. 2103.16572: real scalar phi1 (marched) and real scalar phi2 at the bath
temperature, constant |M|^2,
  transformation  phi1 phi2 <-> phi1 phi1   lambda_tr
  freeze-in       phi2 phi2 <-> phi1 phi1   lambda_fi
|M|^2 summed over every leg with 1/n! per identical legs: lambda_fi^2/4 and lambda_tr^2/2. A
coupling is a float, or a function of the condition row."""

from nbe.bath import Bath, ConstantAmplitude

PHI1, PHI2 = 0, 1


class SemiproductionBath(Bath):
    def __init__(self, particles, lambda_tr, lambda_fi, clock, madnis=None):
        super().__init__(particles, madnis=madnis, clock=clock)
        assert len(self.particles) == 2, "phi1 (marched) + phi2 (thermal)"
        assert self.particles[PHI1].dofs == 1 and self.particles[PHI2].dofs == 1, "real scalars"

        def squared_over(coupling, n):
            if callable(coupling):
                return lambda c: coupling(c) ** 2 / n
            return coupling**2 / n

        reactions = [
            ConstantAmplitude(
                (PHI1, PHI1), (PHI2, PHI2), self.particles, squared_over(lambda_fi, 4)
            ),
            ConstantAmplitude(
                (PHI1, PHI1), (PHI2, PHI1), self.particles, squared_over(lambda_tr, 2)
            ),
        ]
        self.set_reactions(reactions, observed=(PHI1,))
