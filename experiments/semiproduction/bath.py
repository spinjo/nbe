"""Bringmann et al. 2103.16572: real scalar chi (marched) and real scalar psi at the bath temperature, constant |M|^2,
  transformation  chi psi <-> chi chi   lambda_tr
  freeze-in       psi psi <-> chi chi   lambda_fi
|M|^2 summed over every leg with 1/n! per identical legs: lambda_fi^2/4 and lambda_tr^2/2. A coupling is a float, or a
function of the condition row."""

from beans.bath import Bath, ConstantAmplitude

CHI, PSI = 0, 1


class SemiProductionBath(Bath):
    def __init__(self, particles, lambda_tr, lambda_fi, clock, madnis=None):
        super().__init__(particles, madnis=madnis, clock=clock)
        assert len(self.particles) == 2, "chi (marched) + psi (thermal)"
        assert self.particles[CHI].dofs == 1 and self.particles[PSI].dofs == 1, "real scalars"

        def sq(coupling, n):  # lambda^2 / n
            if callable(coupling):
                return lambda c: coupling(c) ** 2 / n
            return coupling**2 / n

        reactions = [
            ConstantAmplitude((CHI, CHI), (PSI, PSI), self.particles, sq(lambda_fi, 4)),
            ConstantAmplitude((CHI, CHI), (PSI, CHI), self.particles, sq(lambda_tr, 2)),
        ]
        self.set_reactions(reactions, observed=(CHI,))
