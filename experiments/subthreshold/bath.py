"""Sub-threshold scalar bath of 2103.01944 Eq. (28): phi1 (index 0, learned, or a (T, mu) species
for the variants eq_mu and eq_muT) and phi2 (index 1) in equilibrium with the SM at tau(a),
mu = 0. Clock logx = ln x_clock, x_clock = x0 a, momenta comoving in T_ref/a
(experiments.gstar.SMClock)."""

import math

from nbe.bath import Bath, ConstantAmplitude
from nbe.particle import EquilibriumParticle


def partner_scalar(r, clock, mb, r_of=None):
    """phi2 at the SM temperature tau(a), mu = 0: a real scalar of mass r x_clock, Bose, or
    Maxwell-Boltzmann with mb. r_of (r per condition row) gives each row the mass r(c) x_clock
    through the m^2 shift x^2 (r(c)^2 - r^2)."""
    statistics = "boltzmann" if mb else "bose"
    partner = EquilibriumParticle(mass=r, mass0=1.0, temperature=1.0, dofs=1, statistics=statistics)
    partner.clock = clock
    if r_of is not None:
        partner.mass_shift = lambda: (
            math.exp(2 * partner.logx) * (r_of(partner.condition).reshape(-1) ** 2 - r**2)
        )
    return partner


class SubthresholdBath(Bath):
    """From -lambda/4 phi1^2 phi2^2, |M|^2 with 1/n! per identical legs:
    phi1 phi1 <-> phi2 phi2, |M|^2 = lambda^2 / 4 (observed at both phi1: lambda^2 / 2);
    phi1 phi2 <-> phi1 phi2, |M|^2 = lambda^2.
    lam is a float, or a callable giving the coupling per row of the condition."""

    def __init__(self, particles, lam, clock, madnis=None):
        super().__init__(particles, madnis=madnis, clock=clock)
        assert len(self.particles) == 2
        if callable(lam):
            ann, el = (lambda c: lam(c) ** 2 / 4), (lambda c: lam(c) ** 2)
        else:
            ann, el = lam**2 / 4, lam**2
        reactions = [
            ConstantAmplitude((0, 0), (1, 1), self.particles, ann),
            ConstantAmplitude((0, 1), (0, 1), self.particles, el),
        ]
        self.set_reactions(reactions, observed=(0,))
