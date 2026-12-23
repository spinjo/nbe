"""Template bath: a real scalar chi (index 0, evolved) and a real scalar psi (index 1, in
equilibrium at the bath temperature), coupled by -lambda/4 chi^2 psi^2, during radiation
domination at a constant gstar. Clock logx = ln(m_chi/T); masses in units of m_chi, comoving
momenta in units of the bath temperature."""

from nbe.bath import ConstantAmplitude, RadiationBath


class TemplateBath(RadiationBath):
    """|M|^2 with internal states summed and 1/n! per n identical legs on a side:
    chi chi <-> psi psi, |M|^2 = lambda^2 / 4 (a 1/2! on each side);
    chi psi <-> chi psi, |M|^2 = lambda^2.
    amplitude is lambda^2, mP the full Planck mass in units of m_chi."""

    def __init__(self, particles, mP, gstar, amplitude, madnis=None):
        super().__init__(particles, mP=mP, gstar=gstar, madnis=madnis)
        assert len(self.particles) == 2
        reactions = [
            ConstantAmplitude((0, 0), (1, 1), self.particles, amplitude / 4),
            ConstantAmplitude((0, 1), (0, 1), self.particles, amplitude),
        ]
        # each reaction once: the inverse process and both chi legs follow from it
        self.set_reactions(reactions, observed=(0,))
