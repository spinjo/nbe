"""LearnedParticle pinned to a fixed clock: the H=0 static-box march has no logx (T is constant), but
the stepper still calls set_logx(t) once per step -- override it to a no-op so mass_T=m/T stays fixed."""

from beans.particle import LearnedParticle


class StaticParticle(LearnedParticle):
    """LearnedParticle whose clock never advances; `logx` is accepted and discarded."""

    def set_logx(self, logx: float):
        super().set_logx(0.0)
