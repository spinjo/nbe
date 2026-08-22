from beans.particle import LearnedParticle


class StaticParticle(LearnedParticle):
    """LearnedParticle whose clock never advances: the H=0 static box has no logx (T is constant),
    but the stepper still calls set_logx once per step, so mass_T=m/T must stay fixed."""

    def set_logx(self, logx: float):
        super().set_logx(0.0)
