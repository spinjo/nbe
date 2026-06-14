"""Step-size controllers for the x-march. next_dlogx(last_result) reads the previous ODEStepper result
dict; a step that fails to converge within max_iters signals dlogx too large."""


class StepController:
    def next_dlogx(self, last_result=None):
        raise NotImplementedError


class FixedStep(StepController):
    def __init__(self, dlogx: float):
        self.dlogx = float(dlogx)

    def next_dlogx(self, last_result=None):
        return self.dlogx


class AdaptiveStep(StepController):
    """Feed-forward Delta logx clamped to [dlogx_min, dlogx_max]: shrink on non-converge, grow when
    iters <= grow_below. Pair with the march loop's reject-and-retry to rescue the current step."""

    def __init__(self, dlogx, *, dlogx_min, dlogx_max, shrink=0.5, grow=1.3, grow_below=None):
        self.dlogx = min(max(float(dlogx), float(dlogx_min)), float(dlogx_max))
        self.dlogx_min = float(dlogx_min)
        self.dlogx_max = float(dlogx_max)
        self.shrink = float(shrink)
        self.grow = float(grow)
        self.grow_below = grow_below  # grow only when iters <= this (None disables growth)

    def next_dlogx(self, last_result=None):
        if last_result is not None:
            if not last_result["converged"]:
                self.dlogx *= self.shrink
            elif self.grow_below is not None and last_result["iters"] <= self.grow_below:
                self.dlogx *= self.grow
        self.dlogx = min(max(self.dlogx, self.dlogx_min), self.dlogx_max)
        return self.dlogx
