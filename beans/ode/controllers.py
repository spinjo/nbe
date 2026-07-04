"""Step-size controllers for the x-march. next_dlogx(last_result) reads the previous ODEStepper result
dict; a step that fails to converge within max_iters signals dlogx too large."""

import math


class StepController:
    def next_dlogx(self, last_result=None):
        raise NotImplementedError

    def on_reject(self, *, shrink, floor):
        """Shrink the step after a rejected-and-retried march step (the controller owns dlogx, so the
        march never mutates it directly). Both concrete controllers carry self.dlogx."""
        self.dlogx = max(self.dlogx * shrink, floor)
        return self.dlogx


class FixedStep(StepController):
    def __init__(self, dlogx: float):
        self.dlogx = float(dlogx)

    def next_dlogx(self, last_result=None):
        return self.dlogx


class PIController(StepController):
    """PI step control off the embedded local-error estimate (CN's RK2(1) pair). Reads
    last_result["err2"] (WRMS, the control signal); rho = beta*(tol/err2)^(kI/(p+1)) *
    (err2_prev/err2)^(kP/(p+1)), clamped to [rho_min, rho_grow].

    p is wired from the advancing scheme's `order` (2 for CN and BDF2): the embedded estimate is the
    local error of the 1st-order member of the pair (~h^2), and this codebase controls on p = the
    scheme order, so p=2 is deliberate for both 2nd-order schemes.

    dlogx is clamped at dlogx_floor (the MC-noise floor, eq. 61): below it, refining dlogx is futile
    and the answer is more nsamples, so the floor binding is logged rather than chased."""

    def __init__(
        self,
        dlogx,
        *,
        tol,
        dlogx_min,
        dlogx_max,
        dlogx_floor=None,
        p=2,
        beta=0.9,
        kI=0.7,
        kP=0.4,
        rho_min=0.5,
        rho_grow=1.5,
        logger=None,
    ):
        self.dlogx = min(max(float(dlogx), float(dlogx_min)), float(dlogx_max))
        self.tol = float(tol)
        self.dlogx_min = float(dlogx_min)
        self.dlogx_max = float(dlogx_max)
        self.dlogx_floor = self.dlogx_min if dlogx_floor is None else float(dlogx_floor)
        self.p = int(p)
        self.beta = float(beta)
        self.kI = float(kI)
        self.kP = float(kP)
        self.rho_min = float(rho_min)
        self.rho_grow = float(rho_grow)
        self.logger = logger
        self._err2_prev = None

    def next_dlogx(self, last_result=None):
        if last_result is None:
            return self._clamp(self.dlogx)
        err2 = last_result.get("err2")
        if err2 is None or not math.isfinite(err2) or err2 <= 0.0:
            # no usable error estimate (Euler / under-solved): fall back to a coarse shrink-on-reject
            if not last_result["converged"]:
                self.dlogx *= self.rho_min
            return self._clamp(self.dlogx)
        e = self.kI / (self.p + 1)
        rho = self.beta * (self.tol / err2) ** e
        if self._err2_prev is not None and self._err2_prev > 0.0:
            rho *= (self._err2_prev / err2) ** (self.kP / (self.p + 1))
        rho = min(max(rho, self.rho_min), self.rho_grow)
        self._err2_prev = err2
        self.dlogx *= rho
        return self._clamp(self.dlogx)

    def _clamp(self, dlogx):
        floored = max(dlogx, self.dlogx_floor)
        if floored > dlogx and self.logger is not None:
            self.logger.info(
                f"  dlogx hit the MC-noise floor {self.dlogx_floor:.3g} "
                f"(raise collision.nsamples to tighten further)"
            )
        self.dlogx = min(floored, self.dlogx_max)
        return self.dlogx
