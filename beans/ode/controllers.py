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
    last_result["err"] (WRMS, the control signal); rho = beta*(tol/err)^(kI/(p+1)) *
    (err_prev/err)^(kP/(p+1)), clamped to [rho_min, rho_grow].

    p is wired from the advancing scheme's `order` (2 for CN and BDF2): the embedded estimate is the
    local error of the 1st-order member of the pair (~h^2), and this codebase controls on p = the
    scheme order, so p=2 is deliberate for both 2nd-order schemes.

    dlogx is clamped at dlogx_floor (the MC-noise floor, eq. 61): below it, refining dlogx is futile
    and the answer is more nsamples, so the floor binding is logged rather than chased.

    err is floored at err_floor (default 0.0 = off) before the control law. In a frozen sector the
    embedded error is pure noise jittering many decades below tol; the kP ratio term (err_prev/err)
    then whiplashes dt for no reason. Flooring both err and the stored err_prev at err_floor collapses
    that jitter while leaving genuinely controlled regimes (err ~ tol) untouched."""

    def __init__(
        self,
        dlogx,
        *,
        tol,
        dlogx_min,
        dlogx_max,
        dlogx_floor=None,
        err_floor=0.0,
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
        self.err_floor = float(err_floor)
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
        self._err_prev = None
        self._floor_hits = 0

    def next_dlogx(self, last_result=None):
        if last_result is None:
            return self._clamp(self.dlogx)
        err = last_result.get("err")
        if err is None or not math.isfinite(err) or err <= 0.0:
            # no usable error estimate (Euler / under-solved): fall back to a coarse shrink-on-reject
            if not last_result["converged"]:
                self.dlogx *= self.rho_min
            return self._clamp(self.dlogx)
        err = max(err, self.err_floor)  # floor the control signal (and, via line below, err_prev)
        e = self.kI / (self.p + 1)
        rho = self.beta * (self.tol / err) ** e
        if self._err_prev is not None and self._err_prev > 0.0:
            rho *= (self._err_prev / err) ** (self.kP / (self.p + 1))
        rho = min(max(rho, self.rho_min), self.rho_grow)
        # never reward a rejected/held step with a larger dt (a tiny frozen-sector err would
        # otherwise grow dt every retry); cap rho at 1 on any non-converged step.
        if not last_result.get("converged", True):
            rho = min(rho, 1.0)
        self._err_prev = err
        self.dlogx *= rho
        return self._clamp(self.dlogx)

    def _clamp(self, dlogx):
        floored = max(dlogx, self.dlogx_floor)
        if floored > dlogx:
            self._floor_hits += 1
            # rate-limit: log first hit + every 50th to avoid flooding a floor-locked march
            if self.logger is not None and (self._floor_hits == 1 or self._floor_hits % 50 == 0):
                self.logger.info(
                    f"[event] dt floor binding (drift below MC resolution; raise nsamples) "
                    f"floor={self.dlogx_floor:.3g} hit={self._floor_hits}"
                )
        self.dlogx = min(floored, self.dlogx_max)
        return self.dlogx
