"""Step-size controllers for the x-march. next_dlogx(last_result) reads the previous ODEStepper
result dict -- its "err" (the control signal) and "converged" (a non-converged step never grows dt)."""

import math


class StepController:
    dlogx: float | None = None  # the live step size; both concrete controllers set it in __init__
    dlogx_floor: float | None = None  # MC-resolution floor; only PIController narrows it

    def next_dlogx(self, last_result=None):
        raise NotImplementedError

    def on_reject(self, *, shrink):
        """Shrink the step after a rejected-and-retried march step (the controller owns dlogx, so the
        march never mutates it directly), through the controller's own floor/ceiling."""
        return self._commit_dlogx(self.dlogx * shrink)

    def _commit_dlogx(self, dlogx):
        # base: honour dlogx_floor when the subclass declares one. FixedStep's floor IS its step, so
        # its on_reject is a no-op -- which is what "fixed" means, and run_march never calls it there
        # (fixed control retries by resampling, not shrinking).
        floor = self.dlogx_floor
        self.dlogx = dlogx if floor is None else max(dlogx, floor)
        return self.dlogx


class FixedStep(StepController):
    def __init__(self, dlogx: float):
        self.dlogx = float(dlogx)
        self.dlogx_floor = self.dlogx  # already at its floor, so on_reject's shrink is clamped away

    def next_dlogx(self, last_result=None):
        return self.dlogx


class PIController(StepController):
    """PI step control off the embedded local-error estimate. Reads last_result["err"] (WRMS, the
    control signal); rho = beta*(tol/err)^(kI/(p+1)) * (err_prev/err)^(kP/(p+1)), clamped to
    [rho_min, rho_grow]. p is the order of the ESTIMATE (err ~ h^(p+1)), i.e. scheme.error_order --
    NOT the advancing scheme's own order: err differences a 2nd-order corrector against a 1st-order
    extrapolation, so it is O(h^2) and p = 1 for CN and BDF2 alike.

    dlogx is clamped at dlogx_floor (the MC-noise floor): below it, refining dlogx is futile and the
    fix is more nsamples.

    err is floored at err_floor (default 0.0 = off) before the control law, to stop noise jitter in a
    frozen sector from whiplashing dt via the kP ratio term."""

    def __init__(
        self,
        dlogx,
        *,
        tol,
        dlogx_min,
        dlogx_max,
        dlogx_floor=None,
        err_floor=0.0,
        p=1,
        beta=0.9,
        kI=0.7,
        kP=0.4,
        rho_min=0.5,
        rho_grow=1.5,
        logger=None,
    ):
        self.tol = float(tol)
        self.err_floor = float(err_floor)
        self.dlogx_min = float(dlogx_min)
        self.dlogx_max = float(dlogx_max)
        self.dlogx_floor = self.dlogx_min if dlogx_floor is None else float(dlogx_floor)
        # clamp the initial step through the same floor/ceiling every later step goes through
        self.dlogx = min(max(float(dlogx), self.dlogx_floor), self.dlogx_max)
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
            return self._commit_dlogx(self.dlogx)
        if not last_result.get("err_trusted", True):
            # the accept gate refused to judge this exit on err (see ODEStepper.run_step, which owns
            # the predicate); trusting the same number here and not there is one signal at two trust
            # levels, and the control law shrinks on it just as a rejection would. Hold dlogx, and
            # leave _err_prev alone so the kP ratio term does not carry it into the next step.
            return self._commit_dlogx(self.dlogx)
        err = last_result.get("err")
        if err is None or not math.isfinite(err) or err <= 0.0:
            # no usable error estimate (Euler / under-solved): fall back to a coarse shrink-on-reject
            if not last_result["converged"]:
                self.dlogx *= self.rho_min
            return self._commit_dlogx(self.dlogx)
        err = max(err, self.err_floor)  # floor the control signal (and, via line below, err_prev)
        e = self.kI / (self.p + 1)
        rho = self.beta * (self.tol / err) ** e
        if self._err_prev is not None and self._err_prev > 0.0:
            rho *= (self._err_prev / err) ** (self.kP / (self.p + 1))
        rho = min(max(rho, self.rho_min), self.rho_grow)
        # never reward a non-converged step (a floor-commit, or a held slot re-attempted in place)
        # with a larger dt: cap rho at 1.
        if not last_result["converged"]:
            rho = min(rho, 1.0)
        self._err_prev = err
        self.dlogx *= rho
        return self._commit_dlogx(self.dlogx)

    def _commit_dlogx(self, dlogx):
        floored = max(dlogx, self.dlogx_floor)
        if floored > dlogx:
            self._floor_hits += 1
            # rate-limit: log first hit + every 50th to avoid flooding a floor-locked march
            if self.logger is not None and (self._floor_hits == 1 or self._floor_hits % 50 == 0):
                self.logger.info(
                    f"[event] dt floor binding floor={self.dlogx_floor:.3g} hit={self._floor_hits}"
                )
        self.dlogx = min(floored, self.dlogx_max)
        return self.dlogx
