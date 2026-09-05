"""Step-size controllers for the x-march, driven by the previous ODEStepper result and logx."""

import math


class StepController:
    dlogx = None
    dlogx_floor = None
    dlogx_max = math.inf
    # optional second ceiling from logx_tail on, for a sector whose error the control signal does
    # not see (the neff EM tail); None -> off
    logx_tail = None
    dlogx_max_tail = None

    def ceiling(self, logx):
        """The ceiling in force at logx: dlogx_max, or dlogx_max_tail past logx_tail."""
        if self.logx_tail is not None and logx >= self.logx_tail:
            return min(self.dlogx_max, self.dlogx_max_tail)
        return self.dlogx_max

    def step_ceiling(self, logx):
        """The largest step allowed from logx, landing on logx_tail rather than crossing it under
        the loose pre-tail ceiling."""
        ceil = self.ceiling(logx)
        if self.logx_tail is not None and logx < self.logx_tail:
            return min(ceil, max(self.logx_tail - logx, self.ceiling(self.logx_tail)))
        return ceil

    def on_reject(self, *, shrink, logx):
        return self._commit_dlogx(self.dlogx * shrink, logx)

    def _commit_dlogx(self, dlogx, logx):
        self.dlogx = min(max(dlogx, self.dlogx_floor), self.ceiling(logx))
        return self.dlogx


class FixedStep(StepController):
    def __init__(self, dlogx: float):
        self.dlogx = self.dlogx_floor = self.dlogx_max = float(dlogx)

    def next_dlogx(self, last_result, logx):
        return self.dlogx


class PIController(StepController):
    """PI step control off the embedded local-error estimate: rho = beta*(tol/err)^(kI/(p+1)) *
    (err_prev/err)^(kP/(p+1)), clamped to [rho_min, rho_grow]. p is the order of the estimate
    (err ~ h^(p+1)), i.e. scheme.error_order, not the advancing scheme's own order.

    dlogx_floor is the MC-noise floor, below which refining dlogx is futile and the fix is more
    nsamples; err_floor (0.0 = off) floors err before the control law, so noise jitter in a frozen
    sector cannot whiplash dt through the kP ratio term."""

    def __init__(
        self,
        dlogx,
        *,
        tol,
        dlogx_floor,
        dlogx_max,
        err_floor=0.0,
        p=1,
        beta=0.9,
        kI=0.7,
        kP=0.4,
        rho_min=0.5,
        rho_grow=1.5,
    ):
        self.tol = float(tol)
        self.err_floor = float(err_floor)
        self.dlogx_floor = float(dlogx_floor)
        self.dlogx_max = float(dlogx_max)
        self.dlogx = min(max(float(dlogx), self.dlogx_floor), self.dlogx_max)
        self.p = int(p)
        self.beta = float(beta)
        self.kI = float(kI)
        self.kP = float(kP)
        self.rho_min = float(rho_min)
        self.rho_grow = float(rho_grow)
        self._err_prev = None

    def next_dlogx(self, last_result, logx):
        # err_trusted=False: the accept gate refused to judge this exit on err, so neither may the
        # control law -- hold dlogx and leave _err_prev clean for the next trusted step
        if last_result is None or not last_result.get("err_trusted", True):
            return self._commit_dlogx(self.dlogx, logx)
        converged = last_result["converged"]
        err = last_result.get("err")
        if err is None or not math.isfinite(err) or err <= 0.0:
            # a non-committing exit never reached the accuracy gate: fall back to a coarse shrink
            return self._commit_dlogx(self.dlogx * (1.0 if converged else self.rho_min), logx)
        err = max(err, self.err_floor)
        rho = self.beta * (self.tol / err) ** (self.kI / (self.p + 1))
        if self._err_prev:
            rho *= (self._err_prev / err) ** (self.kP / (self.p + 1))
        rho = min(max(rho, self.rho_min), self.rho_grow)
        if not converged:
            rho = min(rho, 1.0)  # a rejected step never earns a larger dt
        self._err_prev = err
        return self._commit_dlogx(self.dlogx * rho, logx)
