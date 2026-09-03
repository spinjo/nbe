"""Step-size controllers for the x-march. next_dlogx(last_result, logx) reads the previous ODEStepper
result dict -- its "err" (the control signal) and "converged" (a non-converged step never grows dt) --
and `logx`, which selects the ceiling the control state is clamped to."""

import math


class StepController:
    dlogx = None
    dlogx_floor = None
    dlogx_max = math.inf
    # optional second ceiling from logx_tail on: a sector whose error the control signal does not
    # see (the neff EM tail) needs its own cap there; None -> off
    logx_tail = None
    dlogx_max_tail = None

    def next_dlogx(self, last_result=None, logx=None):
        raise NotImplementedError

    def ceiling(self, logx):
        """The ceiling in force at logx: dlogx_max, or dlogx_max_tail past logx_tail. The march clips
        the proposed step to it, leaving the control law's own state untouched."""
        if self.logx_tail is not None and logx >= self.logx_tail:
            return min(self.dlogx_max, self.dlogx_max_tail)
        return self.dlogx_max

    def step_ceiling(self, logx):
        """The largest step allowed FROM logx -- what the march must clip to.

        `ceiling` reads the ceiling AT a point, so clipping to `ceiling(logx)` alone lets a step that
        starts just before logx_tail cross the boundary carrying the loose pre-tail ceiling: hscan1's
        base march committed dlogx=0.1233 from logx=-3.1175 against a 0.05 tail cap, in exactly the
        sector the cap exists for. Landing on the boundary instead costs one shortened step and makes
        the ceiling change a grid point rather than a leak."""
        ceil = self.ceiling(logx)
        if self.logx_tail is not None and logx < self.logx_tail:
            # cross only if the step already respects the tighter ceiling; otherwise stop at it
            ceil = min(ceil, max(self.logx_tail - logx, min(ceil, self.dlogx_max_tail)))
        return ceil

    def on_reject(self, *, shrink, logx=None):
        return self._commit_dlogx(self.dlogx * shrink, logx)

    def _commit_dlogx(self, dlogx, logx=None):
        """Commit the control state, clamped to the ceiling in force at `logx`.

        Clamping to dlogx_max alone leaves the loop open past logx_tail: the state saturates above
        the tail cap, every applied step is clipped to it regardless of `err`, and a rejection's
        shrink is forgotten. `logx=None` keeps the dlogx_max clamp for callers with no position."""
        ceil = self.dlogx_max if logx is None else self.ceiling(logx)
        self.dlogx = min(max(dlogx, self.dlogx_floor), ceil)
        return self.dlogx


class FixedStep(StepController):
    def __init__(self, dlogx: float):
        self.dlogx = self.dlogx_floor = self.dlogx_max = float(dlogx)

    def next_dlogx(self, last_result=None, logx=None):
        return self.dlogx


class PIController(StepController):
    """PI step control off the embedded local-error estimate: rho = beta*(tol/err)^(kI/(p+1)) *
    (err_prev/err)^(kP/(p+1)), clamped to [rho_min, rho_grow]. p is the order of the ESTIMATE
    (err ~ h^(p+1)), i.e. scheme.error_order, NOT the advancing scheme's own order.

    dlogx is clamped at dlogx_floor, the MC-noise floor: below it refining dlogx is futile and the
    fix is more nsamples. err is floored at err_floor (0.0 = off) before the control law, to stop
    noise jitter in a frozen sector from whiplashing dt via the kP ratio term."""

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

    def next_dlogx(self, last_result=None, logx=None):
        # err_trusted=False: the accept gate refused to judge this exit on err, so neither may the
        # control law -- hold dlogx and leave _err_prev clean for the next trusted step
        if last_result is None or not last_result.get("err_trusted", True):
            return self._commit_dlogx(self.dlogx, logx)
        converged = last_result["converged"]
        err = last_result.get("err")
        if err is None or not math.isfinite(err) or err <= 0.0:
            # no usable estimate (Euler / under-solved): fall back to a coarse shrink-on-reject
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
