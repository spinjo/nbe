import math
from dataclasses import KW_ONLY, dataclass


class FixedStep:
    tol = None

    def __init__(self, dlogx: float):
        self.dlogx = float(dlogx)

    def next_dlogx(self, last_result):
        return self.dlogx


@dataclass(eq=False)
class PIController:
    """Starts at dlogx_floor: the first step is first order and has no error estimate. The
    estimate is second order (err ~ h^2), so the gains act on its square root."""

    tol = 1.0  # WRMS setpoint
    beta = 0.9
    kI = 0.7
    kP = 0.4
    rho_min = 0.5

    _: KW_ONLY
    dlogx_floor: float
    dlogx_max: float
    err_floor: float = 0.0
    rho_grow: float = 1.5  # the scheme's cap on h_{n+1}/h_n

    def __post_init__(self):
        self.dlogx = self.dlogx_floor
        self._err_prev = None

    def next_dlogx(self, last_result):
        if last_result is None:
            return self.dlogx
        converged = last_result["converged"]
        err = last_result["err"]
        if err is None or not math.isfinite(err) or err <= 0.0:
            # a non-committing exit never reached the accuracy gate: fall back to a coarse shrink
            return self._commit_dlogx(self.dlogx * (1.0 if converged else self.rho_min))
        err = max(err, self.err_floor)
        rho = self.beta * (self.tol / err) ** (self.kI / 2)
        if self._err_prev is not None:
            rho *= (self._err_prev / err) ** (self.kP / 2)
        rho = min(max(rho, self.rho_min), self.rho_grow)
        if not converged:
            rho = min(rho, 1.0)  # a rejected step never earns a larger dt
        self._err_prev = err
        return self._commit_dlogx(self.dlogx * rho)

    def on_reject(self, *, shrink):
        return self._commit_dlogx(self.dlogx * shrink)

    def _commit_dlogx(self, dlogx):
        self.dlogx = min(max(dlogx, self.dlogx_floor), self.dlogx_max)
        return self.dlogx
