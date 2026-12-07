import math
from dataclasses import KW_ONLY, dataclass


class FixedStep:
    def __init__(self, dlogx: float):
        self.dlogx = float(dlogx)

    def next_dlogx(self, last_result):
        return self.dlogx

    def restart(self):
        return self.dlogx


@dataclass(eq=False)
class PIController:
    dlogx: float
    _: KW_ONLY
    tol: float
    dlogx_floor: float
    dlogx_max: float
    err_floor: float = 0.0
    p: int = 1  # order of the error estimate (err ~ h^(p+1)): error_order, not the scheme's order
    beta: float = 0.9
    kI: float = 0.7
    kP: float = 0.4
    rho_min: float = 0.5
    rho_grow: float = 1.5  # the scheme's cap on h_{n+1}/h_n

    def __post_init__(self):
        self.dlogx = min(max(self.dlogx, self.dlogx_floor), self.dlogx_max)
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
        rho = self.beta * (self.tol / err) ** (self.kI / (self.p + 1))
        if self._err_prev is not None:
            rho *= (self._err_prev / err) ** (self.kP / (self.p + 1))
        rho = min(max(rho, self.rho_min), self.rho_grow)
        if not converged:
            rho = min(rho, 1.0)  # a rejected step never earns a larger dt
        self._err_prev = err
        return self._commit_dlogx(self.dlogx * rho)

    def restart(self):
        """The first step without scheme history (a resumed march): the self-start is first
        order, so it begins at the floor, and no old err steers the growth."""
        self._err_prev = None
        return self._commit_dlogx(self.dlogx_floor)

    def on_reject(self, *, shrink):
        return self._commit_dlogx(self.dlogx * shrink)

    def _commit_dlogx(self, dlogx):
        self.dlogx = min(max(dlogx, self.dlogx_floor), self.dlogx_max)
        return self.dlogx
