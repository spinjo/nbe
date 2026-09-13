import math


class FixedStep:
    def __init__(self, dlogx: float):
        self.dlogx = float(dlogx)

    def next_dlogx(self, last_result):
        return self.dlogx


class PIController:
    def __init__(
        self,
        dlogx,
        *,
        tol,
        dlogx_floor,
        dlogx_max,
        err_floor=0.0,
        p=1,  # order of the embedded error estimate (err ~ h^(p+1)), not the scheme's own order
        beta=0.9,
        kI=0.7,
        kP=0.4,
        rho_min=0.5,
        rho_grow=1.5,
    ):
        self.tol = tol
        self.err_floor = err_floor
        self.dlogx_floor = dlogx_floor
        self.dlogx_max = dlogx_max
        self.dlogx = min(max(dlogx, dlogx_floor), dlogx_max)
        self.p = p
        self.beta = beta
        self.kI = kI
        self.kP = kP
        self.rho_min = rho_min
        self.rho_grow = rho_grow
        self._err_prev = None

    def next_dlogx(self, last_result):
        # the accept gate refused to judge this exit on err, so neither may the control law
        if last_result is None or not last_result["err_trusted"]:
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

    def on_reject(self, *, shrink):
        return self._commit_dlogx(self.dlogx * shrink)

    def _commit_dlogx(self, dlogx):
        self.dlogx = min(max(dlogx, self.dlogx_floor), self.dlogx_max)
        return self.dlogx
