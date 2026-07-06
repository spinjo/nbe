import math

import torch

from beans.ode import (
    BDF2,
    AdamsBashforth2,
    CrankNicolson,
    ExplicitEuler,
    FixedStep,
    ImplicitEuler,
    ODEStepper,
    PIController,
)
from experiments.logger import LOGGER


def make_scheme(cfg):
    """Integrator scheme from cfg.evolution.integrator (shared by the marching experiments).

    Implicit (Picard fixed point per step): implicit_euler | crank_nicolson | bdf2.
    Explicit (1 collision + 1 GN step per x-step): explicit_euler | ab2."""
    integrator = cfg.evolution.integrator
    if integrator == "implicit_euler":
        return ImplicitEuler()
    if integrator == "crank_nicolson":
        return CrankNicolson()
    if integrator == "bdf2":
        return BDF2()
    if integrator == "explicit_euler":
        return ExplicitEuler()
    if integrator == "ab2":
        return AdamsBashforth2()
    raise NotImplementedError(f"integrator {integrator!r} not implemented")


def make_controller(cfg, scheme):
    """Step-size controller from cfg.evolution.step_control (fixed | pi). pi needs an embedded error
    estimate (scheme.has_embedded_error) and controls on the scheme's order p."""
    ev = cfg.evolution
    if ev.step_control == "fixed":
        return FixedStep(ev.dlogx)
    if ev.step_control == "pi":
        if not scheme.has_embedded_error:
            raise ValueError(
                "step_control='pi' needs an embedded error estimate "
                "(integrator=crank_nicolson, bdf2 or ab2)"
            )
        pi = ev.pi
        rho_grow = pi.get("rho_grow", 1.5)
        if scheme.needs_prev_solution:  # variable-step BDF2 is zero-stable only for w < 1+sqrt(2)
            assert rho_grow < 1.0 + math.sqrt(2.0), (
                f"bdf2+pi needs rho_grow < 1+sqrt(2) ~ 2.414 for zero-stability (got {rho_grow})"
            )
        return PIController(
            ev.dlogx,
            tol=pi.tol,
            dlogx_min=ev.dlogx_min,
            dlogx_max=ev.dlogx_max,
            dlogx_floor=pi.get("dlogx_floor", None),
            p=scheme.order,
            beta=pi.get("beta", 0.9),
            kI=pi.get("kI", 0.7),
            kP=pi.get("kP", 0.4),
            rho_min=pi.get("rho_min", 0.5),
            rho_grow=rho_grow,
            logger=LOGGER,
        )
    raise NotImplementedError(f"step_control {ev.step_control!r} not implemented")


def build_stepper(cfg, particles, bath, optimizer, scheme, *, rho0, ip=None):
    """ODEStepper wired from cfg (shared by phi4 / phi4_n / neff). The embedded-error acceptance gate
    (err2, the blow-up + accuracy guard) needs the CN local-error estimate, so tol is passed only when
    step_control=pi; other modes accept on the exit flag alone (no embedded estimate available). The
    error-norm scale (atol/rtol/c_mc) also drives the reported mse metric, so it is read for all modes."""
    c = cfg.collision
    ev = cfg.evolution
    en = ev.get("error_norm", {})
    tel = cfg.get("telemetry", {})
    gated = ev.step_control == "pi"
    tol = ev.pi.tol if gated else None
    return ODEStepper(
        particles,
        bath,
        optimizer,
        scheme,
        rho0=rho0,
        batchsize=cfg.training.batchsize,
        nsamples=c.nsamples,
        accumulate=c.get("accumulate", 1),
        n_tol=cfg.picard.get("n_tol", None),
        max_iters=cfg.picard.max_iters,
        chi2_acc=cfg.picard.chi2_acc,
        eta_plateau=cfg.picard.get("eta_plateau", 0.05),
        patience=cfg.picard.get("patience", 3),
        div_factor=cfg.picard.get("div_factor", 5.0),
        snr_min=cfg.picard.snr_min,
        weight_rel_floor=c.weight_rel_floor,
        factor_number=cfg.training.get("factor_number", True),
        factor_temperature=cfg.training.get("factor_temperature", True),
        recenter_logits=cfg.training.get("recenter_logits", False),
        tol=tol,
        atol=en.get("atol", 1e-6),
        rtol=en.get("rtol", 1e-3),
        c_mc=en.get("c_mc", 1.0),
        cfl_guard=ev.get("cfl_guard", None),
        telemetry=tel.get("enabled", False),
        telemetry_stride=tel.get("stride", 0),
        ip=ip,
    )


def run_march(stepper, controller, trajectory, ev, *, logx0, logx_max, rho0):
    """Shared x-march loop (phi4 / phi4_n / neff). Owns the step loop, the pi reject-and-retry with
    rollback, and BOTH history carries -- the FSAL old-node (CN) and the previous-solution carry
    (BDF2, g_{n-1} + previous step size). Yields (logx_new, dlogx, result, retries) per COMMITTED
    step; the caller does its own per-step bookkeeping and logging. A rejected step is rolled back to
    logx_minus and re-run at a shrunk dlogx (fixed always commits on the first attempt)."""
    retry = ev.step_control == "pi"
    max_retries, dlogx_min = (int(ev.max_retries), float(ev.dlogx_min)) if retry else (0, 0.0)

    node = stepper.prime_node(logx0)  # FSAL old-node seed (None unless the scheme needs it)
    old_solution, dlogx_prev = None, None  # BDF2 g_{n-1} carry (None -> self-start Euler)
    logx, last = logx0, None
    while logx < logx_max - 1e-12:
        dlogx = controller.next_dlogx(last)
        attempt = 0
        while True:
            logx_new = min(logx + dlogx, logx_max)
            last = stepper.run_step(
                logx, logx_new, old_node=node, old_solution=old_solution, dlogx_prev=dlogx_prev
            )
            if last["converged"] or attempt >= max_retries or dlogx <= dlogx_min * (1 + 1e-9):
                break
            trajectory.restore_nearest(logx, rho0)  # roll back to logx_minus, retry smaller
            dlogx = controller.on_reject(shrink=float(ev.shrink), floor=dlogx_min)
            attempt += 1
            LOGGER.info(f"  retry {attempt}/{max_retries} at dlogx={dlogx:.3g} ({last['flag']})")
        # A step whose retry budget / step floor is exhausted still commits (t advances) -- but only if
        # the Picard solve produced a USABLE iterate. flag in {healthy, noop} with cfl within the guard
        # left theta at a converged fit that merely missed the err2 accuracy tol (commit, coarser than
        # desired -- the common floor-bound case). We roll back and hold the last good state instead when
        # the terminal iterate is NOT usable: flag in {stall, cap} is a non-contractive Picard iterate
        # that can be an O(1e6) invariant blow-up, and a cfl beyond the guard is a runaway jump (the same
        # jumps the guard rejects mid-retry, here about to be force-committed at the floor and collapse a
        # conserved moment). Holding is a benign no-op; committing either poisons the trajectory and every
        # downstream FSAL/BDF2 history carry.
        cfl_guard = ev.get("cfl_guard", None)
        cfl_runaway = (
            cfl_guard is not None and last.get("cfl") is not None and last["cfl"] > float(cfl_guard)
        )
        rolled_back = last["flag"] in ("stall", "cap") or cfl_runaway
        if rolled_back:
            trajectory.restore_nearest(logx, rho0)
        trajectory.snapshot(logx_new)
        if not rolled_back:  # refresh the history carries only from a usable iterate
            if last.get("node") is not None:  # FSAL old node (CN / AB2)
                node = last["node"]
            if last.get("solution_carry") is not None:  # BDF2: g_n becomes next step's g_{n-1}
                old_solution = last["solution_carry"]
        last["rolled_back"] = rolled_back  # let the caller log commit-at-floor vs held distinctly
        dlogx_prev = logx_new - logx
        yield logx_new, logx_new - logx, last, attempt
        logx = logx_new


def trapezoidal_weights(x):
    dx = torch.zeros_like(x)
    dx[..., 1:-1] = (x[..., 2:] - x[..., :-2]) / 2
    dx[..., 0] = (x[..., 1] - x[..., 0]) / 2
    dx[..., -1] = (x[..., -1] - x[..., -2]) / 2
    return dx


def least_squares_linear_fit(x, y, w):
    W = w.sum(dim=-1)
    Sx = (w * x).sum(dim=-1)
    Sy = (w * y).sum(dim=-1)
    Sxx = (w * x**2).sum(dim=-1)
    Sxy = (w * x * y).sum(dim=-1)
    slope = (W * Sxy - Sx * Sy) / (W * Sxx - Sx**2)
    intercept = (Sy - slope * Sx) / W

    yhat = slope.unsqueeze(-1) * x + intercept.unsqueeze(-1)
    wrmse = torch.sqrt(torch.sum(w * (y - yhat) ** 2, dim=-1) / W)
    return slope, intercept, wrmse
