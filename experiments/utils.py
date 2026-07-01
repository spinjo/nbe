import torch

from beans.ode import (
    AdaptiveStep,
    CrankNicolson,
    FixedStep,
    ImplicitEuler,
    ODEStepper,
    PIController,
)
from experiments.logger import LOGGER


def make_scheme(cfg):
    """Integrator scheme from cfg.evolution.integrator (shared by the marching experiments)."""
    integrator = cfg.evolution.integrator
    if integrator == "euler":
        return ImplicitEuler()
    if integrator == "crank_nicolson":
        return CrankNicolson()
    raise NotImplementedError(f"integrator {integrator!r} not implemented")


def make_controller(cfg):
    """Step-size controller from cfg.evolution.step_control (fixed | adaptive | pi)."""
    ev = cfg.evolution
    if ev.step_control == "fixed":
        return FixedStep(ev.dlogx)
    if ev.step_control == "adaptive":
        return AdaptiveStep(
            ev.dlogx,
            dlogx_min=ev.dlogx_min,
            dlogx_max=ev.dlogx_max,
            shrink=ev.shrink,
            grow=ev.grow,
            # grow dlogx only on (near-)trivial steps; a small bound keeps the controller from re-growing
            # back into the stiff tail it just shrank out of (which causes repeated reject/retry churn)
            grow_below=(
                gb if (gb := ev.get("grow_below", None)) is not None else cfg.picard.max_iters // 2
            ),
        )
    if ev.step_control == "pi":
        if cfg.evolution.integrator != "crank_nicolson":
            raise ValueError(
                "step_control='pi' needs an embedded error estimate (integrator=crank_nicolson)"
            )
        return PIController(
            ev.dlogx,
            tol=ev.tol,
            dlogx_min=ev.dlogx_min,
            dlogx_max=ev.dlogx_max,
            dlogx_floor=ev.get("dlogx_floor", None),
            beta=ev.get("beta", 0.9),
            kI=ev.get("kI", 0.7),
            kP=ev.get("kP", 0.4),
            rho_min=ev.get("rho_min", 0.5),
            rho_max=ev.get("rho_max", 3.0),
            rho_grow=ev.get("rho_grow", 1.5),
            logger=LOGGER,
        )
    raise NotImplementedError(f"step_control {ev.step_control!r} not implemented")


def build_stepper(cfg, particles, bath, optimizer, scheme, *, rho0, ip=None):
    """ODEStepper wired from cfg (shared by phi4 / phi4_n / neff). The embedded-error acceptance gate
    (err2/errinf, the blow-up + accuracy guard) needs the CN local-error estimate, so tol is passed for
    both pi and adaptive when the integrator is crank_nicolson; euler/fixed accept on the exit flag
    alone (no embedded estimate available)."""
    c = cfg.collision
    ev = cfg.evolution
    gated = ev.step_control in ("pi", "adaptive") and ev.integrator == "crank_nicolson"
    tol = ev.tol if gated else None
    inner = ev.get("inner_step", None) or {}  # None (absent) -> empty, so .get below is safe
    return ODEStepper(
        particles,
        bath,
        optimizer,
        scheme,
        rho0=rho0,
        batchsize=cfg.training.batchsize,
        nsamples=c.nsamples,
        accumulate=c.get("accumulate", 1),
        reset_momentum_per_step=inner.get("reset_momentum_per_step", False),
        stall_reject=cfg.picard.get("stall_reject", False),
        n_tol=cfg.picard.get("n_tol", None),
        max_iters=cfg.picard.max_iters,
        chi2_acc=cfg.picard.chi2_acc,
        eta_plateau=cfg.picard.get("eta_plateau", 0.05),
        patience=cfg.picard.get("patience", 3),
        div_factor=cfg.picard.get("div_factor", 5.0),
        snr_min=cfg.picard.snr_min,
        weighting=c.weighting,
        weight_rel_floor=c.weight_rel_floor,
        tol=tol,
        atol=c.get("atol", 1e-6),
        rtol=c.get("rtol", 1e-3),
        kappa0=c.get("kappa0", 2.0),
        c_inf=c.get("c_inf", 1.0),
        c_mc=c.get("c_mc", 1.0),
        max_dn=ev.get("max_dn", None),
        ip=ip,
    )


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
