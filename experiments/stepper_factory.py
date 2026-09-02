"""Scheme / step-size controller / ODEStepper construction from cfg, shared by the marching
experiments."""

import math
from dataclasses import fields

from beans.natgrad import NaturalGradientOptimizer
from beans.ode import (
    BDF2,
    CrankNicolson,
    ErrorNorm,
    FixedStep,
    ImplicitEuler,
    ODEStepper,
    PicardConfig,
    PIController,
)


def make_scheme(cfg):
    """Integrator scheme from cfg.evolution.integrator (shared by the marching experiments).

    implicit_euler | crank_nicolson | bdf2, each a Picard fixed point per step. crank_nicolson is
    the solution-history variant: differences the last 2-3 committed snapshots, no old-time
    collision evaluation or interpolation."""
    integrator = cfg.evolution.integrator
    if integrator == "implicit_euler":
        return ImplicitEuler()
    if integrator == "crank_nicolson":
        return CrankNicolson()
    if integrator == "bdf2":
        return BDF2()
    raise NotImplementedError(f"integrator {integrator!r} not implemented")


def pi_dlogx_floor(ev):
    """The resolved pi step floor: evolution.pi.dlogx_floor, defaulting to evolution.dlogx_min."""
    return float(ev.dlogx_min if ev.pi.dlogx_floor is None else ev.pi.dlogx_floor)


def make_controller(cfg, scheme):
    """Step-size controller from cfg.evolution.step_control (fixed | pi). pi needs an embedded error
    estimate (scheme.has_embedded_error) and controls on the scheme's order p."""
    ev = cfg.evolution
    ctrl = _make_controller(ev, scheme)
    if ev.logx_tail is not None:
        ctrl.logx_tail = float(ev.logx_tail)
        ctrl.dlogx_max_tail = float(ev.dlogx_max_tail)
    return ctrl


def _make_controller(ev, scheme):
    if ev.step_control == "fixed":
        return FixedStep(ev.dlogx)
    if ev.step_control == "pi":
        if not scheme.has_embedded_error:
            raise ValueError(
                "step_control='pi' needs an embedded error estimate "
                "(integrator=crank_nicolson or bdf2)"
            )
        pi = ev.pi
        if scheme.n_prev_solutions:
            # variable-step zero-stability bound: BDF2 (1 history snapshot) needs w < 1+sqrt(2);
            # the solution-history CrankNicolson (2 snapshots) is tighter, exactly bounded at 1.5.
            bound = 1.5 if scheme.n_prev_solutions >= 2 else 1.0 + math.sqrt(2.0)
            if pi.rho_grow > bound:
                raise ValueError(
                    f"{type(scheme).__name__}+pi needs evolution.pi.rho_grow <= {bound:.4g} for "
                    f"zero-stability (got {pi.rho_grow})"
                )
        return PIController(
            ev.dlogx,
            tol=pi.tol,
            dlogx_floor=pi_dlogx_floor(ev),
            dlogx_max=ev.dlogx_max,
            err_floor=pi.err_floor,
            p=scheme.error_order,
            beta=pi.beta,
            kI=pi.kI,
            kP=pi.kP,
            rho_min=pi.rho_min,
            rho_grow=pi.rho_grow,
        )
    raise NotImplementedError(f"step_control {ev.step_control!r} not implemented")


def _checked_picard(cfg):
    """PicardConfig from cfg, refusing one no march can advance under.

    By field name, so a knob added to PicardConfig is wired the moment config/march.yaml declares it,
    and raises here if it does not. Listing them by hand silently drops the ones nobody remembered."""
    picard = PicardConfig(**{f.name: cfg.picard[f.name] for f in fields(PicardConfig)})
    if not picard.has_accept:
        raise ValueError(
            "picard has no reachable accept criterion, so no step can ever be committed and the "
            "march would stop at logx_min having advanced nothing: arm at least one of "
            "picard.fixed_iters, .inner_tol, .res_acc, .chi2_acc, .eta_plateau -- or set "
            "picard.cap_commits=true to make the max_iters exit commit"
        )
    return picard


def build_stepper(
    cfg, particles, bath, optimizer, scheme, *, condition0, telemetry, ip=None, condition_prior=None
):
    """ODEStepper wired from cfg (shared by phi4 / phi4_n / best / neff). The embedded-error
    acceptance gate (err, the blow-up + accuracy guard) needs the CN local-error estimate, so tol
    is passed only when step_control=pi; other modes accept on the exit flag alone (no embedded
    estimate available). The error-norm scale (atol/rtol/c_mc) also drives the reported fres
    metric, so it is read for all modes.
    `telemetry` is the experiment's per-march Telemetry collector (always on). `condition_prior`
    gives each outer sample its own control point; None -> a single-control-point march at
    condition0."""
    if not isinstance(optimizer, NaturalGradientOptimizer):
        raise ValueError(
            f"the march needs training.mode=natgrad: ODEStepper drives the optimizer through "
            f"step_batch(apply=...)/relinearize/snapshot/restore, which "
            f"{type(optimizer).__name__} does not have. training.mode=gd is pretrain/detbal-only."
        )
    c = cfg.collision
    ev = cfg.evolution
    en = ev.error_norm
    if c.madnis.enabled and not cfg.use_float64:
        # madspace allocates the flow's global_params in float64 whatever the torch default dtype,
        # so a float32 v raises inside the mirror/flow on the first draw
        raise ValueError(
            "collision.madnis.enabled=true needs use_float64=true (madspace keeps the flow "
            "parameters in float64 regardless of the torch default dtype)"
        )
    gated = ev.step_control == "pi"
    tol = ev.pi.tol if gated else None
    return ODEStepper(
        particles,
        bath,
        optimizer,
        scheme,
        condition0=condition0,
        batchsize=cfg.training.batchsize,
        nsamples=c.nsamples,
        accumulate_nsamples=c.accumulate_nsamples,
        # `picard.pin_on_exit` is not a PicardConfig field -- it belongs to Pins.
        picard=_checked_picard(cfg),
        error_norm=ErrorNorm(
            atol=en.atol,
            rtol=en.rtol,
            c_mc=en.c_mc,
            noisefree_atol=en.noisefree_atol,
            noisefree_rtol=en.noisefree_rtol,
        ),
        weight_rel_floor=c.weight_rel_floor,
        pins=dict(  # beans.natgrad.pins.Pins' keyword-only knobs
            number=cfg.training.pin_number,
            energy=cfg.training.pin_energy,
            iters=cfg.training.pin_iters,
            tol=cfg.training.pin_tol,
            cfl=cfg.training.pin_cfl,
            rcond=cfg.training.pin_rcond,
            on_exit=cfg.picard.pin_on_exit,
        ),
        condition_prior=condition_prior,
        stratified=cfg.training.stratified,
        tol=tol,
        cfl_guard=ev.cfl_guard,
        telemetry=telemetry,
        ip=ip,
    )
