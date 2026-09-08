"""Scheme, controller and ODEStepper construction from cfg, shared by the marching experiments."""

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
    """Integrator scheme from cfg.evolution.integrator: implicit_euler | crank_nicolson | bdf2."""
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
    """Step-size controller from cfg.evolution.step_control (fixed | pi), with the tail ceiling."""
    ev = cfg.evolution
    if ev.step_control == "fixed":
        ctrl = FixedStep(ev.dlogx)
    elif ev.step_control == "pi":
        ctrl = _pi_controller(ev, scheme)
    else:
        raise NotImplementedError(f"step_control {ev.step_control!r} not implemented")
    if ev.logx_tail is not None:
        ctrl.logx_tail = float(ev.logx_tail)
        ctrl.dlogx_max_tail = float(ev.dlogx_max_tail)
    return ctrl


def _pi_controller(ev, scheme):
    if not scheme.n_prev_solutions:
        raise ValueError(
            "step_control='pi' needs an embedded error estimate (integrator=crank_nicolson or bdf2)"
        )
    # variable-step zero-stability: 1.5 for the 2-snapshot CrankNicolson, 1+sqrt(2) for BDF2
    bound = 1.5 if scheme.n_prev_solutions >= 2 else 1.0 + math.sqrt(2.0)
    if ev.pi.rho_grow > bound:
        raise ValueError(
            f"{type(scheme).__name__}+pi needs evolution.pi.rho_grow <= {bound:.4g} for "
            f"zero-stability (got {ev.pi.rho_grow})"
        )
    return PIController(
        ev.dlogx,
        dlogx_max=ev.dlogx_max,
        p=scheme.error_order,
        **{**ev.pi, "dlogx_floor": pi_dlogx_floor(ev)},
    )


def _checked_picard(cfg):
    """PicardConfig from cfg, refusing one no march can advance under."""
    # read by field name, so a knob added to PicardConfig is wired the moment march.yaml declares it
    picard = PicardConfig(**{f.name: cfg.picard[f.name] for f in fields(PicardConfig)})
    if not picard.has_accept:
        raise ValueError(
            "picard has no reachable accept criterion, so no step can ever be committed: arm one "
            "of picard.fixed_iters, .inner_tol, .res_acc, .chi2_acc, .eta_plateau, or set "
            "picard.cap_commits=true to make the max_iters exit commit"
        )
    return picard


def build_stepper(
    cfg, particles, bath, optimizer, scheme, *, condition0, telemetry, ip=None, condition_prior=None
):
    """ODEStepper wired from cfg. tol arms the embedded-error accept gate, which only
    step_control=pi provides; condition_prior=None marches a single control point at condition0."""
    if not isinstance(optimizer, NaturalGradientOptimizer):
        raise ValueError(f"the march needs training.mode=natgrad, not {type(optimizer).__name__}")
    c = cfg.collision
    ev = cfg.evolution
    if c.madnis.enabled and not cfg.use_float64:
        # madspace keeps the flow parameters in float64 whatever the torch default dtype
        raise ValueError("collision.madnis.enabled=true needs use_float64=true")
    return ODEStepper(
        particles,
        bath,
        optimizer,
        scheme,
        condition0=condition0,
        batchsize=cfg.training.batchsize,
        nsamples=c.nsamples,
        accumulate_nsamples=c.accumulate_nsamples,
        picard=_checked_picard(cfg),  # pin_on_exit is stepper exit policy, not a PicardConfig field
        pin_on_exit=cfg.picard.pin_on_exit,
        error_norm=ErrorNorm(**{f.name: ev.error_norm[f.name] for f in fields(ErrorNorm)}),
        weight_rel_floor=c.weight_rel_floor,
        pins={k[len("pin_") :]: v for k, v in cfg.training.items() if k.startswith("pin_")},
        condition_prior=condition_prior,
        stratified=cfg.training.stratified,
        tol=ev.pi.tol if ev.step_control == "pi" else None,
        cfl_guard=ev.cfl_guard,
        telemetry=telemetry,
        ip=ip,
    )
