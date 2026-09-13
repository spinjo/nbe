"""Controller and ODEStepper construction from cfg, shared by the marching experiments."""

from beans.natgrad import NaturalGradientOptimizer
from beans.natgrad.pins import Pins
from beans.ode import ErrorNorm, FixedStep, ODEStepper, PicardConfig, PIController
from experiments.telemetry import StepRecorder


def make_controller(cfg, scheme):
    """Step-size controller from cfg.evolution.step_control (fixed | pi)."""
    ev = cfg.evolution
    if ev.step_control == "fixed":
        return FixedStep(ev.dlogx)
    if ev.step_control != "pi":
        raise NotImplementedError(f"step_control {ev.step_control!r} not implemented")
    if not scheme.n_prev_solutions:
        raise ValueError(
            "step_control='pi' needs an embedded error estimate (integrator=crank_nicolson or bdf2)"
        )
    if ev.pi.rho_grow > scheme.rho_grow_bound:
        raise ValueError(
            f"{scheme.name}+pi needs evolution.pi.rho_grow <= {scheme.rho_grow_bound:.4g} for "
            f"zero-stability (got {ev.pi.rho_grow})"
        )
    floor = ev.dlogx_min if ev.pi.dlogx_floor is None else ev.pi.dlogx_floor
    return PIController(
        ev.dlogx,
        dlogx_max=ev.dlogx_max,
        p=scheme.error_order,
        **{**ev.pi, "dlogx_floor": float(floor)},
    )


def build_stepper(
    cfg,
    particles,
    bath,
    optimizer,
    scheme,
    *,
    condition0,
    telemetry,
    ip=None,
    condition_prior=None,
    meters=(),
):
    """ODEStepper wired from cfg. tol arms the embedded-error accept gate, which only
    step_control=pi provides; condition_prior=None marches a single control point at condition0.
    meters are the recorder's extra step meters."""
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
        picard=PicardConfig(**cfg.picard),
        error_norm=ErrorNorm(**ev.error_norm),
        weight_rel_floor=c.weight_rel_floor,
        pins=Pins(
            particles,
            optimizer,
            **{k.removeprefix("pin_"): v for k, v in cfg.training.items() if k.startswith("pin_")},
        ),
        condition_prior=condition_prior,
        stratified=cfg.training.stratified,
        tol=ev.pi.tol if ev.step_control == "pi" else None,
        cfl_guard=ev.cfl_guard,
        observer=None if telemetry is None else StepRecorder(telemetry, bath, meters),
        ip=ip,
    )
