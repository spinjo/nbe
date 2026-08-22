"""Fit particles to the x0 boundary condition, at condition0 alone or over a ConditionPrior.

Support comes from the particle's OWN outer law under the target-anchored Fisher-Rao weight
w = 1/(q*t): the 1/q cancels the draw density as ODEStepper._weights does for the march, so the
objective is the fixed functional int (g-t)^2/t dy however training moves the model."""

import torch

Z_DECADES = (-2.0, 2.0)  # log10(y/T) window the validation grid and the boundary metrics span
TARGET_REL_FLOOR = 1e-8  # int r^2/t dy diverges once the tail decays slower than sqrt(t)


def validation_grid(n=1000):
    """Deterministic log-spaced z = y/T grid over the validation window (validation / snapshots)."""
    return torch.logspace(*Z_DECADES, n)


@torch.no_grad()
def fisher_rao_weights(log_q, target, rel_floor=TARGET_REL_FLOOR):
    """w = 1/(q*max(t, rel_floor*t_max)), mean-1 normalized; flooring t keeps the objective
    relative-error where t is resolvable and plain L2 below that. Built in log space and consuming
    log q, because q and t both decay exponentially and their product underflows in the tail."""
    t = target.reshape(-1).abs()
    t = t.clamp(min=rel_floor * t.max()) if rel_floor > 0.0 else t
    log_w = -(log_q.reshape(-1) + t.clamp(min=torch.finfo(t.dtype).tiny).log())
    w = (log_w - log_w.max()).exp()
    return w / w.mean()


def pretrain_batch(particle, condition0, batchsize, target_fn, condition_prior):
    """One (condition, y, target, w) fit batch: prepare `particle`, draw its own outer support (as
    ODEStepper._draw_outer does), evaluate `target_fn` there and weight it Fisher-Rao.

    No prior axes -> condition0 alone, prepared at B=1 and broadcast by natgrad_constants; a prior
    with axes gives every row its own control point. `target_fn` maps (Ns,) y -> the target in the
    particle's own fit_quantity units."""
    if condition_prior.dim:
        condition = condition_prior.sample(
            batchsize, device=condition0.device, dtype=condition0.dtype
        )
        particle.prepare(condition)
    else:
        particle.prepare(condition0)
        condition = condition0.expand(batchsize, -1)
    with (
        torch.no_grad()
    ):  # the draw returns its own log-density; recomputing it costs a second pass
        y, log_q = particle.sample_outer(max(1, batchsize // particle.condition.shape[0]))
    y, log_q = y.reshape(-1), log_q.reshape(-1)
    target = target_fn(y)
    return condition, y, target, fisher_rao_weights(log_q, target)


def pretrain_closure(particles, condition0, batchsize, condition_prior, target_for):
    """Zero-arg closure -> per-particle [(condition, y, target, w)] for optimizer.step."""
    return lambda: [
        pretrain_batch(p, condition0, batchsize, target_for(p), condition_prior) for p in particles
    ]


def equilibrium_pretrain_closure(particles, condition0, batchsize, condition_prior):
    """pretrain_closure regressing each particle onto its own equilibrium occupancy."""
    return pretrain_closure(
        particles, condition0, batchsize, condition_prior, lambda p: p.equilibrium_g
    )
