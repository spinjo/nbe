"""Fit particles to the x0 boundary condition, at condition0 alone or over a ConditionPrior."""

import torch

Z_DECADES = (-2.0, 2.0)  # log10(y/T) window the validation grid spans
TARGET_REL_FLOOR = 1e-8  # int r^2/t dy diverges once the tail decays slower than sqrt(t)


def validation_grid(n=1000):
    """Deterministic log-spaced z = y/T grid over the validation window."""
    return torch.logspace(*Z_DECADES, n)


@torch.no_grad()
def fisher_rao_weights(log_q, target, rel_floor=TARGET_REL_FLOOR):
    """Mean-1 normalized w = 1/(q*max(t, rel_floor*t_max)), built in log space: q*t underflows."""
    t = target.reshape(-1).abs()
    t = t.clamp(min=rel_floor * t.max())
    log_w = -(log_q.reshape(-1) + t.clamp(min=torch.finfo(t.dtype).tiny).log())
    w = (log_w - log_w.max()).exp()
    return w / w.mean()


def pretrain_batch(particle, condition0, batchsize, target_fn, condition_prior):
    """One (condition, y, target, w) fit batch from the particle's own outer draw; `target_fn`
    maps y to the target in the particle's own fit_quantity units."""
    if condition_prior.dim:
        condition = condition_prior.sample(
            batchsize, device=condition0.device, dtype=condition0.dtype
        )
        particle.prepare(condition)
    else:
        particle.prepare(condition0)
        condition = condition0.expand(batchsize, -1)
    with torch.no_grad():  # the draw returns its own log-density; recomputing it costs a pass
        y, log_q = particle.sample_outer(max(1, batchsize // particle.condition.shape[0]))
    y, log_q = y.reshape(-1), log_q.reshape(-1)
    target = target_fn(y)
    return condition, y, target, fisher_rao_weights(log_q, target)


def pretrain_batches(particles, condition0, batchsize, condition_prior, target_for):
    """Per-particle [(condition, y, target, w)] for the optimizer step."""
    return [
        pretrain_batch(p, condition0, batchsize, target_for(p), condition_prior) for p in particles
    ]


def equilibrium_pretrain_batches(particles, condition0, batchsize, condition_prior):
    """pretrain_batches regressing each particle onto its own equilibrium occupancy."""
    return pretrain_batches(
        particles, condition0, batchsize, condition_prior, lambda p: p.equilibrium_g
    )
