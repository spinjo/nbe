"""Fit particles to the x0 boundary condition, at condition0 alone or over a ConditionPrior."""

from operator import attrgetter

import torch

TARGET_REL_FLOOR = 1e-8  # int r^2/t dy diverges once the tail decays slower than sqrt(t)


@torch.no_grad()
def fisher_rao_weights(log_q, target, rel_floor=TARGET_REL_FLOOR):
    """Mean-1 normalized w = 1/(q*max(t, rel_floor*t_max)), built in log space: q*t underflows."""
    t = target.reshape(-1).abs()
    t = t.clamp(min=rel_floor * t.max())
    log_w = -(log_q.reshape(-1) + t.clamp(min=torch.finfo(t.dtype).tiny).log())
    w = (log_w - log_w.max()).exp()
    return w / w.mean()


def pretrain_batches(
    particles, condition0, batchsize, condition_prior, target_for=attrgetter("equilibrium_g")
):
    """Per-particle (condition, y, target, w) fit batches, each from the particle's own outer draw;
    target_for(particle) maps y to the target in that particle's fit_quantity units."""
    batches = []
    for particle in particles:
        condition = (
            condition_prior.sample(batchsize, device=condition0.device, dtype=condition0.dtype)
            if condition_prior.dim
            else condition0
        )
        particle.prepare(condition)
        with torch.no_grad():  # the draw returns its own log-density, saving a density pass
            y, log_q = particle.sample_outer(batchsize // condition.shape[0])
        y, log_q = y.reshape(-1), log_q.reshape(-1)
        target = target_for(particle)(y)
        weights = fisher_rao_weights(log_q, target)
        batches.append((condition.expand(batchsize, -1), y, target, weights))
    return batches
