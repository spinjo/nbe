"""Pretrain particles to the x0 boundary condition, at condition0 alone or over a ConditionPrior.

Support comes from the particle's OWN outer law under the target-anchored Fisher-Rao weight
w = 1/(q*t): the 1/q cancels the draw density as ODEStepper._weights does for the march, so the
objective is the fixed functional int (g-t)^2/t dy however training moves the model."""

import torch

Z_DECADES = (-2.0, 2.0)  # log10(y/T) window the validation grid and the boundary metrics span

# Relative floor on the Fisher-Rao denominator (the march's weight_rel_floor idiom): int r^2/t dy
# diverges once the model's tail decays slower than sqrt(t), so flooring t at rel_floor*max(t) keeps
# the objective relative-error where t is resolvable and plain L2 below that.
TARGET_REL_FLOOR = 1e-8


def validation_grid(n=1000):
    """Deterministic log-spaced z = y/T grid over the validation window (validation / snapshots)."""
    return torch.logspace(*Z_DECADES, n)


@torch.no_grad()
def pretrain_support(particle, batchsize):
    """(y, log_q): outer draw from the prepared particle's own law and the LOG density it was drawn
    from, one sample per prepared control point (ODEStepper._draw_outer / _sampling_density for the
    march). Log, not q: the tail densities underflow, and fisher_rao_weights needs their log anyway."""
    nsamples = max(1, batchsize // particle.condition.shape[0])
    # the draw already returns its own log-density; recomputing it costs a second mixture log_prob
    # (plus the Pauli-norm chain for a fermion) over the whole batch, every pretrain step
    y, lp = particle.sample_outer(nsamples)
    return y.reshape(-1), lp.reshape(-1)


@torch.no_grad()
def fisher_rao_weights(log_q, target, rel_floor=TARGET_REL_FLOOR):
    """w = 1/(q*max(t, rel_floor*t_max)), normalized to mean 1 so the loss scale matches an unweighted
    fit. Consumes log q, and builds the product in log space: q and t both decay exponentially in the
    tail, where q alone already underflows fp32."""
    t = target.reshape(-1).abs()
    t = t.clamp(min=rel_floor * t.max()) if rel_floor > 0.0 else t
    log_w = -(log_q.reshape(-1) + t.clamp(min=torch.finfo(t.dtype).tiny).log())
    w = (log_w - log_w.max()).exp()
    return w / w.mean()


def pretrain_condition(particle, condition0, batchsize, condition_prior=None):
    """(batchsize, condition_dim) control points for one pretrain batch, `particle` prepared there.

    No prior -> condition0 alone, prepared at B=1 and broadcast by natgrad_constants; a prior with
    axes gives every row its own control point, fitting the boundary condition across all of it."""
    if condition_prior is None or not condition_prior.enabled:
        particle.prepare(condition0)
        return condition0.expand(batchsize, -1)
    condition = condition_prior.sample(batchsize, device=condition0.device, dtype=condition0.dtype)
    particle.prepare(condition)
    return condition


def pretrain_batch(particle, condition0, batchsize, target_fn, condition_prior=None):
    """One (condition, y, target, weights) fit batch for `particle`: prepare, self-draw, evaluate
    the target on that support, weight it Fisher-Rao. `target_fn` maps (Ns,) y -> the target in the particle's
    own fit_quantity units."""
    condition = pretrain_condition(particle, condition0, batchsize, condition_prior)
    y, log_q = pretrain_support(particle, batchsize)
    target = target_fn(y)
    return condition, y, target, fisher_rao_weights(log_q, target)


def equilibrium_pretrain_closure(particles, condition0, batchsize, condition_prior=None):
    """Zero-arg closure -> per-particle [(condition, y, equilibrium_g(y), w)] for optimizer.step."""

    def closure():
        return [
            pretrain_batch(p, condition0, batchsize, p.equilibrium_g, condition_prior)
            for p in particles
        ]

    return closure
