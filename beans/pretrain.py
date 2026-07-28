"""Pretrain particles to the x0 boundary condition, over rho0 alone or (with a rho_sampler) a prior.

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
    """(y, q): outer draw from the prepared particle's own law and the density it was drawn from, one
    sample per prepared control point (ODEStepper._draw_outer / _sampling_density for the march)."""
    power = particle.g_power
    nsamples = max(1, batchsize // particle.rho.shape[0])
    y, _ = particle.sample(nsamples) if power == 0 else particle.sample_outer(nsamples, power=power)
    y = y.reshape(-1).detach()
    lp = particle.get_log_prob(y) if power == 0 else particle.outer_log_prob(y, power=power)
    return y, lp.reshape(-1).exp().detach()


@torch.no_grad()
def fisher_rao_weights(q, target, rel_floor=TARGET_REL_FLOOR):
    """w = 1/(q*max(t, rel_floor*t_max)), normalized to mean 1 so the loss scale matches an unweighted
    fit. Built in log space: q and t both decay exponentially in the tail, where their product
    underflows fp32."""
    tiny = torch.finfo(q.dtype).tiny
    t = target.reshape(-1).abs()
    t = t.clamp(min=rel_floor * t.max()) if rel_floor > 0.0 else t
    log_w = -(q.clamp(min=tiny).log() + t.clamp(min=tiny).log())
    w = (log_w - log_w.max()).exp()
    return (w / w.mean()).detach()


def pretrain_rho(particle, rho0, batchsize, rho_sampler=None):
    """(batchsize, num_rho) control points for one pretrain batch, with `particle` prepared at them.

    No sampler -> rho0 alone, prepared at B=1 and broadcast by natgrad_constants; a sampler gives
    every row its own control point, fitting the boundary condition across the whole prior."""
    if rho_sampler is None or not rho_sampler.enabled:
        particle.prepare(rho0)
        return rho0.expand(batchsize, -1)
    rho = rho_sampler.sample(batchsize, device=rho0.device, dtype=rho0.dtype)
    particle.prepare(rho)
    return rho


def pretrain_batch(particle, rho0, batchsize, target_fn, rho_sampler=None):
    """One (rho, y, target, weights) fit batch for `particle`: prepare, self-draw, evaluate the target
    on that support, weight it Fisher-Rao. `target_fn` maps (Ns,) y -> the target in the particle's
    own fit_quantity units."""
    rho = pretrain_rho(particle, rho0, batchsize, rho_sampler)
    y, q = pretrain_support(particle, batchsize)
    target = target_fn(y)
    return rho, y, target, fisher_rao_weights(q, target)


def equilibrium_pretrain_closure(particles, rho0, batchsize, rho_sampler=None):
    """Zero-arg closure -> per-particle [(rho, y, equilibrium_g(y), w)] for optimizer.step."""

    def closure():
        return [pretrain_batch(p, rho0, batchsize, p.equilibrium_g, rho_sampler) for p in particles]

    return closure
