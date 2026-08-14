"""Non-thermal sigmoid initial distribution (BEST examples/2to2m1.py::init_f); p0=3, w=2 are the
shipped defaults and no caller overrides them."""

import math

import torch

from beans.pretrain import pretrain_batch


def f0(y, p0=3.0, w=2.0):
    return 1.0 / (1.0 + ((y - p0) / w).exp())


def _sigmoid_target(particle):
    # target in the particle's tilted units (== y^2*f0 at the default p=1) so it is unit-consistent
    # with fit_quantity; an untilted y^2*f0 target would pull the fit to f0*E^(1-p) at p != 1 and fail
    # the number-units gate.
    return lambda y: particle.g_weight(y) * f0(y)


@torch.no_grad()
def warm_start_eta(particle, condition0, batchsize, condition_prior=None):
    """One closed-form eta rescale a* = <g,t>_w/<g,g>_w, correcting corr's initial scale before the
    sigmoid pretrain (corr inits to the mu=0,T=1 BE reference, off by ~10x from the sigmoid IC's
    normalization, so the fit would otherwise start a decade away in scale).

    a* is the exact single-scalar least-squares minimizer under the SAME Fisher-Rao inner product the
    fit itself minimizes, and the shift is uniform in condition, so one rescale serves the whole prior (f0
    is condition-independent). Runs once per process before train(), plus once per pretrain retry that
    reinits (pretrain.reinit_on_retry). Unrelated to the march's pin channel, which needs no
    reparametrization."""
    condition, y, t, w = pretrain_batch(
        particle, condition0, batchsize, _sigmoid_target(particle), condition_prior
    )
    g = particle.fit_quantity(condition, y).reshape(-1).detach()
    t = t.reshape(-1)
    num, den = float((w * g * t).sum()), float((w * g * g).sum())
    if den > 0.0 and num > 0.0:
        particle.shift_corr(math.log(num / den))


def sigmoid_pretrain_closure(particles, condition0, batchsize, condition_prior=None):
    """Zero-arg closure -> per-particle [(condition, y, g_weight(y)*f0(y), w)] for optimizer.step (mirrors
    beans/pretrain.py::equilibrium_pretrain_closure but regresses onto the sigmoid IC, not the BE
    occupancy -- the boundary condition here is BEST's non-thermal f0, not equilibrium)."""

    def closure():
        return [
            pretrain_batch(p, condition0, batchsize, _sigmoid_target(p), condition_prior)
            for p in particles
        ]

    return closure
