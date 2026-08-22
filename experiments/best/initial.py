"""Non-thermal sigmoid initial distribution (BEST examples/2to2m1.py::init_f); p0=3, w=2 are the
shipped defaults and no caller overrides them."""

import math

import torch

from beans.pretrain import TARGET_REL_FLOOR, pretrain_closure, validation_grid


def f0(y, p0=3.0, w=2.0):
    return 1.0 / (1.0 + ((y - p0) / w).exp())


def _sigmoid_target(particle):
    # target in the particle's tilted units (== y^2*f0 at the default p=1) so it is unit-consistent
    # with fit_quantity; an untilted y^2*f0 target would pull the fit to f0*E^(1-p) at p != 1 and fail
    # the number-units gate.
    return lambda y: particle.g_weight(y) * f0(y)


def _shift_eta_scale(particle, delta: float):
    # scale eta by exp(delta) at fixed mixture shape: a uniform logit shift is softmax-invariant, so it
    # lands entirely in corr. Direct params carry it in the raw buffer, an MLP head in the output bias.
    buffer = getattr(particle.net, "generator_params", None)
    if buffer is None:
        buffer = particle.net.output_layer.bias
    buffer.copy_(particle.generator.generator.shift_log_norm(buffer, delta))


@torch.no_grad()
def warm_start_eta(particle, condition0):
    """Rescale eta onto the sigmoid IC before the fit: a* = int g dy / int g^2/t dy, the exact
    single-scalar minimizer of the SAME Fisher-Rao objective (w = 1/t) the pretrain minimizes,
    integrated on the validation grid rather than sampled. Condition-independent (f0 is), so one
    rescale serves the whole prior.

    corr inits at eta_equi, ~8x off a non-thermal IC -- best is the only experiment whose pretrain
    target is not its own equilibrium. Not required for correctness (the gate retry absorbs it), but
    over 12 seeds it takes the retry rate from 4/12 to 1/12 and the mean fit from 1065 to 733
    iterations; the plain unweighted int g / int t ratio only reaches 2/12, so the weight is the
    operative part."""
    particle.prepare(condition0)
    y = validation_grid(1000).to(condition0) * particle.temperature
    t = (particle.g_weight(y) * f0(y)).abs()
    t = t.clamp(min=TARGET_REL_FLOOR * t.max())
    g = particle.live_g(y)
    num, den = float(torch.trapezoid(g, y)), float(torch.trapezoid(g * g / t, y))
    if num > 0.0 and den > 0.0:
        _shift_eta_scale(particle, math.log(num / den))


def sigmoid_pretrain_closure(particles, condition0, batchsize, condition_prior):
    """pretrain_closure regressing onto BEST's non-thermal f0, not the equilibrium occupancy."""
    return pretrain_closure(particles, condition0, batchsize, condition_prior, _sigmoid_target)
