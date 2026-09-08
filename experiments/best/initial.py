"""Non-thermal sigmoid initial distribution (BEST examples/2to2m1.py::init_f)."""

import math

import torch

from beans.pretrain import TARGET_REL_FLOOR, validation_grid


def f0(y):
    return 1.0 / (1.0 + ((y - 3.0) / 2.0).exp())


def sigmoid_target(particle):
    # tilted like fit_quantity; an untilted y^2*f0 would fit f0*E^(1-p) at p != 1 and fail the gate
    return lambda y: particle.g_weight(y) * f0(y)


def _shift_eta_scale(particle, delta: float):
    # a uniform logit shift is softmax-invariant: scaling eta by exp(delta) lands wholly in corr
    buffer = getattr(particle.net, "generator_params", None)
    if buffer is None:
        buffer = particle.net.output_layer.bias
    buffer.copy_(particle.generator.mixture.shift_log_norm(buffer, delta))


@torch.no_grad()
def warm_start_eta(particle, condition0):
    """Rescale eta onto the sigmoid IC: a* = int g dy / int g^2/t dy, the exact single-scalar
    minimizer of the pretrain's own Fisher-Rao objective (w = 1/t)."""
    particle.prepare(condition0)
    y = validation_grid().to(condition0) * particle.temperature
    t = sigmoid_target(particle)(y).abs()
    t = t.clamp(min=TARGET_REL_FLOOR * t.max())
    g = particle.live_g(y)
    num, den = float(torch.trapezoid(g, y)), float(torch.trapezoid(g * g / t, y))
    if num > 0.0 and den > 0.0:
        _shift_eta_scale(particle, math.log(num / den))
