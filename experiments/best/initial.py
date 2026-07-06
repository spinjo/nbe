"""Non-thermal sigmoid initial distribution (BEST examples/2to2m1.py::init_f), hard-coded p0=3, w=2."""

import math

import torch


def f0(y, p0=3.0, w=2.0):
    return 1.0 / (1.0 + ((y - p0) / w).exp())


@torch.no_grad()
def warm_start_eta(particle, rho0, batchsize):
    """One closed-form boson eta-rescale a* = <g,t>/<g,g> (a scale pin like the march's factor-out
    number solve, ODEStepper._pin_number) applied ONCE before pretraining starts.

    The net's eta-correction channel inits to eta_bare=eta_equi, the mu=0,T=1 BE reference -- unrelated
    to the sigmoid IC's normalization (off by ~10x). Without this the first natgrad step must correct
    scale and shape at once and can overshoot into a degenerate mixture."""
    particle.prepare(rho0)
    y, _ = particle.sample(batchsize)
    y = y.squeeze(0).detach()
    rho = rho0.expand(y.shape[0], -1)
    g = particle.fit_quantity(rho, y).detach()
    t = y**2 * f0(y)
    num, den = float((g * t).sum()), float((g * g).sum())
    if den > 0.0 and num > 0.0:
        particle.net.shift_eta_channel(math.log(num / den))


def sigmoid_pretrain_closure(particles, rho0, batchsize):
    """Zero-arg closure -> per-particle [(rho, y, y^2*f0(y), None)] for optimizer.step (mirrors
    beans/pretrain.py::equilibrium_pretrain_closure but regresses onto the sigmoid IC, not the BE
    occupancy -- the boundary condition here is BEST's non-thermal f0, not equilibrium)."""

    def closure():
        batch = []
        for p in particles:
            p.prepare(rho0)
            y, _ = p.sample(batchsize)  # (1, Ns)
            y = y.squeeze(0).detach()  # (Ns,)
            rho = rho0.expand(y.shape[0], -1)
            batch.append((rho, y, y**2 * f0(y), None))
        return batch

    return closure
