"""Pretrain particles to the equilibrium g_p at one control point rho0 (the x0 initial condition).

Support points are drawn log-uniformly over the fit window in z = y/T. That measure is theta-
independent, so the objective is a fixed functional Gauss-Newton can descend, and it is the same
measure the validation grid and the pretrain gate score on."""

import torch

Z_DECADES = (-2.0, 2.0)  # log10(y/T) window that the pretrain fits and the validation grid spans


def validation_grid(n=1000):
    """Deterministic log-spaced z = y/T grid over the fit window (validation / snapshot support)."""
    return torch.logspace(*Z_DECADES, n)


def pretrain_support(particle, rho0, batchsize):
    """(Ns,) log-uniform y over the fit window, in the particle's own temperature units."""
    lo, hi = Z_DECADES
    u = torch.rand(batchsize, device=rho0.device, dtype=rho0.dtype)
    return particle.temperature * 10 ** (lo + (hi - lo) * u)


def equilibrium_pretrain_closure(particles, rho0, batchsize):
    """Zero-arg closure -> per-particle [(rho, y, equilibrium_g(y), None)] for optimizer.step."""

    def closure():
        batch = []
        for p in particles:
            p.prepare(rho0)
            y = pretrain_support(p, rho0, batchsize)
            rho = rho0.expand(batchsize, -1)
            batch.append((rho, y, p.equilibrium_g(y), None))
        return batch

    return closure
