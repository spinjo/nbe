"""Pretrain particles to the equilibrium y^2*f at one control point rho0 (the x0 initial condition)."""


def equilibrium_pretrain_closure(particles, rho0, batchsize):
    """Zero-arg closure -> per-particle [(rho, y, equilibrium_y2f(y), None)] for optimizer.step."""

    def closure():
        batch = []
        for p in particles:
            p.prepare(rho0)
            y, _ = p.sample(batchsize)  # (1, Ns)
            y = y.squeeze(0).detach()  # (Ns,)
            rho = rho0.expand(y.shape[0], -1)
            batch.append((rho, y, p.equilibrium_y2f(y), None))
        return batch

    return closure
