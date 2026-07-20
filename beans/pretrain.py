"""Pretrain particles to the equilibrium g_p at one control point rho0 (the x0 initial condition).

Draws from the particle's OWN g_measure-matched outer law (power=0 -> sample(), else sample_outer),
so the pretrain objective's sampling density and fit target always agree."""


def equilibrium_pretrain_closure(particles, rho0, batchsize):
    """Zero-arg closure -> per-particle [(rho, y, equilibrium_g(y), None)] for optimizer.step."""

    def closure():
        batch = []
        for p in particles:
            p.prepare(rho0)
            power = p.g_power
            y, _ = p.sample(batchsize) if power == 0 else p.sample_outer(batchsize, power=power)
            y = y.squeeze(0).detach()  # (Ns,)
            rho = rho0.expand(y.shape[0], -1)
            batch.append((rho, y, p.equilibrium_g(y), None))
        return batch

    return closure
