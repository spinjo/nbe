"""PerSampleJacobian: the per-sample Gauss-Newton Jacobian of a particle's pure forward."""

import pytest
import torch

from beans.natgrad import PerSampleJacobian
from beans.particle import EquilibriumParticle

from ...conftest import direct_particle, mlp_particle


def _functional(particle):
    def fn(theta, *args_s):
        return torch.func.functional_call(particle, theta, args_s)

    return fn


def _theta(particle):
    return {n: p for n, p in particle.named_parameters() if p.requires_grad}


def _equilibrium(mass, statistics):
    p = EquilibriumParticle(
        mass=mass,
        statistics=statistics,
        temperature=1.0,
        learn_temperature=True,
        learn_chemical_potential=True,
    )
    with torch.no_grad():  # off the init zeros, so the mu guard and both channels are live
        p.net.generator_params.copy_(torch.tensor([0.1, -0.3]))
    return p


PARTICLES = {
    "direct": lambda mass: direct_particle(n_dist=4, mass=mass),
    "mlp": lambda mass: mlp_particle(n_dist=4, mass=mass),
    "equilibrium_boson": lambda mass: _equilibrium(mass, "bose"),
    "equilibrium_fermion": lambda mass: _equilibrium(mass, "fermi"),
}


@pytest.mark.parametrize("mass", [0.0, 1.0])
@pytest.mark.parametrize("kind", list(PARTICLES))
def test_j_matches_jacrev(kind, mass):
    """J == the brute-force jacrev of the batched map, for every particle head."""
    torch.manual_seed(0)
    particle = PARTICLES[kind](mass)
    Ns = 9
    condition_cp = torch.zeros(1, particle.condition_dim)
    particle.prepare(condition_cp)
    condition = condition_cp.expand(Ns, -1)
    args = (condition, torch.linspace(0.05, 6.0, Ns), *particle.natgrad_constants(condition))
    theta, fn = _theta(particle), _functional(particle)
    op = PerSampleJacobian(fn, theta, args)

    jac = torch.func.jacrev(lambda th: torch.func.vmap(lambda *a: fn(th, *a))(*args))(theta)
    ref = torch.cat([jac[n].reshape(Ns, -1) for n in theta], dim=-1)
    torch.testing.assert_close(op.J, ref)
