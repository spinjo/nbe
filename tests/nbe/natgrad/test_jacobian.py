"""PerSampleJacobian: the per-sample Gauss-Newton Jacobian of a particle's pure forward."""

import pytest
import torch

from nbe.natgrad import PerSampleJacobian
from nbe.particle import EquilibriumParticle

from ...conftest import direct_particle, mlp_particle


def _equilibrium(statistics):
    p = EquilibriumParticle(
        mass=1.0,
        statistics=statistics,
        temperature=1.0,
        learn_temperature=True,
        learn_chemical_potential=True,
    )
    with torch.no_grad():  # off the init zeros, so the mu guard and both channels are live
        p.net.generator_params.copy_(torch.tensor([0.1, -0.3]))
    return p


PARTICLES = {
    "direct": lambda: direct_particle(n_dist=4, mass=1.0),
    "mlp": lambda: mlp_particle(n_dist=4, mass=1.0),
    "equilibrium_boson": lambda: _equilibrium("bose"),
    "equilibrium_fermion": lambda: _equilibrium("fermi"),
}


@pytest.mark.parametrize("kind", list(PARTICLES))
def test_j_matches_jacrev(kind):
    """J == the brute-force jacrev of the batched map, for every particle head."""
    torch.manual_seed(0)
    particle = PARTICLES[kind]()
    B = 9
    condition_cp = torch.zeros(1, particle.condition_dim)
    particle.prepare(condition_cp)
    condition = condition_cp.expand(B, -1)
    args = (condition, torch.linspace(0.05, 6.0, B), *particle.natgrad_constants(condition))
    theta = {n: p for n, p in particle.named_parameters() if p.requires_grad}

    def fn(th, *args_s):
        return torch.func.functional_call(particle, th, args_s)

    op = PerSampleJacobian(fn, theta, args)

    jac = torch.func.jacrev(lambda th: torch.func.vmap(lambda *a: fn(th, *a))(*args))(theta)
    ref = torch.cat([jac[n].reshape(B, -1) for n in theta], dim=-1)
    torch.testing.assert_close(op.J, ref)
