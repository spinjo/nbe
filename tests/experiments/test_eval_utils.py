"""The exact equilibrium sampling density that the distribution plots overlay."""

from functools import partial

import pytest
import torch

from experiments.eval_utils import equilibrium_density

from ..conftest import direct_particle

_particle = partial(direct_particle, n_dist=5)


@pytest.mark.parametrize(
    "mass, is_boson, tol",
    [(0.0, True, 1e-4), (1.5, True, 0.01), (1.5, False, 0.01)],  # massive: f(E), not f(y)
)
def test_density_is_normalized(mass, is_boson, tol):
    particle = _particle(mass=mass, is_boson=is_boson)
    particle.prepare(torch.zeros(1, 0))
    y = torch.linspace(1e-6, 60.0 if mass else 50.0, 200_000)
    integral = torch.trapezoid(equilibrium_density(particle, y), y)
    assert abs(integral.item() - 1.0) < tol
    if mass:
        return
    T = 2.0  # the massless boson also has exactly the Bose shape y / (e^(y/T) - 1)
    particle = _particle(temperature=T)
    particle.prepare(torch.zeros(1, 0))
    y = 10 ** torch.linspace(-2, 2, 5000) * T
    ratio = equilibrium_density(particle, y) / (y / ((y / T).exp() - 1.0))
    assert (ratio.std() / ratio.mean()).item() < 1e-9


@pytest.mark.parametrize("mass, is_boson", [(0.0, True), (1.2, True), (0.0, False), (1.2, False)])
def test_f_is_the_partners(mass, is_boson):
    """The closed-form f is the partner's, the massless boson's exact 1/expm1 included."""
    particle = _particle(mass=mass, is_boson=is_boson, temperature=1.0)
    particle.prepare(torch.zeros(1, 0))
    partner = particle.equilibrium_partner
    if mass == 0 and is_boson:
        assert partner.eta_density.item() == pytest.approx(particle.dofs / 24, rel=1e-14)
    y = torch.cat([torch.tensor([1e-3, 1e-2]), torch.linspace(0.05, 8.0, 64)])
    torch.testing.assert_close(particle._equilibrium_f(y), partner.get_f(y.unsqueeze(0)).squeeze(0))
