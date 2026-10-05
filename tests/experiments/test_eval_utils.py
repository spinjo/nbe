"""The exact equilibrium sampling density that the distribution plots overlay."""

from functools import partial

import pytest
import torch

from experiments.eval_utils import equilibrium_density, equilibrium_eta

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
def test_eta_and_f_are_partners_except_massless_boson(mass, is_boson):
    """The massless boson takes the exact dofs*T^2/24 and f, not the partner's truncated series."""
    particle = _particle(mass=mass, is_boson=is_boson, temperature=1.0)
    particle.prepare(torch.zeros(1, 0))
    eta, partner = equilibrium_eta(particle), particle.equilibrium_partner
    if mass or not is_boson:
        torch.testing.assert_close(eta, partner.eta_density, rtol=0, atol=0)
        if mass:
            y = torch.linspace(0.05, 8.0, 64)
            torch.testing.assert_close(
                particle._equilibrium_f(y), partner.get_f(y.unsqueeze(0)).squeeze(0)
            )
        return
    assert eta.item() == pytest.approx(particle.dofs / 24)
    assert abs(eta.item() / partner.eta_density.item() - 1.0) > 5e-3

    # >10% apart at small y only
    small, tail = torch.tensor([1e-2]), torch.tensor([3.0])
    exact = particle._equilibrium_f(small)
    assert ((exact - partner.get_f(small)).abs() / exact).item() > 0.1
    torch.testing.assert_close(
        particle._equilibrium_f(tail), partner.get_f(tail), rtol=1e-6, atol=0
    )
