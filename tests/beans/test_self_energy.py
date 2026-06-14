import math

import torch

from beans.particle import LearnedParticle

GEN_KWARGS = dict(conc_mean=2, conc_std=5, rate_mean=1, rate_std=1, num_laggauss=32)


def _massive_particle(mass=1.0, mass0=1.0, n_dist=8):
    return LearnedParticle(
        num_rho=0,
        mass=mass,
        is_boson=True,
        temperature=1.0,
        mass0=mass0,
        dofs=1,
        generator_kwargs=dict(n_dist=n_dist, **GEN_KWARGS),
    )


def test_default_self_energy_is_vacuum_mass():
    """No self-energy func (default): get_mass == vacuum mass = x*mass/mass0."""
    torch.set_default_dtype(torch.float64)
    particle = _massive_particle(mass=1.5, mass0=2.0)
    particle.set_logx(math.log(0.7))
    particle.rho = torch.zeros(4, 0)
    expected = torch.full((4,), 0.7 * 1.5 / 2.0)
    torch.testing.assert_close(particle.get_mass(), expected)


def test_self_energy_added_linearly():
    """Self-energy Pi (mass^2) adds linearly: m_eff^2 = m_vac^2 + Pi."""
    torch.set_default_dtype(torch.float64)
    particle = _massive_particle(mass=1.0, mass0=1.0)
    particle.rho = torch.zeros(3, 0)
    Pi = 0.4
    particle.set_self_energy_func(lambda: torch.full((3,), Pi))

    torch.testing.assert_close(particle.get_mass() ** 2, torch.full((3,), 1.0 + Pi))
    # neglect_thermal drops Pi -> bare vacuum mass
    torch.testing.assert_close(particle.get_mass(neglect_thermal=True), torch.ones(3))


def test_self_energy_func_renamed():
    particle = _massive_particle()
    assert hasattr(particle, "set_self_energy_func")
    assert not hasattr(particle, "set_thermal_mass_func")
    assert not hasattr(particle, "_thermal_mass_func")
