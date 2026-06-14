"""NLO thermal self-energy: Pi = coupling*eta added linearly by get_mass, with lagged learned eta source."""

import torch

from beans.particle import LearnedParticle
from experiments.phi4.bath import _lagged_self_energy_eta

GEN_KWARGS = dict(conc_mean=2, conc_std=5, rate_mean=1, rate_std=1, num_laggauss=32)


def _boson(mass, n_dist=8):
    return LearnedParticle(
        num_rho=0,
        mass=mass,
        is_boson=True,
        temperature=1.0,
        dofs=1,
        generator_kwargs=dict(n_dist=n_dist, **GEN_KWARGS),
    )


def test_lagged_eta_fallback_then_learned():
    """No state -> partner eta; after prepare -> learned eta; batch-size change -> partner fallback again."""
    torch.set_default_dtype(torch.float64)
    p = _boson(1.0)
    B = 4
    rho = torch.zeros(B, 0)

    eta0 = _lagged_self_energy_eta(p, rho)  # no _state -> partner
    assert p.equilibrium_partner.eta_density is not None
    torch.testing.assert_close(eta0, p.equilibrium_partner.eta_density.detach())

    p.prepare(rho)
    eta1 = _lagged_self_energy_eta(p, rho)  # _state -> learned
    torch.testing.assert_close(eta1, p.get_eta_density().detach())

    rho2 = torch.zeros(B + 1, 0)  # batch mismatch -> partner fallback
    eta2 = _lagged_self_energy_eta(p, rho2)
    assert eta2.shape[0] == B + 1
    torch.testing.assert_close(eta2, p.equilibrium_partner.eta_density.detach())


def test_self_energy_added_linearly_and_self_consistent():
    """A massive boson with Pi = coupling*eta: get_mass^2 - m_vac^2 == Pi exactly, and m_eff > m_vac."""
    torch.set_default_dtype(torch.float64)
    coupling = 0.7
    p = _boson(1.0)
    p.set_self_energy_func(lambda: coupling * _lagged_self_energy_eta(p, p.rho))
    rho = torch.zeros(3, 0)
    p.prepare(rho)

    m_vac = p.get_mass(neglect_thermal=True)
    m_eff = p.get_mass()
    assert (m_eff > m_vac).all()

    Pi = coupling * _lagged_self_energy_eta(p, rho)
    torch.testing.assert_close(m_eff**2 - m_vac**2, Pi)


def test_massless_thermal_mass_value():
    """Vacuum-massless boson: Pi -> coupling*T^2/24 (loose rtol: partner Bose k-series ~0.6% low)."""
    torch.set_default_dtype(torch.float64)
    coupling = 0.5
    p = _boson(0.0)
    p.set_self_energy_func(lambda: coupling * _lagged_self_energy_eta(p, p.rho))
    p.prepare(torch.zeros(2, 0))

    m_eff = p.get_mass()
    expected = coupling * 1.0**2 / 24  # T=1, dofs=1
    torch.testing.assert_close(m_eff**2, torch.full((2,), expected), rtol=2e-2, atol=0)
