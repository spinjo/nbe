"""The NLO thermal self-energy Pi = coupling*eta, added linearly by get_mass from a lagged eta."""

import torch

from experiments.phi4.bath import (
    SingleParticle,
    _bind_partner_self_energy,
    _lagged_self_energy_eta,
)

from ..conftest import direct_particle


def test_the_bath_flag_switches_the_self_energy_source_live():
    """SingleParticle's mass_shift reads bath.self_energy_from_partner when called, not at build."""
    coupling = 0.5
    p = direct_particle(1.0)
    with torch.no_grad():  # move the learned eta off the partner's, so the two sources differ
        p.net.generator_params.add_(0.3)
    bath = SingleParticle(coupling, [p], mP=1e10, mass0=1.0, include_NLO=True)
    partner = p.equilibrium_partner
    condition = torch.zeros(2, 0)

    bath.self_energy_from_partner = True
    p.prepare(condition)
    torch.testing.assert_close(p.mass, partner.mass)

    bath.self_energy_from_partner = False
    p.prepare(condition)  # now sourced from the learned eta of the previous prepare
    assert not torch.allclose(p.mass, partner.mass)


def test_lagged_eta_fallback_then_learned():
    """No state -> partner eta; after prepare -> learned eta; unmappable batch -> partner."""
    p = direct_particle(1.0)
    B = 4
    condition = torch.zeros(B, 0)

    eta0 = _lagged_self_energy_eta(p, condition)  # no _state -> partner
    assert p.equilibrium_partner.eta_density is not None
    torch.testing.assert_close(eta0, p.equilibrium_partner.eta_density.detach())

    p.prepare(condition)
    eta1 = _lagged_self_energy_eta(p, condition)  # _state -> learned
    torch.testing.assert_close(eta1, p.get_eta_density().detach())

    condition2 = torch.zeros(B + 1, 0)  # unmappable batch -> partner fallback
    eta2 = _lagged_self_energy_eta(p, condition2)
    assert eta2.shape[0] == B + 1
    torch.testing.assert_close(eta2, p.equilibrium_partner.eta_density.detach())


def test_lagged_eta_survives_the_march_batch_alternation():
    """The lagged eta survives the march's B=1 / B=Ns alternation, which a plain shape-equality
    freshness check would not."""
    p = direct_particle(1.0)
    Ns = 5

    p.prepare(torch.zeros(1, 0))  # stale B=1 state, incoming B=Ns
    learned_1 = p.get_eta_density().detach()
    eta = _lagged_self_energy_eta(p, torch.zeros(Ns, 0))
    torch.testing.assert_close(eta, learned_1)  # broadcasts over the Ns rows

    p.prepare(torch.zeros(1, 0).expand(Ns, -1))  # stale B=Ns state, incoming B=1
    learned_ns = p.get_eta_density().detach()
    eta = _lagged_self_energy_eta(p, torch.zeros(1, 0))
    assert eta.shape[0] == 1
    torch.testing.assert_close(eta, learned_ns[:1])


def test_self_energy_added_linearly_and_self_consistent():
    """A massive boson with Pi = coupling*eta: get_mass^2 - m_vac^2 == Pi exactly, m_eff >
    m_vac."""
    coupling = 0.7
    p = direct_particle(1.0)
    p.mass_shift = lambda: coupling * _lagged_self_energy_eta(p, p.condition)
    condition = torch.zeros(3, 0)
    p.prepare(condition)

    m_vac = p.get_mass(vacuum=True)
    m_eff = p.get_mass()
    assert (m_eff > m_vac).all()

    Pi = coupling * _lagged_self_energy_eta(p, condition)
    torch.testing.assert_close(m_eff**2 - m_vac**2, Pi)


def test_massless_thermal_mass_value():
    """Vacuum-massless boson: Pi -> coupling*T^2/24. The rtol is loose because the partner's
    truncated Bose k-series sits slightly low."""
    coupling = 0.5
    p = direct_particle(0.0)
    p.mass_shift = lambda: coupling * _lagged_self_energy_eta(p, p.condition)
    p.prepare(torch.zeros(2, 0))

    m_eff = p.get_mass()
    expected = coupling * 1.0**2 / 24  # T=1, dofs=1
    torch.testing.assert_close(m_eff**2, torch.full((2,), expected), rtol=2e-2, atol=0)


def test_partner_solves_self_consistent_thermal_mass():
    """The bound equilibrium partner solves m^2 = m_vac^2 + coupling*eta_eq(m) analytically:
    decoupled from the network, exact at convergence."""
    coupling = 0.7
    p = direct_particle(1.0)
    _bind_partner_self_energy(p, coupling)
    partner = p.equilibrium_partner
    condition = torch.zeros(3, 0)
    partner.prepare(condition)

    m_vac = partner.get_mass(vacuum=True)
    assert (partner.mass > m_vac).all()
    # self-consistency residual: m^2 - m_vac^2 == coupling * eta_eq(m), eta_eq at the converged mass
    Pi = coupling * partner.eta_density
    torch.testing.assert_close(partner.mass**2 - m_vac**2, Pi, rtol=1e-9, atol=1e-12)


def test_pretrain_source_uses_self_consistent_partner_mass():
    """self_energy_from_partner: the learned particle's mass tracks the partner's m_eff* (the
    decoupled equilibrium thermal mass), not the lagged learned eta."""
    coupling = 0.5
    p = direct_particle(1.0)
    _bind_partner_self_energy(p, coupling)
    partner = p.equilibrium_partner
    p.mass_shift = lambda: coupling * _lagged_self_energy_eta(
        p, p.condition, self_energy_from_partner=True
    )

    condition = torch.zeros(2, 0)
    p.prepare(condition)
    torch.testing.assert_close(p.mass, partner.mass)
    # n_eq reference is now at m_eff* (not the vacuum mass), so it includes the thermal shift
    assert (partner.mass > partner.get_mass(vacuum=True)).all()


def test_no_self_energy_partner_keeps_the_vacuum_mass():
    """Without a bound partner, prepare keeps the vacuum mass (LO unchanged)."""
    p = direct_particle(1.0)
    p.equilibrium_partner.prepare(torch.zeros(2, 0))
    torch.testing.assert_close(
        p.equilibrium_partner.mass, p.equilibrium_partner.get_mass(vacuum=True)
    )
