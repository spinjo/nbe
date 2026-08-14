"""NLO thermal self-energy: Pi = coupling*eta added linearly by get_mass, with lagged learned eta source."""

import torch

from beans.particle import LearnedParticle
from experiments.phi4.bath import _lagged_self_energy_eta

GEN_KWARGS = dict(conc_mean=2, conc_std=5, rate_mean=1, rate_std=1, num_quad=32)


def _boson(mass, n_dist=8):
    return LearnedParticle(
        condition_dim=0,
        mass=mass,
        is_boson=True,
        temperature=1.0,
        dofs=1,
        generator_kwargs=dict(n_dist=n_dist, **GEN_KWARGS),
    )


def test_lagged_eta_fallback_then_learned():
    """No state -> partner eta; after prepare -> learned eta; unmappable batch -> partner fallback."""
    torch.set_default_dtype(torch.float64)
    p = _boson(1.0)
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
    """The march alternates prepare(condition0) at B=1 with prepare(condition0.expand(Ns,-1)) at B=Ns, so a plain
    shape-equality freshness test would silently drop to the equilibrium eta on EVERY transition."""
    torch.set_default_dtype(torch.float64)
    p = _boson(1.0)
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
    """A massive boson with Pi = coupling*eta: get_mass^2 - m_vac^2 == Pi exactly, and m_eff > m_vac."""
    torch.set_default_dtype(torch.float64)
    coupling = 0.7
    p = _boson(1.0)
    p.set_self_energy_func(lambda: coupling * _lagged_self_energy_eta(p, p.condition))
    condition = torch.zeros(3, 0)
    p.prepare(condition)

    m_vac = p.get_mass(neglect_thermal=True)
    m_eff = p.get_mass()
    assert (m_eff > m_vac).all()

    Pi = coupling * _lagged_self_energy_eta(p, condition)
    torch.testing.assert_close(m_eff**2 - m_vac**2, Pi)


def test_massless_thermal_mass_value():
    """Vacuum-massless boson: Pi -> coupling*T^2/24 (loose rtol: partner Bose k-series ~0.6% low)."""
    torch.set_default_dtype(torch.float64)
    coupling = 0.5
    p = _boson(0.0)
    p.set_self_energy_func(lambda: coupling * _lagged_self_energy_eta(p, p.condition))
    p.prepare(torch.zeros(2, 0))

    m_eff = p.get_mass()
    expected = coupling * 1.0**2 / 24  # T=1, dofs=1
    torch.testing.assert_close(m_eff**2, torch.full((2,), expected), rtol=2e-2, atol=0)


def test_partner_solves_self_consistent_thermal_mass():
    """The equilibrium partner with a self-energy func solves m^2 = m_vac^2 + coupling*eta_eq(m)
    analytically: decoupled from the network, exact at convergence."""
    torch.set_default_dtype(torch.float64)
    coupling = 0.7
    p = _boson(1.0)
    partner = p.equilibrium_partner
    partner.set_self_energy_func(lambda: coupling * partner.get_eta_density())
    condition = torch.zeros(3, 0)
    partner.prepare(condition)

    m_vac = partner.get_mass(neglect_thermal=True)
    assert (partner.mass > m_vac).all()
    # self-consistency residual: m^2 - m_vac^2 == coupling * eta_eq(m), eta_eq at the converged mass
    Pi = coupling * partner.eta_density
    torch.testing.assert_close(partner.mass**2 - m_vac**2, Pi, rtol=1e-9, atol=1e-12)


def test_pretrain_flag_uses_self_consistent_partner_mass():
    """use_equilibrium_self_energy: the learned particle's mass tracks the partner's m_eff* (the
    decoupled equilibrium thermal mass), not the lagged learned eta."""
    torch.set_default_dtype(torch.float64)
    coupling = 0.5
    p = _boson(1.0)
    partner = p.equilibrium_partner
    partner.set_self_energy_func(lambda: coupling * partner.get_eta_density())
    p.set_self_energy_func(lambda: coupling * _lagged_self_energy_eta(p, p.condition))
    p.use_equilibrium_self_energy = True

    condition = torch.zeros(2, 0)
    p.prepare(condition)
    torch.testing.assert_close(p.mass, partner.mass)
    # n_eq reference is now at m_eff* (not the vacuum mass), so it includes the thermal shift
    assert (partner.mass > partner.get_mass(neglect_thermal=True)).all()


def test_no_self_energy_partner_neglects_thermal():
    """Without a partner self-energy func, prepare keeps the vacuum mass (LO unchanged)."""
    torch.set_default_dtype(torch.float64)
    p = _boson(1.0)
    p.equilibrium_partner.prepare(torch.zeros(2, 0))
    torch.testing.assert_close(
        p.equilibrium_partner.mass, p.equilibrium_partner.get_mass(neglect_thermal=True)
    )
