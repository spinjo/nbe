"""phi4: the NLO matter cut, the thermal self-energy Pi = coupling*eta, and the mixture export."""

import json
import math

import numpy as np
import pytest
import torch

from experiments.phi4.amplitude import matter_cut
from experiments.phi4.bath import (
    SingleParticle,
    _bind_partner_self_energy,
    _lagged_self_energy_eta,
)
from experiments.phi4.export import export_mixture, f_components
from tests.conftest import direct_particle


def test_loop_integral_scales_with_occupation():
    """The loop returns a normalized expectation without eta; the matter cut must carry it."""
    torch.manual_seed(0)
    particle = direct_particle(1.0)
    particle.prepare(torch.zeros(1, 0))
    Pabs, P0 = torch.tensor([[2.0]]), torch.tensor([[3.0]])
    torch.manual_seed(1)  # same loop draws both sides: only the eta prefactor may differ
    base, _ = matter_cut(particle, Pabs, P0, mc_samples=32)
    eta0 = float(particle.get_eta_density().reshape(-1)[0])

    gp = particle.net.generator_params  # uniform logit shift: doubles eta at fixed mixture shape
    gp.data.copy_(particle.generator.mixture.shift_log_norm(gp.data, math.log(2.0)))
    particle.prepare(torch.zeros(1, 0))
    torch.manual_seed(1)
    scaled, _ = matter_cut(particle, Pabs, P0, mc_samples=32)
    assert float(particle.get_eta_density().reshape(-1)[0]) == pytest.approx(2 * eta0)
    assert float(scaled.reshape(-1)[0]) == pytest.approx(2 * float(base.reshape(-1)[0]), rel=1e-6)


def test_bath_flag_switches_self_energy_source():
    p = direct_particle(1.0)
    with torch.no_grad():  # move the learned eta off the partner's, so the two sources differ
        p.net.generator_params.add_(0.3)
    bath = SingleParticle(0.5, [p], mP=1e10, mass0=1.0, include_NLO=True)
    condition = torch.zeros(2, 0)

    bath.self_energy_from_partner = True
    p.prepare(condition)
    torch.testing.assert_close(p.mass, p.equilibrium_partner.mass)

    bath.self_energy_from_partner = False
    p.prepare(condition)
    assert not torch.allclose(p.mass, p.equilibrium_partner.mass)


def test_lagged_eta_fallbacks_and_batch_alternation():
    """The march alternates B=1 and B=Ns; a plain shape-equality freshness check would drop it."""
    p = direct_particle(1.0)
    Ns = 5
    eta = _lagged_self_energy_eta(p, torch.zeros(4, 0))
    partner_eta = p.equilibrium_partner.eta_density.detach()
    torch.testing.assert_close(eta, partner_eta)

    p.prepare(torch.zeros(4, 0))
    torch.testing.assert_close(
        _lagged_self_energy_eta(p, torch.zeros(4, 0)), p.get_eta_density().detach()
    )
    eta = _lagged_self_energy_eta(p, torch.zeros(Ns, 0))  # unmappable batch
    assert eta.shape[0] == Ns
    torch.testing.assert_close(eta, p.equilibrium_partner.eta_density.detach())

    p.prepare(torch.zeros(1, 0))
    learned_1 = p.get_eta_density().detach()
    torch.testing.assert_close(_lagged_self_energy_eta(p, torch.zeros(Ns, 0)), learned_1)

    p.prepare(torch.zeros(1, 0).expand(Ns, -1))
    learned_ns = p.get_eta_density().detach()
    eta = _lagged_self_energy_eta(p, torch.zeros(1, 0))
    assert eta.shape[0] == 1
    torch.testing.assert_close(eta, learned_ns[:1])


@pytest.mark.parametrize("mass", [0.0, 1.0])
def test_self_energy_adds_linearly_to_mass2(mass):
    """Massless: Pi -> coupling*T^2/24, loose since the partner's truncated Bose series sits low."""
    coupling = 0.7
    p = direct_particle(mass)
    p.mass_shift = lambda: coupling * _lagged_self_energy_eta(p, p.condition)
    condition = torch.zeros(3, 0)
    p.prepare(condition)

    m_vac, m_eff = p.get_mass(vacuum=True), p.get_mass()
    assert (m_eff > m_vac).all()
    Pi = coupling * _lagged_self_energy_eta(p, condition)
    torch.testing.assert_close(m_eff**2 - m_vac**2, Pi)
    if mass == 0.0:
        torch.testing.assert_close(Pi, torch.full((3,), coupling / 24), rtol=2e-2, atol=0)


def test_partner_solves_self_consistent_thermal_mass():
    """m^2 = m_vac^2 + coupling*eta_eq(m) at the partner's converged mass."""
    coupling = 0.7
    p = direct_particle(1.0)
    _bind_partner_self_energy(p, coupling)
    partner = p.equilibrium_partner
    partner.prepare(torch.zeros(3, 0))

    m_vac = partner.get_mass(vacuum=True)
    assert (partner.mass > m_vac).all()
    Pi = coupling * partner.eta_density
    torch.testing.assert_close(partner.mass**2 - m_vac**2, Pi, rtol=1e-9, atol=1e-12)


def test_mixture_components_sum_to_f_and_export():
    """Exact split: f_bare is linear in the mixture and the fermion Pauli factor is shared per y."""
    torch.manual_seed(0)
    y = torch.logspace(-2, 2, 64)
    for is_boson in (True, False):
        for mass in (0.0, 1.0):
            p = direct_particle(mass=mass, is_boson=is_boson)
            p.set_logx(0.0)
            p.prepare(torch.zeros(1, p.condition_dim))
            comps = f_components(p, y.unsqueeze(0))
            assert comps.shape == (1, len(y), 8)
            assert torch.allclose(comps.sum(-1), p.get_f(y.unsqueeze(0)), rtol=1e-12)

    out = export_mixture(p, y, meta={"run_name": "unit"})
    assert out["g_components"].shape == (8, len(y))
    assert np.allclose(out["g_components"].sum(0), out["g_learned"], rtol=1e-12)
    assert np.all(np.diff(out["weights"]) <= 0)
    assert json.loads(out["meta"])["run_name"] == "unit"
