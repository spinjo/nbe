import math
from functools import partial

import pytest
import torch

from ..conftest import direct_particle

_particle = partial(direct_particle, n_dist=5)


def test_matches_detbal_inline_formula():
    """p*(y) equals detbal's inline prob_true expression recomputed independently (same flat shape).

    A massive boson, so eta_true is the partner's live eta_density rather than the massless
    boson's analytic substitute."""
    particle = _particle(mass=2.0)
    particle.prepare(torch.zeros(1, 0))
    y = torch.linspace(0.05, 8.0, 64)

    energy = particle.get_energy(y)
    f_true = 1.0 / ((energy / particle.temperature).exp() - particle.sign)
    eta_true = particle.equilibrium_partner.eta_density.squeeze()
    expected = particle.dofs * y**2 / (4 * math.pi**2 * energy * eta_true) * f_true

    p = particle.equilibrium_density(y)
    assert p.shape == (64,)
    torch.testing.assert_close(p, expected, rtol=0, atol=0)


def test_is_normalized_density():
    """p*(y) integrates to 1: the massless boson is normalized by the analytic dofs*T^2/24."""
    particle = _particle(temperature=1.0)
    particle.prepare(torch.zeros(1, 0))
    y = torch.linspace(1e-6, 50.0, 200_000)

    integral = torch.trapezoid(particle.equilibrium_density(y), y)
    assert abs(integral.item() - 1.0) < 1e-4


def test_analytic_massless_shape():
    """For the massless boson p*(y) is proportional to the Bose form y/(exp(y/T)-1), so the ratio
    is constant to round-off."""
    T = 2.0
    particle = _particle(temperature=T)
    particle.prepare(torch.zeros(1, 0))
    y = 10 ** torch.linspace(-2, 2, 5000) * T

    bose = y / ((y / T).exp() - 1.0)
    ratio = particle.equilibrium_density(y) / bose
    assert (ratio.std() / ratio.mean()).item() < 1e-9


def test_shape_and_positive():
    """Flat (Ns,) y -> finite, strictly-positive (Ns,)."""
    particle = _particle()
    particle.prepare(torch.zeros(1, 0))
    y = torch.linspace(0.05, 12.0, 100)

    p = particle.equilibrium_density(y)
    assert p.shape == (100,)
    assert torch.isfinite(p).all()
    assert (p > 0).all()


def test_occupancy_not_partner_truncated_series_at_small_y():
    """Exact _equilibrium_f vs the partner's truncated k-series get_f: >10% apart at small y,
    converged on the tail."""
    particle = _particle(n_dist=50, temperature=1.0)
    particle.prepare(torch.zeros(1, 0))

    y_small = torch.tensor([1e-2])  # z=0.01: deep in the truncation regime
    exact = particle._equilibrium_f(y_small)
    partner = particle.equilibrium_partner.get_f(y_small)
    assert ((exact - partner).abs() / exact).item() > 0.1

    y_tail = torch.tensor([3.0])  # where the series is well converged
    torch.testing.assert_close(
        particle._equilibrium_f(y_tail),
        particle.equilibrium_partner.get_f(y_tail),
        rtol=1e-6,
        atol=0,
    )


def test_requires_prepared_state():
    """The target reads particle state (mass for E, partner for eta_true), so prepare() must run
    first."""
    particle = _particle()
    with pytest.raises(AttributeError):
        particle.equilibrium_density(torch.linspace(0.1, 5.0, 8))


def test_massless_boson_eta_is_analytic():
    """The massless boson takes the analytic dofs*T^2/24, not the partner's truncated series."""
    T = 1.0
    particle = _particle(temperature=T)
    particle.prepare(torch.zeros(1, 0))

    eta = particle._equilibrium_eta()
    assert eta.item() == pytest.approx(particle.dofs * T**2 / 24)
    assert abs(eta.item() / particle.equilibrium_partner.eta_density.item() - 1.0) > 5e-3


@pytest.mark.parametrize("mass,is_boson", [(2.0, True), (0.0, False), (2.0, False)])
def test_eta_is_the_partner_except_massless_boson(mass, is_boson):
    """Massive bosons (geometric series) and fermions (Laguerre) keep the partner's eta."""
    particle = _particle(mass=mass, is_boson=is_boson)
    particle.prepare(torch.zeros(1, 0))
    torch.testing.assert_close(
        particle._equilibrium_eta(),
        particle.equilibrium_partner.eta_density,
        rtol=0,
        atol=0,
    )


# (is_boson, chem_pot): bosons need mu<mass (mu<=0 here); fermions are unrestricted.
@pytest.mark.parametrize(
    "is_boson,chem_pot", [(True, 0.0), (True, -0.5), (False, 0.0), (False, 0.7)]
)
def test_massive_is_normalized_density(is_boson, chem_pot):
    """For mass>0 the occupancy must be f(E), not f(y), and must carry chem_pot: p*(y) integrates
    to ~1 (the partner eta that normalizes it also carries chem_pot)."""
    particle = _particle(mass=1.5, is_boson=is_boson, chem_pot=chem_pot)
    particle.prepare(torch.zeros(1, 0))
    y = torch.linspace(1e-6, 60.0, 200_000)

    integral = torch.trapezoid(particle.equilibrium_density(y), y)
    assert abs(integral.item() - 1.0) < 0.01


@pytest.mark.parametrize("is_boson,chem_pot", [(True, -0.5), (False, 0.7)])
def test_equilibrium_f_matches_partner_get_f(is_boson, chem_pot):
    """The closed-form _equilibrium_f target equals the partner EquilibriumParticle's get_f at
    (T0, mu) -- so pretrain fits the same occupancy the partner reports."""
    particle = _particle(mass=1.2, is_boson=is_boson, chem_pot=chem_pot)
    particle.prepare(torch.zeros(1, 0))
    y = torch.linspace(0.05, 8.0, 64)
    f_target = particle._equilibrium_f(y)
    f_partner = particle.equilibrium_partner.get_f(y.unsqueeze(0)).squeeze(0)
    torch.testing.assert_close(f_target, f_partner)
