import math

import pytest
import torch

from beans.particle import LearnedParticle

GEN_KWARGS = dict(conc_mean=2, conc_std=5, rate_mean=1, rate_std=1, num_quad=32)


@pytest.fixture(autouse=True)
def _fp64():
    torch.set_default_dtype(torch.float64)


def _particle(n_dist=5, mass=0.0, is_boson=True, temperature=1.0, **kwargs):
    """A detbal-like massless boson with the direct-params (condition_dim=0) head."""
    return LearnedParticle(
        condition_dim=0,
        mass=mass,
        is_boson=is_boson,
        temperature=temperature,
        dofs=1,
        generator_kwargs=dict(n_dist=n_dist, **GEN_KWARGS),
        **kwargs,
    )


def test_matches_detbal_inline_formula():
    """p*(y) equals detbal's inline prob_true expression recomputed independently (same flat shape)."""
    particle = _particle()
    particle.prepare(torch.zeros(1, 0))
    y = torch.linspace(0.05, 8.0, 64)

    f_true = 1.0 / ((y / particle.temperature).exp() - particle.sign)
    # eta_true: the partner's live eta_density, which normalizes f_true
    eta_true = particle.equilibrium_partner.eta_density.squeeze()
    energy = particle.get_energy(y)
    expected = particle.dofs * y**2 / (4 * math.pi**2 * energy * eta_true) * f_true

    p = particle.equilibrium_density(y)
    assert p.shape == (64,)
    torch.testing.assert_close(p, expected, rtol=0, atol=0)


def test_is_normalized_density():
    """p*(y) integrates to ~1; the k<=100 Bose truncation matches dofs*T^2/24/eta_true, ~0.6% off"""
    T = 1.0
    particle = _particle(temperature=T)
    particle.prepare(torch.zeros(1, 0))
    y = torch.linspace(1e-6, 50.0, 200_000)

    integral = torch.trapezoid(particle.equilibrium_density(y), y)
    eta_true = particle.equilibrium_partner.eta_density.squeeze()
    expected = particle.dofs * T**2 / 24 / eta_true  # analytic continuum integral / eta_true
    torch.testing.assert_close(integral, expected, rtol=0, atol=1e-4)
    assert abs(integral.item() - 1.0) < 0.01  # ~normalized; 0.6% off from k<=100 truncation


def test_analytic_massless_shape():
    """For the massless boson p*(y) is proportional to the Bose form y/(exp(y/T)-1): ratio constant to round-off"""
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


def test_not_partner_truncated_series_at_small_y():
    """equilibrium_density (exact f_true) vs partner's truncated-series log_prob: >10% apart at small y, agree on the tail"""
    particle = _particle(n_dist=50, temperature=1.0)
    particle.prepare(torch.zeros(1, 0))

    y_small = torch.tensor([1e-2])  # z=0.01: deep in the truncation regime
    exact = particle.equilibrium_density(y_small)
    partner = particle.equilibrium_partner.get_log_prob(y_small.unsqueeze(0)).exp().squeeze(0)
    assert ((exact - partner).abs() / exact).item() > 0.1

    y_tail = torch.tensor([3.0])  # where the series is well converged
    exact_tail = particle.equilibrium_density(y_tail)
    partner_tail = particle.equilibrium_partner.get_log_prob(y_tail.unsqueeze(0)).exp().squeeze(0)
    torch.testing.assert_close(exact_tail, partner_tail, rtol=1e-6, atol=0)


def test_requires_prepared_state():
    """The target reads particle state (mass for E, partner for eta_true), so it needs prepare() first."""
    particle = _particle()
    with pytest.raises(AttributeError):
        particle.equilibrium_density(torch.linspace(0.1, 5.0, 8))


def test_exact_eta_normalizes_massless_boson():
    """exact_eta swaps the truncated partner eta for the analytic dofs*T^2/24, so the massless-boson
    density integrates to 1 (the default truncated k<=100 series leaves it ~0.6% high)."""
    T = 1.0
    particle = _particle(temperature=T)
    particle.prepare(torch.zeros(1, 0))
    y = torch.linspace(1e-6, 60.0, 1_000_000)

    default = torch.trapezoid(particle.equilibrium_density(y), y).item()
    exact = torch.trapezoid(particle.equilibrium_density(y, exact_eta=True), y).item()
    assert abs(default - 1.0) > 5e-3  # truncated Bose series ~0.6% off
    assert abs(exact - 1.0) < 1e-4  # analytic eta -> normalized to trapz precision
    eta = particle._equilibrium_eta(exact_eta=True)
    assert eta.item() == pytest.approx(particle.dofs * T**2 / 24)  # the analytic continuum value


@pytest.mark.parametrize("mass,is_boson", [(2.0, True), (0.0, False), (2.0, False)])
def test_exact_eta_is_noop_except_massless_boson(mass, is_boson):
    """exact_eta only touches the massless boson; massive bosons (geometric series) and fermions
    (Laguerre) keep the already-exact partner eta."""
    particle = _particle(mass=mass, is_boson=is_boson)
    particle.prepare(torch.zeros(1, 0))
    torch.testing.assert_close(
        particle._equilibrium_eta(exact_eta=True),
        particle._equilibrium_eta(exact_eta=False),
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
