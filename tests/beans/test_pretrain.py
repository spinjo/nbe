import pytest
import torch

from beans.particle import LearnedParticle
from beans.pretrain import (
    Z_DECADES,
    equilibrium_pretrain_closure,
    pretrain_support,
    validation_grid,
)


@pytest.fixture(autouse=True)
def _fp64():
    torch.set_default_dtype(torch.float64)


def _particle(temperature=1.0, mass=0.0):
    return LearnedParticle(
        num_rho=0,
        mass=mass,
        is_boson=True,
        temperature=temperature,
        dofs=1,
        generator_kwargs=dict(n_dist=8, conc_mean=2, conc_std=5, rate_mean=1, rate_std=1),
    )


def test_validation_grid_spans_the_fit_window():
    """validation_grid is the deterministic log-spaced z=y/T grid over Z_DECADES."""
    g = validation_grid(257)
    lo, hi = Z_DECADES
    assert g.shape == (257,)
    torch.testing.assert_close(g[0], torch.tensor(10.0**lo))
    torch.testing.assert_close(g[-1], torch.tensor(10.0**hi))
    dlog = g.log10().diff()
    torch.testing.assert_close(dlog, dlog[0].expand_as(dlog))


def test_pretrain_support_is_log_uniform_over_the_window():
    """The draw is log-uniform on [10^lo, 10^hi]*T -- the same measure validation_grid spans."""
    torch.manual_seed(0)
    p = _particle()
    rho0 = torch.zeros(1, p.num_rho)
    y = pretrain_support(p, rho0, 200_000)
    lo, hi = Z_DECADES
    assert y.shape == (200_000,)
    assert (y >= 10.0**lo).all() and (y <= 10.0**hi).all()
    # uniform in log10(y): quartiles land on the window's quartiles
    q = y.log10().quantile(torch.tensor([0.25, 0.5, 0.75]))
    want = torch.tensor([lo + 0.25 * (hi - lo), lo + 0.5 * (hi - lo), lo + 0.75 * (hi - lo)])
    torch.testing.assert_close(q, want, atol=2e-2, rtol=0)


def test_pretrain_support_scales_with_temperature_and_ignores_theta():
    """The support is a FIXED measure: it depends on the particle only through its temperature, so
    training cannot move it (that theta-dependence is what makes a self-sampled draw a moving
    objective)."""
    p = _particle(temperature=2.5)
    rho0 = torch.zeros(1, p.num_rho)

    torch.manual_seed(0)
    y_before = pretrain_support(p, rho0, 1000)
    with torch.no_grad():  # an arbitrary, large move of the fitted parameters
        p.net.generator_params.add_(torch.randn_like(p.net.generator_params))
    torch.manual_seed(0)
    y_after = pretrain_support(p, rho0, 1000)
    torch.testing.assert_close(y_after, y_before, rtol=0, atol=0)

    lo, hi = Z_DECADES
    assert (y_before >= 2.5 * 10.0**lo).all() and (y_before <= 2.5 * 10.0**hi).all()


def test_equilibrium_closure_targets_equilibrium_g_on_its_own_support():
    """The closure emits (rho, y, equilibrium_g(y), None) per particle, rho broadcast to the batch."""
    torch.manual_seed(0)
    particles = [_particle(), _particle(mass=1.0)]
    rho0 = torch.zeros(1, particles[0].num_rho)
    batch = equilibrium_pretrain_closure(particles, rho0, 64)()

    assert len(batch) == 2
    for p, (rho, y, target, weights) in zip(particles, batch, strict=True):
        assert weights is None
        assert y.shape == (64,) and rho.shape == (64, p.num_rho)
        p.prepare(rho0)
        torch.testing.assert_close(target, p.equilibrium_g(y))
