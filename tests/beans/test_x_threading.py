"""logx threading into get_mass (particle) and get_hubble (bath)."""

import math

import torch

from beans.bath import Bath
from beans.particle import LearnedParticle

GEN_KWARGS = dict(conc_mean=2, conc_std=5, rate_mean=1, rate_std=1, num_quad=32)


def _particle(mass, is_boson=True, **kwargs):
    return LearnedParticle(
        condition_dim=0,
        mass=mass,
        is_boson=is_boson,
        temperature=1.0,
        dofs=1,
        generator_kwargs=dict(n_dist=5, **GEN_KWARGS),
        **kwargs,
    )


def test_set_logx_default_is_zero():
    torch.set_default_dtype(torch.float64)
    p = _particle(mass=2.0)  # mass0 == 1.0
    assert p._logx == 0.0
    p.prepare(torch.zeros(1, 0))
    torch.testing.assert_close(p.get_mass(), torch.full((1,), 2.0))


def test_set_logx_scales_mass():
    """Effective mass scales linearly: x*mass/mass0, x=exp(logx)."""
    torch.set_default_dtype(torch.float64)
    p = _particle(mass=2.0)
    p.prepare(torch.zeros(1, 0))
    m1 = p.get_mass().clone()

    p.set_logx(math.log(3.0))
    p.prepare(torch.zeros(1, 0))
    m2 = p.get_mass()

    assert torch.isfinite(m2).all()
    torch.testing.assert_close(m2, 3.0 * m1)


def test_set_logx_propagates_to_partner():
    """set_logx propagates to the equilibrium partner."""
    torch.set_default_dtype(torch.float64)
    p = _particle(mass=2.0)
    p.set_logx(math.log(3.0))
    assert p.equilibrium_partner._logx == math.log(3.0)

    p.prepare(torch.zeros(1, 0))
    torch.testing.assert_close(p.equilibrium_partner.get_mass(), torch.full((1,), 6.0))


def test_set_logx_scales_hubble():
    """Massless particle: energy density is x-independent, so H ∝ 1/x via mP ∝ x."""
    torch.set_default_dtype(torch.float64)
    p = _particle(mass=0.0)
    bath = Bath([p], mP=1e10, mass0=1.0)
    condition = torch.zeros(1, 0)

    p.prepare(condition)
    H1 = bath.get_hubble()

    p.set_logx(math.log(2.0))
    p.prepare(condition)
    H2 = bath.get_hubble()

    assert torch.isfinite(H2).all()
    torch.testing.assert_close(H2, H1 / 2)
