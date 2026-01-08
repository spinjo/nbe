import pytest
import torch
from madevent7 import TPropagatorMapping

from beans.physics.kinematics import restframe_boost, trafo_to_z_axis


def sample_momenta(N, mass=None):
    if mass is None:
        mass = torch.randn(N).exp()
    p3 = torch.randn(N, 3)
    E = (mass**2 + p3.square().sum(dim=-1)).sqrt()
    p = torch.cat([E.unsqueeze(-1), p3], dim=-1)
    return p, mass


def test_restframe_boost(N=1000):
    torch.set_default_dtype(torch.float64)
    p, mass = sample_momenta(N)

    boost = restframe_boost(p)
    p_rest = torch.einsum("...ij,...j->...i", boost, p)
    expect_zero = p_rest[..., 1:]
    torch.testing.assert_close(expect_zero, torch.zeros_like(expect_zero), atol=1e-6, rtol=1e-6)
    expect_mass = p_rest[..., 0]
    torch.testing.assert_close(expect_mass, mass, atol=1e-6, rtol=1e-6)


def test_trafo_to_z_axis(N=1000):
    torch.set_default_dtype(torch.float64)
    p1 = sample_momenta(N)[0]
    p2 = sample_momenta(N)[0]
    psum = p1 + p2

    trafo, trafo_inv = trafo_to_z_axis(p1, p2)

    # test invertibility
    expect_unit = torch.einsum("...ij,...jk->...ik", trafo_inv, trafo)
    unit = torch.eye(4).expand_as(expect_unit)
    torch.testing.assert_close(expect_unit, unit, atol=1e-6, rtol=1e-6)

    # test that p1+p2 is still transformed to restframe
    psum_prime = torch.einsum("...ij,...j->...i", trafo, psum)
    expect_zero = psum_prime[..., 1:]
    torch.testing.assert_close(expect_zero, torch.zeros_like(expect_zero), atol=1e-6, rtol=1e-6)
    mass = (psum[..., 0] ** 2 - psum[..., 1:].square().sum(dim=-1)).sqrt()
    expect_mass = psum_prime[..., 0]
    torch.testing.assert_close(expect_mass, mass, atol=1e-6, rtol=1e-6)

    # test that p1_x = p1_y = p2_x = p2_y = 0 in the new frame
    p1_prime = torch.einsum("...ij,...j->...i", trafo, p1)
    p2_prime = torch.einsum("...ij,...j->...i", trafo, p2)
    expect_zero_1 = p1_prime[..., 1:2]
    expect_zero_2 = p2_prime[..., 1:2]
    torch.testing.assert_close(expect_zero_1, torch.zeros_like(expect_zero_1), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(expect_zero_2, torch.zeros_like(expect_zero_2), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("mass_zero", [True])
def test_madevent7_agreement(mass_zero, N=1000):
    torch.set_default_dtype(torch.float64)
    mass = torch.zeros(N) if mass_zero else None
    p1 = sample_momenta(N, mass=mass)[0]
    p2 = sample_momenta(N, mass=mass)[0]
    praw = torch.stack([p1, p2], dim=-2)
    psum = praw.sum(dim=-2)

    trafo, trafo_inv = trafo_to_z_axis(p1, p2)

    # generate events with madevent7
    # madevent7 applies a global boost to align the initial state with the z-axis
    s = psum[..., 0] ** 2 - psum[..., 1:].square().sum(dim=-1)
    e_cm = s.sqrt()
    mapping = TPropagatorMapping(integration_order=[0], invariant_power=0.7)
    r1, r2 = torch.rand((N, 2)).unbind(dim=-1)
    mass_zero = torch.zeros(N)
    inputs = [r1, r2, e_cm, mass_zero, mass_zero]
    p_madevent = mapping.map_forward(inputs)[0]
    p_madevent = torch.stack(p_madevent, dim=-2)

    # check that madevent7 frame agrees with our transformation
    p_raw_prime = torch.einsum("...ij,...kj->...ki", trafo, praw)
    torch.testing.assert_close(p_madevent[..., :2, :], p_raw_prime, atol=1e-6, rtol=1e-6)

    # check that madevent7 transformed back to global frame agrees with our inverse transform
    p_madevent_prime = torch.einsum("...ij,...kj->...ki", trafo_inv, p_madevent)
    torch.testing.assert_close(praw, p_madevent_prime[..., :2, :], atol=1e-6, rtol=1e-6)
