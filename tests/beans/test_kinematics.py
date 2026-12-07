"""Lorentz frames: the two-body z-axis transform and the on-shell rest-frame boost."""

import torch

from beans.kinematics import (
    onshell_restframe_boost,
    trafo_to_z_axis,
)


def sample_momenta(N, mass=None):
    """Random on-shell four-momenta (E, p) with log-normal masses unless given."""
    if mass is None:
        mass = torch.randn(N).exp()
    p3 = torch.randn(N, 3)
    E = (mass**2 + p3.square().sum(dim=-1)).sqrt()
    p = torch.cat([E.unsqueeze(-1), p3], dim=-1)
    return p, mass


def _mass(p):
    return (p[..., :1].square() - p[..., 1:].square().sum(-1, keepdim=True)).sqrt()


def test_trafo_to_z_axis(N=1000):
    """The two-body transform is invertible, puts p1+p2 at rest and both legs on the z axis."""
    p1 = sample_momenta(N)[0]
    p2 = sample_momenta(N)[0]
    psum = p1 + p2

    trafo, trafo_inv = trafo_to_z_axis(p1, psum, _mass(psum))

    expect_unit = torch.einsum("...ij,...jk->...ik", trafo_inv, trafo)
    unit = torch.eye(4).expand_as(expect_unit)
    torch.testing.assert_close(expect_unit, unit, atol=1e-6, rtol=1e-6)

    psum_prime = torch.einsum("...ij,...j->...i", trafo, psum)
    expect_zero = psum_prime[..., 1:]
    torch.testing.assert_close(expect_zero, torch.zeros_like(expect_zero), atol=1e-6, rtol=1e-6)
    mass = (psum[..., 0] ** 2 - psum[..., 1:].square().sum(dim=-1)).sqrt()
    expect_mass = psum_prime[..., 0]
    torch.testing.assert_close(expect_mass, mass, atol=1e-6, rtol=1e-6)

    p1_prime = torch.einsum("...ij,...j->...i", trafo, p1)
    p2_prime = torch.einsum("...ij,...j->...i", trafo, p2)
    expect_zero_1 = p1_prime[..., 1:2]
    expect_zero_2 = p2_prime[..., 1:2]
    torch.testing.assert_close(expect_zero_1, torch.zeros_like(expect_zero_1), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(expect_zero_2, torch.zeros_like(expect_zero_2), atol=1e-6, rtol=1e-6)


def _decay_energy_error(y_over_m):
    """|sum E_lab - E1| / E1 of a massless back-to-back pair boosted to the lab."""
    m = torch.tensor([[1.0]], dtype=torch.float64)
    y = torch.tensor([[y_over_m]], dtype=torch.float64)
    E1 = (y.square() + m.square()).sqrt()
    zero = torch.zeros_like(y)
    reflected = torch.stack([E1, zero, zero, -y], dim=-1)  # rest -> lab is the reflected p1's boost
    trafo_inv = onshell_restframe_boost(reflected, m.unsqueeze(-1))
    daughters = torch.tensor([[0.5, 0.0, 0.0, 0.5], [0.5, 0.0, 0.0, -0.5]], dtype=torch.float64)
    lab = daughters @ trafo_inv[0, 0].T
    return float(((lab[:, 0].sum() - E1) / E1).abs())


def test_onshell_boost_is_a_lorentz_boost_to_rest_and_stays_exact_when_hot():
    """L^T g L = g and L p = (m, 0, 0, 0); at y/m 1e5 energy conservation holds to eps, where
    1 - beta^2 would lose eps*gamma^2."""
    p = torch.tensor([[2.0, 0.3, -0.4, 1.1]], dtype=torch.float64)
    L = onshell_restframe_boost(p, _mass(p))[0]
    g = torch.diag(torch.tensor([1.0, -1.0, -1.0, -1.0], dtype=torch.float64))
    torch.testing.assert_close(L.T @ g @ L, g, rtol=1e-12, atol=1e-12)
    rest = torch.cat([_mass(p)[0], torch.zeros(3, dtype=torch.float64)])
    torch.testing.assert_close(L @ p[0], rest, rtol=1e-12, atol=1e-12)
    assert _decay_energy_error(1e5) < 1e-14
