import pytest
import torch

from beans.mlp import MLP
from beans.particle import LearnedParticle


@pytest.mark.parametrize(
    "mass,is_boson,dofs,temperature",
    [
        (0.0, True, 1, 1e0),  # massless boson, baseline T
        (1.0, False, 3, 1e0),  # massive fermion, multi-dim dofs
        (1.0, True, 1, 1e-2),  # massive boson, low T
        (0.0, False, 1, 1e2),  # massless fermion, high T
    ],
)
def test_shapes(mass, is_boson, dofs, temperature, batchsize=16, nsamples=100):
    """Call basic functions and check that shapes match"""
    torch.set_default_dtype(torch.float64)

    def net(in_channels, out_channels):
        return MLP(
            in_channels=in_channels, out_channels=out_channels, hidden_channels=32, hidden_layers=2
        )

    particle = LearnedParticle(
        net=net,
        condition_dim=1,
        mass=mass,
        temperature=temperature,
        is_boson=is_boson,
        dofs=dofs,
    )
    u = torch.rand(batchsize, 1)
    particle.prepare(u)

    eta_density = particle.get_eta_density()
    pressure_density = particle.get_pressure_density()
    energy_density = particle.get_energy_density()
    number_density = particle.get_number_density()
    assert eta_density.shape == (batchsize,)
    assert pressure_density.shape == (batchsize,)
    assert energy_density.shape == (batchsize,)
    assert number_density.shape == (batchsize,)

    y, log_prob_original = particle.sample(nsamples=nsamples)
    assert y.shape == (batchsize, nsamples)

    log_prob = particle.get_log_prob(y)
    f = particle.get_f(y)
    assert f.shape == y.shape
    torch.testing.assert_close(log_prob, log_prob_original)
    if not is_boson:
        assert torch.all(f <= 1)
