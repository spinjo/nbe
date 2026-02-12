import pytest
import torch
from tqdm.auto import tqdm

from beans.networks.mlp import MLP
from beans.particle import Particle


@pytest.mark.parametrize("mass", [0.0, 1.0])
@pytest.mark.parametrize("is_boson", [True, False])
@pytest.mark.parametrize("dofs", [1, 3])
def test_shapes(mass, is_boson, dofs, fix_alpha=True, batchsize=16, nsamples=100):
    """Call basic functions and check that shapes match"""
    torch.set_default_dtype(torch.float64)

    def net(out_channels):
        return MLP(in_channels=2, out_channels=out_channels, hidden_channels=32, hidden_layers=2)

    particle = Particle(
        net=net,
        mass=mass,
        is_boson=is_boson,
        dofs=dofs,
        fix_alpha=fix_alpha,
    )
    x = torch.randn(batchsize).exp()
    particle.fill_cache(x)

    alpha_density = particle.get_alpha_density()
    pressure_density = particle.get_pressure_density()
    energy_density = particle.get_energy_density()
    number_density = particle.get_number_density()
    assert alpha_density.shape == (batchsize,)
    assert pressure_density.shape == (batchsize,)
    assert energy_density.shape == (batchsize,)
    assert number_density.shape == (batchsize,)

    y, log_prob_original = particle.sample_y(nsamples=nsamples)
    assert y.shape == (batchsize, nsamples)

    log_prob = particle.get_log_prob(y)
    f = particle.get_f(y)
    assert f.shape == y.shape
    torch.testing.assert_close(log_prob, log_prob_original)
    if not is_boson:
        assert torch.all(f <= 1)

    particle.clear_cache()


@pytest.mark.parametrize("mass", [0.0, 1.0])
def test_fermion_f_le_1(mass, fix_alpha=True, iterations=100):
    """Check that a trained network can not break f<=1 for fermions"""
    torch.set_default_dtype(torch.float64)

    def net(out_channels):
        return MLP(in_channels=2, out_channels=out_channels, hidden_channels=32, hidden_layers=2)

    particle = Particle(
        net=net,
        mass=mass,
        is_boson=False,
        fix_alpha=fix_alpha,
    )
    x = torch.ones(1)

    optim = torch.optim.Adam(particle.parameters(), lr=1e-3, maximize=True)
    y = torch.linspace(1e-3, 10, 1000).unsqueeze(0)

    for _ in (
        pbar := tqdm(range(iterations), total=iterations, dynamic_ncols=True, leave=True, desc="")
    ):
        particle.fill_cache(x)
        f = particle.get_f(y)
        fmax = f.max()
        fmax.backward()
        optim.step()
        pbar.set_description(f"max(f) = {fmax:.4f}")
        particle.clear_cache()

        assert fmax.item() <= 1
