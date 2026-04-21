import pytest
import torch
from tqdm.auto import tqdm

from beans.mlp import MLP
from beans.particle import LearnedParticle


@pytest.mark.parametrize("mass", [0.0, 1.0])
@pytest.mark.parametrize("is_boson", [True, False])
@pytest.mark.parametrize("dofs", [1, 3])
@pytest.mark.parametrize("temperature", [1e0, 1e-2, 1e2])
@pytest.mark.parametrize("const_shape", [False, True])
def test_shapes(mass, is_boson, dofs, temperature, const_shape, batchsize=16, nsamples=100):
    """Call basic functions and check that shapes match"""
    torch.set_default_dtype(torch.float64)

    def net(in_channels, out_channels):
        return MLP(
            in_channels=in_channels,
            out_channels=out_channels,
            hidden_channels=32,
            hidden_layers=2,
        )

    particle = LearnedParticle(
        net=net,
        mass=mass,
        temperature=temperature,
        is_boson=is_boson,
        dofs=dofs,
        const_shape=const_shape,
    )
    u = torch.rand(batchsize)
    particle.fill_cache(u)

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

    particle.clear_cache()


@pytest.mark.parametrize("mass", [0.0, 1.0])
def test_fermion_f_le_1(mass, temperature=1, iterations=100):
    """Check that a trained network can not break f<=1 for fermions"""
    torch.set_default_dtype(torch.float64)

    def net(in_channels, out_channels):
        return MLP(
            in_channels=in_channels,
            out_channels=out_channels,
            hidden_channels=32,
            hidden_layers=2,
        )

    particle = LearnedParticle(
        net=net,
        mass=mass,
        temperature=temperature,
        is_boson=False,
    )
    u = torch.zeros(1)

    optim = torch.optim.Adam(particle.parameters(), lr=1e-3, maximize=True)
    y = torch.linspace(1e-3, 10, 1000).unsqueeze(0)

    for _ in (
        pbar := tqdm(range(iterations), total=iterations, dynamic_ncols=True, leave=True, desc="")
    ):
        particle.fill_cache(u)
        f = particle.get_f(y)
        fmax = f.max()
        fmax.backward()
        optim.step()
        pbar.set_description(f"max(f) = {fmax:.4f}")
        particle.clear_cache()

        assert fmax.item() <= 1
