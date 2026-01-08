import pytest
import torch
from torchquad import set_log_level

from beans.particle import Particle, ParticleData


class DummyNetWithOneOutput(torch.nn.Module):
    # Note: This dummy network gives weird numerical results
    def __init__(self, in_channels=1, out_channels=1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

    def forward(self, x):
        assert x.shape[-1] == self.in_channels
        x = x[..., [0]].expand(*x.shape[:-1], self.out_channels)
        return torch.randn_like(x)


@pytest.mark.parametrize("is_boson", [True])
@pytest.mark.parametrize("mass", [0.0])
@pytest.mark.parametrize("dofs", [1])
@pytest.mark.parametrize("alpha_type", ["phasespace_factor", "energy_density", "number_density"])
@pytest.mark.parametrize("generator_type", ["beta", "gamma"])
def test_shapes(
    is_boson, mass, dofs, alpha_type, generator_type, quantity_name="number_density", N=1
):
    torch.set_default_dtype(torch.float64)
    set_log_level("WARNING")

    net_alpha = DummyNetWithOneOutput()

    def net_momentum(in_channels, out_channels):
        return DummyNetWithOneOutput(in_channels=in_channels, out_channels=out_channels)

    data = ParticleData(is_boson=is_boson, mass=mass, dofs=dofs)

    distribution_function = Particle(
        net_alpha=net_alpha,
        net_momentum=net_momentum,
        data=data,
        alpha_type=alpha_type,
        generator_type=generator_type,
    )

    x = torch.tensor([1]).repeat(N)

    quantity = distribution_function._get_global_quantity(quantity_name, x)
    assert quantity.shape == (N,)
    assert torch.isfinite(quantity).all()
    assert torch.all(quantity >= 0)

    y, prob_y = distribution_function.sample_momentum(x, nsamples=42)
    assert y.shape == (N, 42)
    assert prob_y.shape == (N, 42)
    assert torch.isfinite(y).all()
    assert torch.isfinite(prob_y).all()
