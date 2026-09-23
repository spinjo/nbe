"""A toy per-sample particle for the natgrad tests."""

import torch
import torch.func
from torch import nn

from beans.particle import _DirectParams


class ToyParticle(nn.Module):
    """p(y; theta) = exp(sum_k alpha_k exp(-k y)) with alpha = net(condition), no constants."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, condition, y):
        alpha = self.net(condition.unsqueeze(0)).squeeze(0)
        k = torch.arange(alpha.shape[-1], dtype=y.dtype, device=y.device)
        return torch.exp((alpha * torch.exp(-k * y)).sum())

    def natgrad_constants(self, condition):
        return ()

    def density(self, condition, y):
        return torch.func.vmap(self)(condition, y)


def make_const_case(Na=4, Ns=8, seed=0, scale=0.1):
    """A ToyParticle over _DirectParams with condition=(Ns, 0)."""
    torch.manual_seed(seed)
    particle = ToyParticle(_DirectParams(num_params=Na, init_scale=scale))
    return dict(
        particle=particle,
        param=particle.net.generator_params,
        condition=torch.empty(Ns, 0),
        y=torch.linspace(0.2, 2.0, Ns),
    )
