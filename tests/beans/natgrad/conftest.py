"""Doubles and helpers for the natgrad tests: a toy per-sample particle, a dense operator stand-in,
and the torch.func plumbing the optimizer wraps."""

import torch
import torch.func
from torch import nn

from beans.mlp import MLP
from beans.particle import _DirectParams


class ToyParticle(nn.Module):
    """p(y; theta) = exp(sum_k alpha_k exp(-k y)) with alpha = net(condition), no constants."""

    solver_diag_shift = None  # the plain-attribute surface the optimizer reads

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, condition, y):  # condition (condition_dim,), y scalar -> scalar
        alpha = self.net(condition.unsqueeze(0)).squeeze(0)
        k = torch.arange(alpha.shape[-1], dtype=y.dtype, device=y.device)
        return torch.exp((alpha * torch.exp(-k * y)).sum())

    def natgrad_constants(self, condition):
        return ()

    def density(self, condition, y):
        return torch.func.vmap(self)(condition, y)


class DenseOp:
    """Operator double holding a fixed dense J."""

    def __init__(self, J):
        self.J = J


def named_theta(particle):
    """The trainable named parameters, in the optimizer's ordering."""
    return {n: p for n, p in particle.named_parameters() if p.requires_grad}


def functional_forward(particle):
    """fn(theta, *args_s) -> scalar: the pure per-sample forward the Jacobian differentiates."""

    def fn(theta, *args_s):
        return torch.func.functional_call(particle, theta, args_s)

    return fn


def per_sample_grads(particle, args):
    """vmap(grad(forward)) over batched args: a pytree of (Ns, *param_shape)."""
    fn = functional_forward(particle)
    in_dims = (None,) + (0,) * len(args)
    return torch.func.vmap(torch.func.grad(fn), in_dims=in_dims)(named_theta(particle), *args)


def make_const_case(Na=4, Ns=8, seed=0, scale=0.1):
    """A ToyParticle over _DirectParams (identity Jtheta) with condition=(Ns, 0)."""
    torch.manual_seed(seed)
    particle = ToyParticle(_DirectParams(num_params=Na, init_scale=scale))
    return dict(
        particle=particle,
        param=particle.net.generator_params,
        condition=torch.empty(Ns, 0),
        y=torch.linspace(0.2, 2.0, Ns),
        Na=Na,
        Ns=Ns,
    )


def make_mlp_case(condition_dim=2, Na=4, Ns=8, seed=0):
    """A ToyParticle over a Linear head, so condition_dim > 0 and Jtheta is dense."""
    torch.manual_seed(seed)
    return dict(
        particle=ToyParticle(nn.Linear(condition_dim, Na)),
        condition=0.3 * torch.randn(Ns, condition_dim),
        y=torch.linspace(0.2, 2.0, Ns),
        Na=Na,
        Ns=Ns,
    )


def make_const_input_mlp_case(Na=4, Ns=8, seed=0):
    """A ToyParticle over a force_mlp-style MLP: in_channels=0, bias-only first layer."""
    torch.manual_seed(seed)
    net = MLP(in_channels=0, out_channels=Na, hidden_channels=8, hidden_layers=2, activation="tanh")
    return dict(
        particle=ToyParticle(net),
        condition=torch.empty(Ns, 0),
        y=torch.linspace(0.2, 2.0, Ns),
        Na=Na,
        Ns=Ns,
    )
