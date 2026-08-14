import pytest
import torch
import torch.func
from torch import nn

from beans.mlp import MLP
from beans.particle import _DirectParams


class ToyParticle(nn.Module):
    """Stand-in for the natgrad per-sample interface: a pure per-sample forward
    p(y; theta) = exp(sum_k alpha_k * exp(-k*y)) with alpha = net(condition), and empty constants."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, condition, y):  # condition (condition_dim,), y scalar -> scalar
        alpha = self.net(condition.unsqueeze(0)).squeeze(0)
        k = torch.arange(alpha.shape[-1], dtype=y.dtype, device=y.device)
        return torch.exp((alpha * torch.exp(-k * y)).sum())

    def natgrad_constants(self, condition):
        return ()

    def density(
        self, condition, y
    ):  # batched convenience (the GD-baseline residual in test_optimizer)
        return torch.func.vmap(self)(condition, y)


class TinyMLP(nn.Module):
    """A small condition_dim>0 net so Jtheta != I, exercising the full chain rule end to end."""

    def __init__(self, condition_dim: int, Na: int):
        super().__init__()
        self.lin = nn.Linear(condition_dim, Na)

    def forward(self, condition):  # (Ns, condition_dim) -> (Ns, Na)
        return self.lin(condition)


class DenseOp:
    """Minimal operator double wrapping a fixed dense J; the 'pytree' is the flat vector itself."""

    def __init__(self, J):
        self.J = J

    def assemble(self, chunk_size=None):
        return self.J

    def flatten(self, tree):
        return tree

    def unflatten(self, vec):
        return vec


def flat_funcs(particle):
    """(theta, flatten, unflatten) matching the optimizer's named-parameter ordering."""
    theta = {n: p for n, p in particle.named_parameters() if p.requires_grad}
    names = list(theta.keys())
    shapes = [theta[n].shape for n in names]

    def flatten(tree):
        return torch.cat([tree[n].reshape(-1) for n in names])

    def unflatten(vec):
        out, off = {}, 0
        for n, sh in zip(names, shapes, strict=True):
            ne = sh.numel()
            out[n] = vec[off : off + ne].reshape(sh)
            off += ne
        return out

    return theta, flatten, unflatten


@pytest.fixture(autouse=True)
def _fp64():
    """fp64 throughout: the Gauss-Newton solve's conditioning depends on it."""
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(prev)


@pytest.fixture
def dense_op():
    return DenseOp


@pytest.fixture
def get_flat_funcs():
    return flat_funcs


@pytest.fixture
def make_const_case():
    """Factory: a ToyParticle over _DirectParams (identity Jtheta) + condition=(Ns,0) + y."""

    def _make(Na=4, Ns=8, seed=0, scale=0.1):
        torch.manual_seed(seed)
        particle = ToyParticle(_DirectParams(num_params=Na, init_scale=scale))
        param = particle.net.generator_params
        condition = torch.empty(Ns, 0)
        y = torch.linspace(0.2, 2.0, Ns)
        return dict(particle=particle, param=param, condition=condition, y=y, Na=Na, Ns=Ns)

    return _make


@pytest.fixture
def make_mlp_case():
    """Factory: a ToyParticle over TinyMLP (condition_dim>0, dense Jtheta)."""

    def _make(condition_dim=2, Na=4, Ns=8, seed=0):
        torch.manual_seed(seed)
        particle = ToyParticle(TinyMLP(condition_dim, Na))
        condition = 0.3 * torch.randn(Ns, condition_dim)
        y = torch.linspace(0.2, 2.0, Ns)
        return dict(particle=particle, condition=condition, y=y, Na=Na, Ns=Ns)

    return _make


@pytest.fixture
def make_const_input_mlp_case():
    """Factory: a ToyParticle over a force_mlp-style MLP (in_channels=0, bias-only first layer)."""

    def _make(Na=4, Ns=8, seed=0):
        torch.manual_seed(seed)
        net = MLP(
            in_channels=0, out_channels=Na, hidden_channels=8, hidden_layers=2, activation="tanh"
        )
        particle = ToyParticle(net)
        condition = torch.empty(Ns, 0)
        y = torch.linspace(0.2, 2.0, Ns)
        return dict(particle=particle, condition=condition, y=y, Na=Na, Ns=Ns)

    return _make
