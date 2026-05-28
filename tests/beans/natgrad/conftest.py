import pytest
import torch
from torch import nn

from beans.mlp import MLP
from beans.particle import _DirectParams


class ToyHead:
    """Pure dual-mode density head: prob(params, y) = exp(sum_k params_k * exp(-k*y)); batched prob + scalar grad"""

    def __init__(self, Na: int):
        self.Na = Na

    def _features(self, y):                              # y (...): -> (..., Na)
        k = torch.arange(self.Na, dtype=y.dtype, device=y.device)
        return torch.exp(-k * y[..., None])

    def _prob_scalar(self, params, y):                      # params (Na,), y scalar -> scalar
        k = torch.arange(self.Na, dtype=params.dtype, device=params.device)
        return torch.exp((params * torch.exp(-k * y)).sum())

    def prob(self, params, y):                           # params (Ns, Na), y (Ns,) -> (Ns,)
        return torch.exp((params * self._features(y)).sum(-1))

    def prob_and_jac_alpha(self, params, y):             # -> p_hat (Ns,), J_alpha (Ns, Na)
        grad_and_val = torch.func.grad_and_value(self._prob_scalar, argnums=0)
        J_alpha, p_hat = torch.func.vmap(grad_and_val)(params, y)
        return p_hat, J_alpha


class TinyMLP(nn.Module):
    """A small num_rho>0 model so Jtheta != I, exercising the factored chain rule end to end."""

    def __init__(self, num_rho: int, Na: int):
        super().__init__()
        self.lin = nn.Linear(num_rho, Na)

    def forward(self, rho):                              # (Ns, num_rho) -> (Ns, Na)
        return self.lin(rho)


class DenseOp:
    """Minimal operator double wrapping a fixed dense J; the 'pytree' is the flat vector itself."""

    def __init__(self, J):
        self.J = J

    def assemble(self, chunk_size=None):
        return self.J

    def matvec(self, v):
        return self.J @ v

    def rmatvec(self, u):
        return self.J.T @ u

    def flatten(self, tree):
        return tree

    def unflatten(self, vec):
        return vec


def flat_funcs(model):
    """(params, flatten, unflatten) matching the optimizer's named-parameter ordering."""
    params = dict(model.named_parameters())
    names = list(params.keys())
    shapes = [params[n].shape for n in names]

    def flatten(tree):
        return torch.cat([tree[n].reshape(-1) for n in names])

    def unflatten(vec):
        out, off = {}, 0
        for n, sh in zip(names, shapes):
            ne = sh.numel()
            out[n] = vec[off:off + ne].reshape(sh)
            off += ne
        return out

    return params, flatten, unflatten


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
    """Factory: a _DirectParams model + ToyHead + rho=(Ns,0) + y, with small-random params."""
    def _make(Na=4, Ns=8, seed=0, scale=0.1):
        torch.manual_seed(seed)
        model = _DirectParams(num_params=Na, init_scale=scale)
        param = model.generator_params
        head = ToyHead(Na)
        rho = torch.empty(Ns, 0)
        y = torch.linspace(0.2, 2.0, Ns)
        return dict(model=model, head=head, param=param, rho=rho, y=y, Na=Na, Ns=Ns)
    return _make


@pytest.fixture
def make_mlp_case():
    """Factory: a TinyMLP (num_rho>0) model + ToyHead + rho + y."""
    def _make(num_rho=2, Na=4, Ns=8, seed=0):
        torch.manual_seed(seed)
        model = TinyMLP(num_rho, Na)
        head = ToyHead(Na)
        rho = 0.3 * torch.randn(Ns, num_rho)
        y = torch.linspace(0.2, 2.0, Ns)
        return dict(model=model, head=head, rho=rho, y=y, Na=Na, Ns=Ns)
    return _make


@pytest.fixture
def make_const_input_mlp_case():
    """Factory: a force_mlp MLP (in_channels=0, bias-only first layer); Jtheta != I, exercises assemble() == J_alpha @ Jtheta"""
    def _make(Na=4, Ns=8, seed=0):
        torch.manual_seed(seed)
        model = MLP(in_channels=0, out_channels=Na, hidden_channels=8, hidden_layers=2,
                    activation="tanh")
        head = ToyHead(Na)
        rho = torch.empty(Ns, 0)
        y = torch.linspace(0.2, 2.0, Ns)
        return dict(model=model, head=head, rho=rho, y=y, Na=Na, Ns=Ns)
    return _make
