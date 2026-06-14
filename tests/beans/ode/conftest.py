"""Madspace-free doubles for the ODE-stepper tests."""

from collections import namedtuple

import pytest
import torch
import torch.func
from torch import nn

Step = namedtuple("Step", ["step_term", "std", "c_over_h"])


class ConstParticle(nn.Module):
    """g_hat(rho, y) = theta, independent of y."""

    def __init__(self, g0: float):
        super().__init__()
        self.theta = nn.Parameter(torch.tensor([float(g0)]))
        self.eps = torch.finfo(torch.get_default_dtype()).eps
        self._rho = None
        self._logx = 0.0

    def forward(self, rho, y, *consts):
        return self.theta[0] + 0.0 * y  # 0*y ties the output to the vmapped input

    def natgrad_constants(self, rho):
        return ()

    def fit_quantity(self, rho, y):
        return torch.func.vmap(self)(rho, y, *self.natgrad_constants(rho))

    def set_logx(self, logx):
        self._logx = float(logx)

    def prepare(self, rho):
        self._rho = rho

    def sample(self, n):
        z = torch.zeros(self._rho.shape[0], n)
        return z, z


class MockBath:
    """Constant collision step term. `const` is a scalar or a per-ip list/dict."""

    def __init__(self, const, std: float = 1.0):
        self.const = const
        self._std = float(std)

    def get_collision_step_term(self, y, nsamples, ip=0):
        c = self.const[ip] if isinstance(self.const, (list, tuple, dict)) else self.const
        o = torch.ones_like(y)
        return Step(step_term=float(c) * o, std=self._std * o, c_over_h=float(c) * o)


@pytest.fixture(autouse=True)
def _fp64():
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(prev)
