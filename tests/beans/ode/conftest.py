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

    def get_log_prob(self, y):
        return torch.zeros_like(y)  # uniform proposal q=1 for the Fisher-Rao fit weights

    def get_number_density(self):
        return self.theta.detach().abs()  # stand-in abundance for the stepper's dn_iter tracker

    def get_energy_density(self):
        return self.theta.detach().abs()  # stand-in; no separate energy structure

    def get_energy(self, y):
        return torch.ones_like(y) * self.theta[0].detach().abs()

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

    def get_collision_step_term(self, y, nsamples, ip=0, accumulate=1):
        c = self.const[ip] if isinstance(self.const, (list, tuple, dict)) else self.const
        o = torch.ones_like(y)
        return Step(step_term=float(c) * o, std=self._std * o, c_over_h=float(c) * o)

    def madnis_training_step(self):
        return {}


class LinearBath:
    """dg/dlogx = lambda*g: the step term is lambda*theta read at the live iterate (so the implicit
    solve is the analytic recurrence for g'=lambda*g). Tiny std -> the inner solve is always tight."""

    def __init__(self, particles, lam, std: float = 1e-9):
        self.particles = list(particles) if isinstance(particles, (list, tuple)) else [particles]
        self.lam = float(lam)
        self._std = float(std)

    def get_collision_step_term(self, y, nsamples, ip=0, accumulate=1):
        g = self.particles[ip].theta[0]
        o = torch.ones_like(y)
        st = self.lam * g * o
        return Step(step_term=st, std=self._std * o, c_over_h=st)

    def madnis_training_step(self):
        return {}


class SplitBath:
    """Per-sample step term alternating +a/-a across the batch: a constant model cannot fit it, so the
    reduced chi^2 plateaus above the floor -> the Picard loop stalls (rejects)."""

    def __init__(self, a: float = 1.0, std: float = 1e-2):
        self.a = float(a)
        self._std = float(std)

    def get_collision_step_term(self, y, nsamples, ip=0, accumulate=1):
        n = y.reshape(-1).shape[0]
        sign = torch.where(torch.arange(n, device=y.device) % 2 == 0, 1.0, -1.0).to(y)
        st = self.a * sign
        return Step(step_term=st, std=self._std * torch.ones_like(st), c_over_h=st)

    def madnis_training_step(self):
        return {}


@pytest.fixture(autouse=True)
def _fp64():
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(prev)
