"""Madspace-free doubles for the ODE-stepper tests."""

from collections import namedtuple

import pytest
import torch
import torch.func
from torch import nn

Step = namedtuple("Step", ["step_term", "std", "c_over_h", "kappa"], defaults=[None])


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

    # energy-tilted outer sampler surface (g_measure="number"/"energy"). E is flat here, so the tilt is
    # the identity -> exercises the stepper plumbing without changing physics.
    def get_eta_density(self):
        return self.theta.detach().abs() / (2 * self.theta[0].detach().abs())

    def mean_sampling_energy(self):
        return self.get_energy(torch.zeros(self._rho.shape[0]))

    def outer_log_prob(self, y, power=None):
        return self.get_log_prob(y)

    def sample_outer(self, n, power=None):
        return self.sample(n)


class MockBath:
    """Constant collision step term. `const` is a scalar or a per-ip list/dict."""

    def __init__(self, const, std: float = 1.0, kappa: float = None):
        self.const = const
        self._std = float(std)
        self._kappa = kappa  # own-leg relaxation rate (Patankar/shape-freeze); None -> unset

    def get_collision_step_term(self, y, nsamples, ip=0, accumulate=1):
        c = self.const[ip] if isinstance(self.const, (list, tuple, dict)) else self.const
        o = torch.ones_like(y)
        kp = None if self._kappa is None else float(self._kappa) * o
        return Step(step_term=float(c) * o, std=self._std * o, c_over_h=float(c) * o, kappa=kp)

    def madnis_training_step(self):
        return {}


class SpikeBath:
    """Heavy-tailed collision step term: one outlier sample per drawn batch carries a large value, the
    rest ~0, so a single MC draw dominates the batch (share ~1). Concatenating `accumulate_batchsize`
    independent such batches dilutes that dominance to ~1/nbatch -- the outer-batch variance reducer."""

    def __init__(self, spike: float = 1000.0, std: float = 1e-3):
        self.spike = float(spike)
        self._std = float(
            std
        )  # tight per-sample std so the lone spike is a resolved (non-noop) move

    def get_collision_step_term(self, y, nsamples, ip=0, accumulate=1):
        flat = y.reshape(-1)
        st = torch.zeros_like(flat)
        st[0] = self.spike  # a single dominant sample (per drawn chunk)
        o = torch.ones_like(st)
        return Step(step_term=st, std=self._std * o, c_over_h=st)

    def madnis_training_step(self):
        return {}


class CountingBath(MockBath):
    """MockBath that records the per-call outer-batch length and total call count -- lets a pooled
    step assert the collision ran once per chunk at B=Ns (fixed inner-MC memory) while the fit widens."""

    def __init__(self, const, std: float = 1e-3, kappa: float = None):
        super().__init__(const, std=std, kappa=kappa)
        self.calls = 0
        self.ylens = []

    def get_collision_step_term(self, y, nsamples, ip=0, accumulate=1):
        self.calls += 1
        self.ylens.append(int(y.reshape(-1).shape[0]))
        return super().get_collision_step_term(y, nsamples, ip=ip, accumulate=accumulate)


class HeavyTailBath:
    """Per-sample step term drawn i.i.d. from a heavy-tailed law (cubed standard normal, mean 0). The
    committed abundance move is the batch mean of this noise, so concatenating `accumulate_batchsize`
    independent outer batches cuts its variance ~1/nbatch WITHOUT shifting its expectation."""

    def __init__(self, scale: float = 0.3, std: float = 1e-3):
        self.scale = float(scale)
        self._std = float(std)

    def get_collision_step_term(self, y, nsamples, ip=0, accumulate=1):
        flat = y.reshape(-1)
        z = torch.randn(flat.shape[0], device=flat.device, dtype=flat.dtype)
        st = self.scale * z**3
        o = torch.ones_like(st)
        return Step(step_term=st, std=self._std * o, c_over_h=st)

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


class RelapseBath:
    """A per-iteration constant step term (last value of seq held). With large |g|, a jump between
    iterations spikes the Fisher solve-loss (sval) past div_factor*sval0 while the fit residual
    stays far below the noise scale (fres << 1) -- exercises the relative-vs-fres-floor divergence
    classification."""

    def __init__(self, seq, std: float = 1e-3):
        self.seq = [float(s) for s in seq]
        self._std = float(std)
        self.calls = 0

    def get_collision_step_term(self, y, nsamples, ip=0, accumulate=1):
        c = self.seq[min(self.calls, len(self.seq) - 1)]
        self.calls += 1
        o = torch.ones_like(y)
        return Step(step_term=c * o, std=self._std * o, c_over_h=c * o)

    def madnis_training_step(self):
        return {}


@pytest.fixture(autouse=True)
def _fp64():
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(prev)
