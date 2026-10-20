"""Madspace-free doubles and stepper builders for the ODE-stepper tests."""

from collections import namedtuple
from types import SimpleNamespace

import torch
import torch.func
from torch import nn

from beans.natgrad import NaiveEighSolver, NaturalGradientOptimizer
from beans.natgrad.pins import Pins
from beans.ode import IntegratorScheme, ODEStepper, PicardConfig
from beans.ode.stepper import _Iterate

Step = namedtuple("Step", ["step_term", "std", "kappa"], defaults=[None])


def iterate(**fields):
    """An _Iterate carrying only the fields the method under test reads, at unit floors."""
    n = len(next(iter(fields.values())))
    fields = {"units": [1.0] * n, "row_units": [1.0] * n, **fields}
    return _Iterate(*(fields.get(name) for name in _Iterate.__dataclass_fields__))


class ConstParticle(nn.Module):
    """g_hat(condition, y) = theta, restating the plain-attribute surface the stepper reads."""

    supports_pins = False
    track_error = True
    prefit_number = False

    def __init__(self, g0: float):
        super().__init__()
        self.theta = nn.Parameter(torch.tensor([float(g0)]))
        self.eps = torch.finfo(torch.get_default_dtype()).eps
        self._rho = None
        self.logx = 0.0

    def forward(self, condition, y, *consts):
        return self.theta[0] + 0.0 * y  # 0*y ties the output to the vmapped input

    def natgrad_constants(self, condition):
        return ()

    def fit_quantity(self, condition, y):
        return torch.func.vmap(self)(condition, y)

    def get_number_density(self):
        return self.theta.detach().abs()  # read by experiments/telemetry.py

    def get_energy_density(self):
        return self.theta.detach().abs()

    def set_logx(self, logx):
        self.logx = float(logx)

    def prepare(self, condition):
        self._rho = condition

    def outer_log_prob(self, y):
        return torch.zeros_like(y)  # uniform proposal q=1 for the Fisher-Rao fit weights

    def sample_outer(self, n):
        z = torch.zeros(self._rho.shape[0], n)
        return z, z


class BathDouble:
    """The bath surface the stepper touches beyond get_collision_step_term."""

    particles = ()
    madnis = SimpleNamespace(enabled=False, training_step=lambda: {})

    def before_assemble(self, stepper, condition, dlogx, frozen, history, it):
        pass


class RecordingObserver:
    """An ODEStepper observer keeping the last step's per-iterate redchi2 and fres."""

    def __init__(self):
        self.redchi2, self.fres = [], []

    def on_step_begin(self, stepper):
        self.redchi2, self.fres = [], []

    def on_iterate(self, stepper, info, redchi2, fres, sval):
        self.redchi2.append(redchi2)
        self.fres.append(fres)

    def on_step_end(self, stepper, condition, itr, cfl, result):
        pass


class ConstBath(BathDouble):
    """Constant collision step term, given as a scalar or a per-ip list/dict."""

    def __init__(self, const, std: float = 1.0):
        self.const = const
        self._std = float(std)

    def get_collision_step_term(self, y, nsamples, ip=0, accumulate=1):
        c = self.const[ip] if isinstance(self.const, (list, tuple, dict)) else self.const
        o = torch.ones_like(y)
        return Step(step_term=float(c) * o, std=self._std * o)


class LinearBath(BathDouble):
    """dg/dlogx = lambda*g read at the live iterate, so the implicit solve is the recurrence."""

    def __init__(self, particles, lam, std: float = 1e-9):
        self.particles = list(particles) if isinstance(particles, (list, tuple)) else [particles]
        self.lam = float(lam)
        self._std = float(std)

    def get_collision_step_term(self, y, nsamples, ip=0, accumulate=1):
        g = self.particles[ip].theta[0]
        o = torch.ones_like(y)
        st = self.lam * g * o
        return Step(step_term=st, std=self._std * o)


PIN_KNOBS = dict(number=True, energy=True, iters=6, tol=1e-8, cfl=1.0, rcond=1e-6)


def make_stepper(particles, bath, scheme=None, solver=None, **over):
    """An ODEStepper over the given particles and bath, with the shipped solver conditioning."""
    particles = list(particles) if isinstance(particles, (list, tuple)) else [particles]
    # the Tikhonov damping is load-bearing for the moment solve's nonlinear robustness
    opt = NaturalGradientOptimizer(
        particles, solver=solver or NaiveEighSolver(rcond=1e-12, diag_shift=1e-8)
    )
    kw = dict(condition0=torch.zeros(1, 0), batchsize=8, nsamples=4, observer=RecordingObserver())
    kw.update(over)
    kw["picard"] = PicardConfig(**{"max_iters": 50, **kw.pop("picard", {})})
    kw["pins"] = Pins(particles, opt, **{**PIN_KNOBS, **kw.pop("pins", {})})
    return ODEStepper(particles, bath, opt, scheme or IntegratorScheme("implicit_euler"), **kw)
