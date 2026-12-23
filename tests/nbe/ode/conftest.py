"""Madspace-free doubles and stepper builders for the ODE-stepper tests."""

from collections import namedtuple
from types import SimpleNamespace

import torch
from torch import nn

from nbe.bath import MomentParts
from nbe.natgrad import NaiveEighSolver, NaturalGradientOptimizer
from nbe.natgrad.pins import Pins
from nbe.ode import IntegratorScheme, ODEStepper, PicardConfig
from nbe.ode.stepper import _Iterate
from nbe.particle import MarchedUnknown

_Step = namedtuple("Step", ["step_term", "std", "stiffness", "row_weight", "moments"])


def Step(step_term, std=None, stiffness=None, moments=None):
    """A CollisionStepTerm double; by default a source changing every moment, independent of f."""
    if moments is None:
        n = step_term.numel()
        moments = MomentParts(
            step_term.reshape(n, 1).repeat(1, 3),
            step_term.new_zeros(n, 3, 1, 2),
            (True, True, True),
        )
    return _Step(step_term, std, stiffness, None, moments)


def iterate(**fields):
    """An _Iterate carrying only the fields the method under test reads, at unit floors."""
    n = len(next(iter(fields.values())))
    none = [None] * n
    fields = {
        "units": [1.0] * n,
        "row_units": [1.0] * n,
        "ratios": none,
        "moment_targets": none,
        **fields,
    }
    return _Iterate(*(fields.get(name) for name in _Iterate.__dataclass_fields__))


class ConstParticle(MarchedUnknown):
    """g_hat(condition, y) = theta."""

    def __init__(self, g0: float):
        super().__init__()
        self.theta = nn.Parameter(torch.tensor([float(g0)]))
        self._rho = None
        self.logx = 0.0

    def forward(self, condition, y, *consts):
        return self.theta[0] + 0.0 * y  # 0*y ties the output to the vmapped input

    def set_logx(self, logx):
        self.logx = float(logx)

    def prepare(self, condition):
        self._rho = condition

    def skewed_log_prob(self, y):
        return torch.zeros_like(y)  # uniform proposal q=1 for the Fisher-Rao fit weights

    def sample_skewed(self, n):
        z = torch.zeros(self._rho.shape[0], n)
        return z, z


class BathDouble:
    """The bath surface the stepper touches beyond get_collision_step_term."""

    particles = ()
    madnis = SimpleNamespace(training_step=lambda: {})
    pinned = []

    def set_pinned(self, particles_by_ip):
        self.pinned = sorted(particles_by_ip.items())

    def before_assemble(self, stepper, condition, dlogx, frozen, history, it):
        pass

    def draw_test_momenta(self, ip):
        return self.particles[ip].sample_skewed(1)[0], None


class RecordingObserver:
    """An ODEStepper observer keeping the last step's per-iterate redchi2 and fres."""

    def __init__(self):
        self.redchi2, self.fres = [], []

    def on_step_begin(self, stepper):
        self.redchi2, self.fres = [], []

    def on_iterate(self, stepper, info, redchi2, fres, sval):
        self.redchi2.append(redchi2)
        self.fres.append(fres)

    def on_step_end(self, stepper, itr, cfl, result):
        pass


class ConstBath(BathDouble):
    """Constant collision step term, given as a scalar or a per-ip list."""

    def __init__(self, const, std: float = 1.0):
        self.const = const
        self._std = float(std)

    def get_collision_step_term(self, y, nsamples, ip=0, accumulate=1, rows=None):
        c = self.const[ip] if isinstance(self.const, list) else self.const
        o = torch.ones_like(y)
        return Step(step_term=float(c) * o, std=self._std * o)


class LinearBath(BathDouble):
    """dg/dlogx = lambda*g read at the live iterate, so the implicit solve is the recurrence."""

    def __init__(self, particle, lam):
        self.particles = [particle]
        self.lam = float(lam)

    def get_collision_step_term(self, y, nsamples, ip=0, accumulate=1, rows=None):
        o = torch.ones_like(y)
        return Step(step_term=self.lam * self.particles[0].theta[0] * o, std=1e-9 * o)


def make_stepper(particles, bath, scheme=None, **over):
    """An ODEStepper over the given particles and bath, with the shipped solver conditioning."""
    particles = list(particles) if isinstance(particles, (list, tuple)) else [particles]
    # the Tikhonov damping is load-bearing for the moment solve's nonlinear robustness
    opt = NaturalGradientOptimizer(particles, solver=NaiveEighSolver(rcond=1e-12, diag_shift=1e-8))
    kw = dict(condition0=torch.zeros(1, 0), batchsize=8, nsamples=4, observer=RecordingObserver())
    kw.update(over)
    kw["picard"] = PicardConfig(**{"max_iters": 50, **kw.pop("picard", {})})
    kw["pins"] = Pins(particles, opt, rcond=1e-6)
    bath.particles = bath.particles or particles
    return ODEStepper(particles, bath, opt, scheme or IntegratorScheme("implicit_euler"), **kw)
