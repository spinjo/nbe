"""Madspace-free doubles and stepper builders for the ODE-stepper tests."""

import contextlib
from collections import namedtuple
from types import SimpleNamespace

import torch
import torch.func
from torch import nn

from beans.natgrad import NaiveEighSolver, NaturalGradientOptimizer
from beans.ode import ImplicitEuler, ODEStepper, PicardConfig

from ..conftest import direct_particle

Step = namedtuple("Step", ["step_term", "std", "c_over_h", "kappa"], defaults=[None])


class ConstParticle(nn.Module):
    """g_hat(condition, y) = theta, independent of y.

    Not an AbstractParticle (that would drag in the mixture/madspace machinery these tests exist to
    avoid), so it restates the plain-attribute surface the stepper reads. Keep in sync with
    AbstractParticle's defaults.
    """

    g_measure = "eta"
    g_power = 0
    supports_pins = False
    in_energy_budget = True

    @staticmethod
    def weight_quantity(g, y):
        return g

    @staticmethod
    def limits_step():
        return True

    @staticmethod
    def number_floor():
        return 0.0

    @staticmethod
    def energy_floor():
        return 0.0

    def __init__(self, g0: float):
        super().__init__()
        self.theta = nn.Parameter(torch.tensor([float(g0)]))
        self.eps = torch.finfo(torch.get_default_dtype()).eps
        self._rho = None
        self._logx = 0.0

    def forward(self, condition, y, *consts):
        return self.theta[0] + 0.0 * y  # 0*y ties the output to the vmapped input

    def natgrad_constants(self, condition):
        return ()

    def fit_quantity(self, condition, y):
        return torch.func.vmap(self)(condition, y, *self.natgrad_constants(condition))

    def get_log_prob(self, y):
        return torch.zeros_like(y)  # uniform proposal q=1 for the Fisher-Rao fit weights

    def get_number_density(self):
        return self.theta.detach().abs()  # stand-in abundance for the stepper's dn_iter tracker

    def get_energy_density(self):
        return self.theta.detach().abs()  # stand-in; no separate energy structure

    def get_energy(self, y):
        return torch.ones_like(y) * self.theta[0].detach().abs()

    def to_number_units(self, y, g):
        if self.g_power == 1:
            return g
        E = self.get_energy(y.reshape(-1)).reshape(-1).clamp(min=self.eps)
        return g * E ** (1 - self.g_power)

    def set_logx(self, logx):
        self._logx = float(logx)

    def prepare(self, condition):
        self._rho = condition

    def sample(self, n):
        z = torch.zeros(self._rho.shape[0], n)
        return z, z

    # tilted outer sampler surface (g_measure="number"/"energy"). E is flat here, so the tilt is
    # the identity -> exercises the stepper plumbing without changing physics.
    def get_eta_density(self):
        return self.theta.detach().abs() / (2 * self.theta[0].detach().abs())

    def outer_log_prob(self, y):
        return self.get_log_prob(y)

    def sample_outer(self, n):
        return self.sample(n)


class BathDouble:
    """Bath surface the stepper touches beyond get_collision_step_term.

    `particles` is the bath's full species list (the stepper derives its un-marched extras from it);
    subclasses that model a coupled bath override it.
    """

    particles = ()
    madnis = SimpleNamespace(enabled=False, training_step=lambda: {})

    def set_committed_step_term(self, ip, y, step_term):
        pass

    def commit_allocation(self):
        pass

    @contextlib.contextmanager
    def diagnostic_eval(self):
        yield


class ConstBath(BathDouble):
    """Constant collision step term. `const` is a scalar or a per-ip list/dict."""

    def __init__(self, const, std: float = 1.0, kappa: float = None):
        self.const = const
        self._std = float(std)
        self._kappa = kappa  # own-leg relaxation rate (Patankar/shape-freeze); None -> unset

    def get_collision_step_term(self, y, nsamples, ip=0, accumulate=1, for_training=True):
        c = self.const[ip] if isinstance(self.const, (list, tuple, dict)) else self.const
        o = torch.ones_like(y)
        kp = None if self._kappa is None else float(self._kappa) * o
        return Step(step_term=float(c) * o, std=self._std * o, c_over_h=float(c) * o, kappa=kp)


class LinearBath(BathDouble):
    """dg/dlogx = lambda*g: the step term is lambda*theta read at the live iterate (so the implicit
    solve is the analytic recurrence for g'=lambda*g). Tiny std -> the inner solve is always tight."""

    def __init__(self, particles, lam, std: float = 1e-9):
        self.particles = list(particles) if isinstance(particles, (list, tuple)) else [particles]
        self.lam = float(lam)
        self._std = float(std)

    def get_collision_step_term(self, y, nsamples, ip=0, accumulate=1, for_training=True):
        g = self.particles[ip].theta[0]
        o = torch.ones_like(y)
        st = self.lam * g * o
        return Step(step_term=st, std=self._std * o, c_over_h=st)


class SplitBath(BathDouble):
    """Per-sample step term alternating +a/-a across the batch: a constant model cannot fit it, so the
    reduced chi^2 plateaus above the floor -> the Picard loop stalls (rejects)."""

    def __init__(self, a: float = 1.0, std: float = 1e-2):
        self.a = float(a)
        self._std = float(std)

    def get_collision_step_term(self, y, nsamples, ip=0, accumulate=1, for_training=True):
        n = y.reshape(-1).shape[0]
        sign = torch.where(torch.arange(n, device=y.device) % 2 == 0, 1.0, -1.0).to(y)
        st = self.a * sign
        return Step(step_term=st, std=self._std * torch.ones_like(st), c_over_h=st)


class RelapseBath(BathDouble):
    """A per-iteration constant step term (last value of seq held). With large |g|, a jump between
    iterations spikes the Fisher solve-loss (sval) past div_factor*sval0 while the fit residual
    stays far below the noise scale (fres << 1) -- exercises the relative-vs-fres-floor divergence
    classification."""

    def __init__(self, seq, std: float = 1e-3):
        self.seq = [float(s) for s in seq]
        self._std = float(std)
        self.calls = 0

    def get_collision_step_term(self, y, nsamples, ip=0, accumulate=1, for_training=True):
        c = self.seq[min(self.calls, len(self.seq) - 1)]
        self.calls += 1
        o = torch.ones_like(y)
        return Step(step_term=c * o, std=self._std * o, c_over_h=c * o)


def make_stepper(particles, bath, scheme=None, solver=None, **over):
    opt = NaturalGradientOptimizer(
        particles if isinstance(particles, (list, tuple)) else [particles],
        # the shipped conditioning (config/training/natgrad.yaml): the Tikhonov damping is
        # load-bearing for the moment solve's nonlinear robustness, so tests must not run without it
        solver=solver or NaiveEighSolver(rcond=1e-12, diag_shift=1e-8),
        step_control="line_search",
    )
    kw = dict(condition0=torch.zeros(1, 0), batchsize=8, nsamples=4)
    kw.update(over)
    kw["picard"] = PicardConfig(**{"max_iters": 50, **kw.pop("picard", {})})
    return ODEStepper(particles, bath, opt, scheme or ImplicitEuler(), **kw)


def eta_particle(seed=0, Ns=64, is_boson=True, mass=2.0):
    """A prepared massive LearnedParticle with the eta/scale channel live (supports_pins=True). It keeps
    the default g_measure="number", so the outer draw density (_gn_inputs) is outer_log_prob
    at power=1 -- the density the pin tests reference directly as `q`."""
    torch.manual_seed(seed)
    p = direct_particle(mass=mass, is_boson=is_boson, n_dist=5)
    condition_s = torch.zeros(Ns, 0)
    p.prepare(condition_s)
    return p, condition_s


def sharpen_rate(p, b):
    """Shift every mixture component's rate channel by b -- a reachable distortion of the fit, used
    to build a target the pin solve can actually hit. b > 0 sharpens (a colder spectrum)."""
    gen = p.generator.generator
    with torch.no_grad():
        gp = p.net.generator_params
        raw = gp.reshape(*gp.shape[:-1], gen.n_dist, gen.CHANNELS).clone()
        raw[..., 1] += b
        gp.copy_(raw.reshape(gp.shape))


def run_pin_solve(s, condition_s, ys, targets):
    """The production sequence minus the shape step: build the batch (which carries each species'
    PinChannel), let the optimizer factorize and bind it, then run the pin solve."""
    ws, qs, gs = [], [], []
    for j, p in enumerate(s.particles):
        w_j, g_j, q_j = s._gn_inputs(p, condition_s, ys[j])
        ws.append(w_j)
        qs.append(q_j)
        gs.append(g_j.reshape(-1))
    batch = s._pin_batch(condition_s, ys, targets, ws, qs, gs)
    s.optimizer.step_batch(batch, apply=False)
    s.pins.solve(condition_s, ys, qs)
    return [item[4] for item in batch]


def moments(p, condition_s, y, q, E):
    g = p.fit_quantity(condition_s, y).reshape(-1).detach()
    n = float((g / q).sum())
    return n, float((E * g / q).sum()) / n, g
