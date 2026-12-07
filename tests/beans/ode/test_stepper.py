"""ODEStepper: analytic marches, Picard exits and scheme order."""

import math

import pytest
import torch

from beans.bath import MomentParts
from beans.condition import ConditionPrior, LinearAxis
from beans.natgrad.moments import moments_on
from beans.ode import IntegratorScheme
from beans.ode.stepper import picard_lag
from beans.scalar import LearnedScalar, ScalarRate
from tests.conftest import direct_particle, mlp_particle, mu_particle

from .conftest import BathDouble, ConstBath, ConstParticle, LinearBath, Step, make_stepper


@pytest.mark.parametrize("pinned", [False, True])
def test_a_scalar_joins_the_moment_step_beside_pinned_species(pinned):
    """A stiff scalar, ds/dlogx = c - k s at coef k = 3, beside a species: implicit Euler's
    s' = (s + h c)/(1 + h k) either way, its own GN step alone, or beside a pinned species its
    pin, at the joint step's move (its kappa as its own response)."""
    c, k, h = 2.0, 30.0, 0.1
    toy = direct_particle(mass=2.0, n_dist=5) if pinned else ConstParticle(1.0)
    s = LearnedScalar(1.0, scale=1.0)
    s.rate = lambda condition: ScalarRate(
        rate=c - k * s.value, kappa=torch.full((condition.shape[0],), k), response={}
    )
    stepper = make_stepper([toy, s], ConstBath(const=[0.0], std=1e-9), ip=[0, None])
    _prepared([toy, s])
    res = stepper.run_step(0.0, h)
    assert res["converged"], res
    assert (stepper.pins.last[1] is not None) == pinned
    want = (1.0 + h * c) / (1 + h * k)
    assert float(s.values(torch.zeros(1, 0))[0]) == pytest.approx(want, rel=1e-8)


def _prepared(particles, Ns=8):
    for p in particles:
        p.set_logx(0.0)
        p.prepare(torch.zeros(Ns, 0))


@pytest.mark.parametrize(
    ("g0", "c", "std", "atol"),
    [
        ((0.5, 1.5), (2.0, -1.5), 1.0, 1e-6),  # independent species via the positional ip map
        ((0.5,), (2.0,), 0.0, 1e-9),  # noise-free: the GN step solves the constant target
    ],
)
def test_stepper_integrates_constant_ode(g0, c, std, atol):
    """A constant drift integrates as exact implicit Euler, redchi2 ending at its minimum."""
    torch.manual_seed(0)
    dlogx, N = 0.1, 5
    toys = [ConstParticle(g) for g in g0]
    stepper = make_stepper(toys, ConstBath(const=list(c), std=std))
    _prepared(toys)
    for k in range(N):
        res = stepper.run_step(k * dlogx, (k + 1) * dlogx)
        assert res["converged"] and res["flag"] == "healthy"
        redchi2, fres = stepper.observer.redchi2, stepper.observer.fres
        assert len(redchi2) == len(fres) == res["iters"]
        assert all(math.isfinite(v) for v in redchi2 + fres)
        assert min(redchi2) == pytest.approx(redchi2[-1], abs=1e-9)
    for toy, g, cc in zip(toys, g0, c, strict=True):
        assert toy.theta.item() == pytest.approx(g + N * dlogx * cc, abs=atol)


def _record_solves(stepper):
    """Per assembled iterate, whether the step GN ran and applied: a list of None/True/False."""
    log = []
    read, step = stepper._read_iterate, stepper.optimizer.step_batch

    def _read(*args):
        log.append(None)
        return read(*args)

    def _step(batch, apply=True):
        log[-1] = apply
        return step(batch, apply=apply)

    stepper._read_iterate, stepper.optimizer.step_batch = _read, _step
    return log


@pytest.mark.parametrize(("rho", "k"), [(0.3, 2), (-0.6, 3)])
def test_the_lag_of_a_noise_free_contraction_is_exact(rho, k):
    """x_(j+1) - x* = rho (x_j - x*) from x_0 = x* - U: the moves are (1 - rho) rho^j U, their
    ratio proves |rho|, and after moves k and k + 1 the state lags rho^(k+2) U. An alternating
    one (rho < 0) is bounded as the creeping one of its size, above its own lag."""
    U = 2.0
    moves = [(1 - rho) * rho**j * U for j in range(k + 1)]
    got, lag = picard_lag(moves, [0.0] * (k + 1), 2.0)
    assert got == pytest.approx(abs(rho), rel=1e-12)
    true = abs(rho) ** (k + 2) * U
    if rho > 0:
        assert lag == pytest.approx(true, rel=1e-12)
    else:
        assert lag == pytest.approx(true * (1 - rho) / (1 + rho), rel=1e-12)


@pytest.mark.parametrize(("lam", "rtol"), [(0.5, 1e-3), (3.0, 1e-6)])
def test_a_contraction_commits_two_iterates_past_its_certificate(lam, rtol):
    """dg/dlogx = lam g at h = 0.1 from g_0 = g_n: g_(k+1) = g_n + rho g_k, rho = h lam, so the
    state after K moves lags rho^K of the step's change U and has changed by (1 - rho^K) U. The
    first reading k >= 2 with rho^(k+2) <= rtol (1 - rho^(k+1)) certifies; one more move applies
    and K = k + 2 commits, K + 1 assemblies, within rtol of the implicit step's solution
    g_n / (1 - rho)."""
    toy = ConstParticle(1.0)
    stepper = make_stepper(toy, LinearBath(toy, lam=lam))
    stepper.error_norm.rtol = rtol
    _prepared([toy])
    first = stepper.run_step(0.0, 0.1)
    g_n = toy.theta.item()
    log = _record_solves(stepper)
    res = stepper.run_step(0.1, 0.2, old_solutions=[first["solution_carry"]], dlogx_prevs=[0.1])
    rho = 0.1 * lam
    k = next(k for k in range(2, 99) if rho ** (k + 2) <= rtol * (1 - rho ** (k + 1)))
    assert (res["reason"], res["iters"]) == ("lag", k + 3)
    assert log == [True] * (k + 2) + [None]
    assert res["rho"] == pytest.approx(rho, rel=1e-3)
    exact = g_n / (1 - rho)
    assert abs(toy.theta.item() - exact) <= rtol * (exact - g_n)


class _SwitchBath(BathDouble):
    """dg/dlogx = lam g while `moving`, else a pure-noise step term of std sigma, fresh per
    assembly from a seeded generator (the step's change within its noise)."""

    def __init__(self, particle, lam, sigma):
        self.particle, self.lam, self.sigma = particle, lam, sigma
        self.moving, self.gen = True, torch.Generator().manual_seed(1)

    def get_collision_step_term(self, y, nsamples, ip=0, accumulate=1, rows=None):
        o = torch.ones_like(y)
        if self.moving:
            return Step(step_term=self.lam * self.particle.theta[0] * o, std=1e-9 * o)
        xi = torch.randn(y.shape, generator=self.gen, dtype=y.dtype)
        return Step(step_term=self.sigma * xi, std=self.sigma * o)


def test_a_step_within_its_noise_commits_at_the_least_count():
    """A pure-noise step: its moves stay within their pair noise, prove no rate, and the first
    reading with two ratios certifies; 4 moves, 5 assemblies."""
    toy = ConstParticle(1.0)
    bath = _SwitchBath(toy, lam=0.5, sigma=1e-3)
    stepper = make_stepper(toy, bath, picard=dict(max_iters=12))
    _prepared([toy])
    olds, h, logx = [None], 0.1, 0.0
    for _ in range(2):
        res = stepper.run_step(logx, logx + h, old_solutions=olds, dlogx_prevs=[h])
        olds, logx = [res["solution_carry"]], logx + h
    assert res["reason"] == "lag"
    bath.moving = False
    res = stepper.run_step(logx, logx + h, old_solutions=olds, dlogx_prevs=[h])
    assert (res["reason"], res["iters"], res["rho"]) == ("lag", 5, 0.0) and res["converged"]


def _integrate_linear(name, lam, h, n_steps):
    toy = ConstParticle(1.0)
    stepper = make_stepper(
        toy, LinearBath(toy, lam), scheme=IntegratorScheme(name), picard=dict(max_iters=80)
    )
    _prepared([toy])
    olds, dlogx_prevs = [None, None], [None, None]
    for k in range(n_steps):
        res = stepper.run_step(k * h, (k + 1) * h, old_solutions=olds, dlogx_prevs=dlogx_prevs)
        assert res["converged"]
        if res["solution_carry"] is not None:
            olds = [res["solution_carry"], olds[0]]
        dlogx_prevs = [h, dlogx_prevs[0]]
    return toy.theta.item()


@pytest.mark.parametrize(
    ("name", "lo", "hi"),
    [("implicit_euler", 1.7, 2.4), ("bdf2", 3.3, 4.7), ("crank_nicolson", 3.3, 4.7)],
)
def test_global_error_order(name, lo, hi):
    """Richardson check on g' = lambda*g: halving h halves Euler's error and quarters BDF2/CN's."""
    torch.manual_seed(0)
    lam, T = 0.5, 0.4

    def err(h):
        return abs(_integrate_linear(name, lam, h, round(T / h)) - math.exp(lam * T))

    assert lo < err(0.1) / err(0.05) < hi


class _DecayBath(BathDouble):
    """X -> nothing at rate gamma, s = -gamma g, with its MomentParts' response to the pin
    modes."""

    def __init__(self, particle, gamma):
        self.particle, self.gamma = particle, gamma

    def get_collision_step_term(self, y, nsamples, ip=0, accumulate=1, rows=None):
        p, n = self.particle, len(y)
        g = p.fit_quantity(p.condition, y).reshape(-1).detach()
        o = torch.ones_like(g)
        modes = p.pin_modes(y.reshape(-1, 1), p.get_f(y.reshape(-1, 1))).squeeze(1)
        resp = torch.zeros(n, 3, 1, 2)
        resp[:, :, 0, : modes.shape[-1]] = (-self.gamma * g)[:, None, None] * modes[:, None]
        parts = MomentParts((-self.gamma * g).reshape(n, 1).repeat(1, 3), resp, (True, True, True))
        return Step(-self.gamma * g, 1e-12 * o, kappa=max(self.gamma, 0.0) * o, moments=parts)


def _rows_error(p, condition, params0, consts0, ns):
    """The relative IS error of the rows' moment of the step's history h (the fit at params0) at
    the step's ns rows from the fit's own law: sd(h/g)/mean/sqrt(ns) over the final fit's law."""
    many = torch.zeros(4096, condition.shape[-1])
    p.prepare(many)
    y = p.sample_outer(1)[0].reshape(-1)
    g = p.fit_quantity(many, y).reshape(-1)

    def history(yy):
        return torch.func.functional_call(p, params0, (many[0], yy, *consts0))

    h = torch.func.vmap(history)(y)
    ratio = h.reshape(-1) / g
    p.prepare(condition)
    return float(ratio.std() / ratio.mean()) / ns**0.5


@pytest.mark.parametrize(
    "make, iters, rtol",
    [
        (lambda: direct_particle(freezeout_eta=True, mass=2.0), 2, 1e-6),
        (lambda: mu_particle(condition_dim=0, learn_temperature=True), 2, 1e-6),
        # a conditional head: the one-equation pin holds the batch, the fit each condition (its
        # floor on 64 rows: 1e-4..1e-3 over seeds)
        (lambda: mlp_particle(freezeout_eta=True, mass=2.0), 6, 1e-3),
    ],
)
def test_the_pinned_number_takes_the_implicit_step_of_a_decay(make, iters, rtol):
    """dn/dlogx = -gamma n, rows drawn from g's own law: the march lands n(c) on
    n(c)/(1 + gamma dlogx) through the moment target, within the IS error of the history's
    moment on its rows (_rows_error), and keeps the mean energy within the IS error of its rows,
    c gamma / (1 + c gamma) sd(E) / ebar / sqrt(Ns)."""
    torch.manual_seed(0)
    p = make()
    gamma, dlogx = 50.0, 0.1
    kw = {}
    if p.condition_dim:
        kw = dict(
            condition_prior=ConditionPrior(a=LinearAxis(0.0, 1.0)), condition0=torch.zeros(1, 1)
        )
    bath = _DecayBath(p, gamma)
    stepper = make_stepper(p, bath, batchsize=64, picard=dict(fixed_iters=iters), **kw)
    condition = torch.rand(stepper.batchsize, p.condition_dim)
    p.set_logx(0.0)
    p.prepare(condition)
    params0 = {k: v.detach().clone() for k, v in p.named_parameters()}
    consts0 = tuple(t.reshape(-1)[0] for t in p.natgrad_constants(condition))
    n0 = p.get_number_density().detach()
    assert stepper.run_step(0.0, dlogx)["usable"]
    p.set_logx(dlogx)
    p.prepare(condition)
    n = p.get_number_density()
    want = torch.full_like(n0, 1 / (1 + gamma * dlogx))
    if p.condition_dim:
        torch.testing.assert_close(n / n0, want, rtol=rtol, atol=0)
    else:
        err = _rows_error(p, condition, params0, consts0, stepper.batchsize)
        assert abs(float((n / n0 / want)[0]) - 1) < 5 * err
    if p.pin_moments == ("n", "e") and not p.condition_dim:  # the initial g's, at the new mass
        n_m, e_m = moments_on(p, condition, params0, consts0, mass=p.mass)
        ebar = p.get_energy_density() / n
        many = torch.zeros(4096, 0)
        p.prepare(many)
        E = p.get_energy(p.sample_outer(1)[0].reshape(-1))
        c = gamma * dlogx
        tol = 5 * c / (1 + c) * float(E.std() / E.mean()) / stepper.batchsize**0.5
        assert abs(float((ebar / (e_m / n_m))[0]) - 1) < tol
