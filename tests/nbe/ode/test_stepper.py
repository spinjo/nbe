"""ODEStepper: analytic marches, Picard exits and scheme order."""

import math

import pytest
import torch

from nbe.bath import MomentParts
from nbe.condition import ConditionPrior, LinearAxis
from nbe.natgrad.moments import MomentEquations, MomentTarget, live_moments, moments_on
from nbe.natgrad.pins import Pins
from nbe.ode import IntegratorScheme
from nbe.ode.stepper import picard_lag
from nbe.scalar import LearnedScalar, ScalarRate
from tests.conftest import direct_particle, mlp_particle, mu_particle

from .conftest import BathDouble, ConstBath, ConstParticle, LinearBath, Step, iterate, make_stepper


@pytest.mark.parametrize("pinned", [False, True])
def test_a_scalar_joins_the_moment_step_beside_pinned_species(pinned):
    """A stiff scalar ds/dlogx = c - k s takes implicit Euler's step, alone or beside a pin."""
    c, k, h = 2.0, 30.0, 0.1
    toy = direct_particle(mass=2.0, n_dist=5) if pinned else ConstParticle(1.0)
    s = LearnedScalar(1.0)
    s.rate = lambda condition: ScalarRate(
        rate=c - k * s.value, stiffness=torch.full((condition.shape[0],), k), response={}
    )
    stepper = make_stepper([toy, s], ConstBath(const=[0.0], std=1e-9), ip=[0, None])
    _prepared([toy, s])
    res = stepper.run_step(0.0, h)
    assert res["converged"], res
    assert (stepper.pins.last[1] is not None) == pinned
    want = (1.0 + h * c) / (1 + h * k)
    assert float(s.values(torch.zeros(1, 0))[0]) == pytest.approx(want, rel=1e-8)


def _prepared(particles, B=8):
    for p in particles:
        p.set_logx(0.0)
        p.prepare(torch.zeros(B, 0))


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
    """Per assembled iterate, whether the step GN ran: a list of None/True."""
    log = []
    read, step = stepper._read_iterate, stepper.optimizer.step_batch

    def _read(*args):
        log.append(None)
        return read(*args)

    def _step(batch):
        log[-1] = True
        return step(batch)

    stepper._read_iterate, stepper.optimizer.step_batch = _read, _step
    return log


@pytest.mark.parametrize(("rho", "k"), [(0.3, 2), (-0.6, 3)])
def test_the_lag_of_a_noise_free_contraction_is_exact(rho, k):
    """Moves (1 - rho) rho^j U prove |rho| and a lag rho^(k+2) U after move k + 1; an alternating
    contraction is bounded as the creeping one of its size."""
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
    """g_(k+1) = g_n + rho g_k: the first k >= 2 with rho^(k+2) <= rtol (1 - rho^(k+1)) certifies,
    so k + 2 moves commit in k + 3 assemblies, within rtol of g_n / (1 - rho)."""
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
    exact = g_n / (1 - rho)
    assert abs(toy.theta.item() - exact) <= rtol * (exact - g_n)


def test_a_refused_step_does_not_certify():
    """A GN step refused at iterate 4 leaves theta in place: its zero move proves nothing, so the
    contraction commits one iterate later than without it, still within rtol."""
    toy, lam, rtol, refused = ConstParticle(1.0), 3.0, 1e-6, 4
    stepper = make_stepper(toy, LinearBath(toy, lam=lam))
    stepper.error_norm.rtol = rtol
    _prepared([toy])
    first = stepper.run_step(0.0, 0.1)
    g_n, opt = toy.theta.item(), stepper.optimizer
    step, scales = opt.step_batch, []

    def _step(batch):
        opt._TRIES = 0 if len(scales) == refused else type(opt)._TRIES
        info = step(batch)
        scales.append(info["step_scale"][0])
        return info

    opt.step_batch = _step
    res = stepper.run_step(0.1, 0.2, old_solutions=[first["solution_carry"]], dlogx_prevs=[0.1])
    rho = 0.1 * lam
    k = next(k for k in range(2, 99) if rho ** (k + 2) <= rtol * (1 - rho ** (k + 1)))
    assert k > refused and scales[refused] == 0.0
    assert (res["reason"], res["iters"]) == ("lag", k + 4)
    exact = g_n / (1 - rho)
    assert abs(toy.theta.item() - exact) <= rtol * (exact - g_n)


class _SwitchBath(BathDouble):
    """dg/dlogx = lam g while moving, else seeded pure noise of std sigma per assembly."""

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
    """Pure-noise moves prove no rate; the first reading with two ratios certifies."""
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
    assert (res["reason"], res["iters"]) == ("lag", 5) and res["converged"]


def _integrate_linear(name, lam, h, n_steps):
    toy = ConstParticle(1.0)
    stepper = make_stepper(
        toy, LinearBath(toy, lam), scheme=IntegratorScheme(name), picard=dict(max_iters=80)
    )
    _prepared([toy])
    olds, dlogx_prevs = [], []
    for k in range(n_steps):
        res = stepper.run_step(k * h, (k + 1) * h, old_solutions=olds, dlogx_prevs=dlogx_prevs)
        assert res["converged"]
        olds = [res["solution_carry"], *olds]
        dlogx_prevs = [h, *dlogx_prevs]
    return toy.theta.item()


@pytest.mark.parametrize(
    ("name", "lo", "hi"),
    [("implicit_euler", 1.7, 2.4), ("bdf4", 3.3, 4.7)],
)
def test_global_error_order(name, lo, hi):
    """Halving h on g' = lambda g halves Euler's error, quarters BDF4's (its Euler start step)."""
    torch.manual_seed(0)
    lam, T = 0.5, 0.4

    def err(h):
        return abs(_integrate_linear(name, lam, h, round(T / h)) - math.exp(lam * T))

    assert lo < err(0.1) / err(0.05) < hi


class _DecayBath(BathDouble):
    """X -> nothing at rate gamma, s = -gamma g, responding to the pin modes."""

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
        return Step(-self.gamma * g, 1e-12 * o, stiffness=max(self.gamma, 0.0) * o, moments=parts)


def _rows_error(p, condition, params0, consts0, batchsize):
    """sd(h/g)/mean/sqrt(batchsize) over the fit's skewed density: the IS error of history h's
    moment."""
    many = torch.zeros(4096, condition.shape[-1])
    p.prepare(many)
    y = p.sample_skewed(1)[0].reshape(-1)
    g = p.fit_quantity(many, y).reshape(-1)

    def history(yy):
        return torch.func.functional_call(p, params0, (many[0], yy, *consts0))

    h = torch.func.vmap(history)(y)
    ratio = h.reshape(-1) / g
    p.prepare(condition)
    return float(ratio.std() / ratio.mean()) / batchsize**0.5


@pytest.mark.parametrize(
    "make, iters, rtol",
    [
        (lambda: direct_particle(exponential_eta=True, mass=2.0), 3, 1e-6),
        (lambda: mu_particle(condition_dim=0, learn_temperature=True), 3, 1e-6),
        # a conditional head: the one-equation pin holds the batch, the fit each condition (its
        # floor on 64 rows: 1e-4..1e-3 over seeds)
        (lambda: mlp_particle(exponential_eta=True, mass=2.0), 7, 1e-3),
    ],
)
def test_the_pinned_number_takes_the_implicit_step_of_a_decay(make, iters, rtol):
    """n lands on n/(1 + gamma dlogx) and the mean energy stays, within the rows' IS errors."""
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
    res = stepper.run_step(0.0, dlogx)
    assert res["usable"] and res["iters"] == iters  # fixed_iters counts the judging iterate too
    p.set_logx(dlogx)
    p.prepare(condition)
    n = p.get_number_density()
    want = torch.full_like(n0, 1 / (1 + gamma * dlogx))
    if p.condition_dim:
        torch.testing.assert_close(n / n0, want, rtol=rtol, atol=0)
    else:
        err = _rows_error(p, condition, params0, consts0, stepper.batchsize)
        assert abs(float((n / n0 / want)[0]) - 1) < 5 * err
        n_m, e_m = moments_on(p, condition, params0, consts0, mass=p.mass)  # initial g, new mass
        ebar = p.get_energy_density() / n
        many = torch.zeros(4096, 0)
        p.prepare(many)
        E = p.get_energy(p.sample_skewed(1)[0].reshape(-1))
        c = gamma * dlogx
        tol = 5 * c / (1 + c) * float(E.std() / E.mean()) / stepper.batchsize**0.5
        assert abs(float((ebar / (e_m / n_m))[0]) - 1) < tol


def test_a_rows_pin_lands_its_rows_moments_on_target():
    """The pin lands the fit's IS moments on the rows to TOL, the closed-form n within IS error."""
    torch.manual_seed(0)
    p = direct_particle(mass=2.0, statistics="fermi", n_dist=5)
    condition = torch.zeros(256, 0)
    p.prepare(condition)
    n0 = float(live_moments(p, condition)[0].mean())
    s = make_stepper(p, ConstBath(const=0.0))
    torch.manual_seed(1)
    y = p.sample_skewed(1)[0].reshape(-1).detach()
    w, g, q, _, _, _, row_weight, _ = s._gn_inputs(p, condition, y, y)
    n_k, e_k = live_moments(p, condition)
    changes, dropped = (True, True, True), (False, False, False)
    equations = MomentEquations.build(p, s._kinds[0], y, row_weight, n_k, e_k, changes, dropped)
    move = torch.tensor([0.2, 0.0])  # number +20 %, kinetic energy per particle kept
    state = equations.functional(p, condition, dict(p.named_parameters()))
    tgt = MomentTarget(equations, state, move, torch.zeros_like(move), move)
    itr = iterate(
        ys=[y],
        condition=condition,
        g_targets=[g],
        weights=[w],
        qs=[q],
        gs=[g.reshape(-1)],
        err_stds=[torch.zeros_like(g)],
        moment_targets=[tgt],
    )
    s.pins.build(itr.moment_targets, itr.weights, itr.gs)
    s.optimizer.step_batch(s._pin_batch(itr))
    s.pins.solve(condition)
    assert s.pins.last[0] == ()
    state = equations.functional(p, condition, dict(p.named_parameters()))
    torch.testing.assert_close(state, tgt.target, rtol=0, atol=Pins.TOL)
    assert float(live_moments(p, condition)[0].mean()) == pytest.approx(1.2 * n0, rel=0.05)
