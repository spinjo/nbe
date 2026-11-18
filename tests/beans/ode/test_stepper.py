"""ODEStepper: analytic marches, residual reductions, Picard exits and scheme order."""

import math

import pytest
import torch

from beans.condition import ConditionPrior, LinearAxis
from beans.ode import IntegratorScheme, ODEStepper

from .conftest import BathDouble, ConstBath, ConstParticle, LinearBath, Step, iterate, make_stepper


class SplitBath(BathDouble):
    """Step term alternating +a/-a across the batch, which a constant model cannot fit."""

    def __init__(self, a, std):
        self.a, self._std = float(a), float(std)

    def get_collision_step_term(self, y, nsamples, ip=0, accumulate=1):
        n = y.reshape(-1).shape[0]
        st = self.a * torch.where(torch.arange(n) % 2 == 0, 1.0, -1.0).to(y)
        return Step(step_term=st, std=self._std * torch.ones_like(st))


class RelapseBath(BathDouble):
    """A per-iteration constant step term, the last value of seq held once it runs out."""

    def __init__(self, seq, std):
        self.seq, self._std, self.calls = [float(s) for s in seq], float(std), 0

    def get_collision_step_term(self, y, nsamples, ip=0, accumulate=1):
        c = self.seq[min(self.calls, len(self.seq) - 1)]
        self.calls += 1
        o = torch.ones_like(y)
        return Step(step_term=c * o, std=self._std * o)


def _prepared(particles, Ns=8):
    for p in particles:
        p.set_logx(0.0)
        p.prepare(torch.zeros(Ns, 0))


@pytest.mark.parametrize(
    ("g0", "c", "std", "atol"),
    [
        ((0.5,), (2.0,), 1.0, 1e-6),
        ((0.5, 1.5), (2.0, -1.5), 1.0, 1e-6),  # independent species via the positional ip map
        ((0.5,), (2.0,), 0.0, 1e-9),  # noise-free: driven to the solver floor, not frozen at rtol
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


def test_noop_leaves_theta_unmoved():
    """Zero drift leaves the warm start on target, so the step accepts without moving theta."""
    torch.manual_seed(0)
    toy = ConstParticle(0.7)
    stepper = make_stepper(toy, ConstBath(const=0.0))
    _prepared([toy])
    res = stepper.run_step(0.0, 0.1)
    assert res["flag"] == "noop" and res["converged"] and res["iters"] == 1
    assert toy.theta.item() == pytest.approx(0.7, abs=1e-12)


@pytest.mark.parametrize("cfl_guard", [1e-3, None])
def test_cfl_guard_rejects_implausible_moment_jump(cfl_guard):
    """cfl_guard rejects a ~21x Fisher-Rao jump that the unguarded stepper accepts."""
    torch.manual_seed(0)
    toy = ConstParticle(0.5)
    stepper = make_stepper(toy, ConstBath(const=100.0, std=1e-6), cfl_guard=cfl_guard)
    _prepared([toy])
    res = stepper.run_step(0.0, 0.1)
    if cfl_guard is None:
        assert res["converged"]
    else:
        assert not res["converged"] and res["reason"] == "cfl"


@pytest.mark.parametrize(("track_error", "err"), [(True, 10.0), (False, 1.0)])
def test_embedded_error_combines_species_by_max_not_pooled(track_error, err):
    """The local-error norm takes the max over species, so a small block is not diluted; an
    untracked species drops out."""
    small = ConstParticle(0.5)
    small.track_error = track_error
    stepper = make_stepper([ConstParticle(0.5), small], ConstBath(const=[0.0, 0.0]))
    en = stepper.error_norm
    en.atol, en.rtol, en.c_mc = 0.0, 0.0, 1.0  # scale = std, so err = rms(e/std)
    gs = [torch.ones(400), torch.ones(1)]  # zero residual: only the embedded error is under test
    errs = [torch.ones(400), 10.0 * torch.ones(1)]
    itr = iterate(g_targets=gs, g_minuses=gs, errs=errs, err_stds=gs, weights=gs, gs=gs)
    assert stepper._residual_metrics(itr)[3] == pytest.approx(err, rel=1e-9)


def test_reduced_chi2_worst_species_and_noisefree_residual():
    """The joint reduced chi2 is the max over species, a noise-free one read off its residual."""
    torch.manual_seed(0)
    stepper = make_stepper([ConstParticle(0.7), ConstParticle(0.7)], ConstBath(const=[0.0, 0.0]))
    en = stepper.error_norm
    en.atol = 1e-6
    Ns = 8
    g_minus = [0.7 * torch.ones(Ns)] * 2
    w, stds, fits = [torch.ones(Ns)] * 2, [torch.ones(Ns), torch.zeros(Ns)], g_minus

    def metrics(targets):
        return stepper._residual_metrics(
            iterate(
                g_targets=targets,
                g_minuses=g_minus,
                errs=[None, None],
                err_stds=stds,
                weights=w,
                gs=fits,
            )
        )

    # the matched noise-free species does not block; the noisy one alone sets chi2
    chi = metrics([0.7 + 3.0 * torch.ones(Ns), 0.7 * torch.ones(Ns)])[0]
    assert chi == pytest.approx(9.0 / stepper._CHI2_1_MEDIAN, rel=1e-9)
    assert metrics(g_minus)[0] == 0.0

    # an unsolved noise-free target reads against noisefree_atol + noisefree_rtol*|g|
    chi2, _sval, fres, _err = metrics([0.7 * torch.ones(Ns), 1.05 * torch.ones(Ns)])
    sc = en.noisefree_atol + en.noisefree_rtol * 1.05
    assert chi2 == pytest.approx((0.35 / sc) ** 2, rel=1e-9)
    assert chi2 > stepper.picard.chi2_acc
    # fres scores the same residual against the local-error band, decades looser
    assert fres == pytest.approx((0.35 / (en.atol + en.rtol * 0.7)) ** 2, rel=1e-9)


def test_plateau_accepts_at_expressivity_floor():
    """A drift a constant model cannot fit plateaus above the MC floor: accept, not reject."""
    torch.manual_seed(0)
    toy = ConstParticle(0.3)
    stepper = make_stepper(
        toy, SplitBath(a=1.0, std=1e-2), picard=dict(max_iters=10, plateau_patience=3)
    )
    _prepared([toy])
    res = stepper.run_step(0.0, 0.1)
    assert res["flag"] == "healthy" and res["converged"]
    assert stepper.observer.redchi2[-1] > stepper.picard.chi2_acc
    assert res["iters"] >= 2


def test_windowed_plateau_lets_steady_slow_descent_continue():
    """A descent below eta_plateau each iteration but above it cumulatively is not a plateau."""
    patience, eta = 3, 0.05
    steady = [0.96**k for k in range(patience + 1)]  # ~11.5% over the window
    assert not ODEStepper._windowed_plateau(steady, patience, eta)
    flat = [0.99**k for k in range(patience + 1)]  # ~3% over the window
    assert ODEStepper._windowed_plateau(flat, patience, eta)
    assert not ODEStepper._windowed_plateau(steady[:patience], patience, eta)


def _bdf2_pair(**picard):
    """Two bdf2 steps of g' = 0.5 g: the Euler self-start, then one with an embedded error."""
    torch.manual_seed(0)
    toy = ConstParticle(1.0)
    stepper = make_stepper(
        toy, LinearBath(toy, lam=0.5), scheme=IntegratorScheme("bdf2"), picard=picard
    )
    _prepared([toy])
    r1 = stepper.run_step(0.0, 0.1)
    return r1, stepper.run_step(0.1, 0.2, old_solutions=[r1["solution_carry"]], dlogx_prevs=[0.1])


def test_inner_tol_stops_the_solve_at_a_fraction_of_the_embedded_error():
    """inner_tol accepts once sqrt(fres) <= inner_tol*err, and is off by default."""
    b1, b2 = _bdf2_pair(max_iters=20, plateau_patience=3)
    assert b1["err"] is None and b2["err"] is not None
    assert b2["reason"] == "mc-floor"
    assert math.sqrt(b2["fres"]) < 1e-3 * b2["err"]

    iters = []
    for inner_tol in (0.1, 0.01):
        r1, r2 = _bdf2_pair(max_iters=20, plateau_patience=3, inner_tol=inner_tol)
        assert r1["reason"] != "tol-conv"  # no embedded estimate on the self-start rung
        assert r2["converged"] and r2["reason"] == "tol-conv"
        assert math.sqrt(r2["fres"]) <= inner_tol * r2["err"]
        iters.append(r2["iters"])
    assert iters[0] < iters[1] < b2["iters"]
    unreachable = _bdf2_pair(max_iters=20, plateau_patience=3, inner_tol=1e-12)[1]
    assert unreachable["iters"] == b2["iters"]


def test_inner_tol_never_accepts_before_a_gn_step():
    """A wide-open inner_tol still spends one applied GN step before it may accept."""
    res = _bdf2_pair(inner_tol=1e6)[1]
    assert res["converged"] and res["reason"] == "tol-conv"
    assert res["iters"] == 2
    assert _bdf2_pair(inner_tol=1e6, min_iters=3)[1]["iters"] >= 4


def test_diverging_step_rejected():
    """A non-contractive implicit map is rejected as diverged, outside the tolerance band."""
    torch.manual_seed(0)
    toy = ConstParticle(1.0)
    stepper = make_stepper(
        toy, LinearBath(toy, lam=40.0), picard=dict(max_iters=10, div_factor=5.0)
    )
    _prepared([toy])
    res = stepper.run_step(0.0, 0.1)
    assert res["flag"] == "stall" and not res["converged"] and res["reason"] == "diverged"
    assert res["fres"] > stepper.picard.div_fres


def test_solve_loss_spike_at_a_warm_start_still_accepts():
    """A solve-loss spike inside the tolerance band is accepted, not read as a divergence."""
    torch.manual_seed(0)
    toy = ConstParticle(100.0)  # large g so the rtol*|g| band dominates the MC std
    stepper = make_stepper(toy, RelapseBath([0.01, 0.05], std=1e-3))
    _prepared([toy])
    res = stepper.run_step(0.0, 0.1)
    assert res["converged"] and res["flag"] in ("healthy", "noop")
    assert res["fres"] < 1.0


@pytest.mark.parametrize("cap_commits", [False, True])
def test_a_capped_step_is_usable_only_when_cap_commits(cap_commits):
    """A cap exit leaves an ordinary iterate; usable tells run_march whether to keep it."""
    torch.manual_seed(0)
    toy = ConstParticle(1.0)
    # inner_tol without an embedded error keeps an accept armed but unreachable: every step caps
    kw = dict(chi2_acc=None, eta_plateau=None, inner_tol=0.0, max_iters=1, cap_commits=cap_commits)
    stepper = make_stepper(toy, LinearBath(toy, lam=0.5), picard=kw)
    _prepared([toy])
    res = stepper.run_step(0.0, 0.1)
    assert res["flag"] == "cap" and res["usable"] == cap_commits
    assert not res["converged"] or cap_commits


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


@pytest.mark.parametrize("name", ["implicit_euler", "bdf2", "crank_nicolson"])
def test_self_start_chain_reaches_full_history(name):
    """Every rung converges, and a finite err appears once one snapshot exists, Euler included."""
    torch.manual_seed(0)
    toy = ConstParticle(1.0)
    stepper = make_stepper(toy, LinearBath(toy, lam=0.5), scheme=IntegratorScheme(name))
    _prepared([toy])
    r1 = stepper.run_step(0.0, 0.1)
    assert r1["converged"] and r1["err"] is None
    r2 = stepper.run_step(0.1, 0.2, old_solutions=[r1["solution_carry"]], dlogx_prevs=[0.1])
    assert r2["converged"] and r2["err"] is not None
    r3 = stepper.run_step(
        0.2,
        0.3,
        old_solutions=[r2["solution_carry"], r1["solution_carry"]],
        dlogx_prevs=[0.1, 0.1],
    )
    assert r3["converged"] and math.isfinite(r3["err"])


def test_step_metrics_are_invariant_under_the_species_scale():
    """A species 2^-40 smaller steps with the same iters, fres and err: no absolute floor binds."""

    def second_step(scale):
        torch.manual_seed(0)
        toy = ConstParticle(scale)
        stepper = make_stepper(toy, LinearBath(toy, lam=0.5, std=1e-9 * scale))
        _prepared([toy])
        r1 = stepper.run_step(0.0, 0.1)
        r2 = stepper.run_step(0.1, 0.2, old_solutions=[r1["solution_carry"]], dlogx_prevs=[0.1])
        return r2["iters"], r2["fres"], r2["err"]

    assert second_step(2.0**-40) == pytest.approx(second_step(1.0), rel=1e-9)


class RowLinearBath(BathDouble):
    """dg/dlogx = lam*g with a relative std."""

    def __init__(self, particle, lam, rel_std):
        self.particle, self.lam, self.rel_std = particle, lam, rel_std

    def get_collision_step_term(self, y, nsamples, ip=0, accumulate=1):
        g = self.particle.fit_quantity(self.particle._rho, y).detach()
        return Step(step_term=self.lam * g, std=self.rel_std * g)


def test_step_metrics_are_invariant_under_the_row_masses():
    """Rows 8 decades apart in mass step with the same iters, fres, err and redchi2."""

    def second_step(decades):
        torch.manual_seed(0)
        toy = ConstParticle(1.0)
        forward = toy.forward  # the row masses sit outside theta
        toy.forward = lambda c, y, *consts: forward(c, y, *consts) * 10.0 ** (decades * c[0])
        stepper = make_stepper(
            toy,
            RowLinearBath(toy, lam=0.5, rel_std=1e-3),
            condition0=torch.zeros(1, 1),
            condition_prior=ConditionPrior(a=LinearAxis(-1.0, 1.0)),
            picard={"min_iters": 1},
        )
        toy.prepare(torch.zeros(8, 1))
        r1 = stepper.run_step(0.0, 0.1)
        r2 = stepper.run_step(0.1, 0.2, old_solutions=[r1["solution_carry"]], dlogx_prevs=[0.1])
        return r2["iters"], r2["fres"], r2["err"], *stepper.observer.redchi2

    assert second_step(4.0) == pytest.approx(second_step(0.0), rel=1e-9)
