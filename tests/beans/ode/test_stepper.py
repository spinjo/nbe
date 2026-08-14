"""ODEStepper: analytic ODE integration, the plateau-accept Picard exit, FSAL old-node, CN 2nd order."""

import math

import pytest
import torch

from beans.mlp import MLP
from beans.natgrad import GramEighSolver, NaiveEighSolver, NaturalGradientOptimizer
from beans.ode import (
    BDF2,
    CrankNicolson,
    FixedStep,
    ImplicitEuler,
    ODEStepper,
    ParameterTrajectory,
)
from beans.particle import G_MEASURE_POWERS, LearnedParticle

from .conftest import (
    ConstParticle,
    LinearBath,
    MockBath,
    RelapseBath,
    SplitBath,
    Step,
)

GEN_KWARGS = dict(conc_mean=2, conc_std=5, rate_mean=1, rate_std=1, num_quad=32)


def _stepper(particles, bath, scheme=None, solver=None, **over):
    opt = NaturalGradientOptimizer(
        particles if isinstance(particles, (list, tuple)) else [particles],
        # the shipped conditioning (config/training/natgrad.yaml): the Tikhonov damping is
        # load-bearing for the moment solve's nonlinear robustness, so tests must not run without it
        solver=solver or NaiveEighSolver(rcond=1e-12, diag_shift=1e-8),
        step_control="line_search",
    )
    kw = dict(
        condition0=torch.zeros(1, 0),
        batchsize=8,
        nsamples=4,
        max_iters=50,
        chi2_acc=1.2,
        eta_plateau=0.05,
        plateau_patience=3,
    )
    kw.update(over)
    return ODEStepper(particles, bath, opt, scheme or ImplicitEuler(), **kw)


def test_stepper_integrates_constant_ode():
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    g0, c, dlogx, N, Ns = 0.5, 2.0, 0.1, 5, 8

    toy = ConstParticle(g0)
    stepper = _stepper(toy, MockBath(const=c), batchsize=Ns)
    traj = ParameterTrajectory(toy)
    ctrl = FixedStep(dlogx)

    logx = 0.0
    toy.set_logx(logx)
    toy.prepare(torch.zeros(1, 0).expand(Ns, -1))
    traj.snapshot(logx)

    for _ in range(N):
        logx_new = logx + ctrl.next_dlogx()
        res = stepper.run_step(logx, logx_new)
        assert res["converged"] and res["flag"] == "healthy"

        # one record per Picard iteration; val == min redchi2 (monotone descent)
        redchi2 = stepper.tel.current_picard("redchi2")
        fres = stepper.tel.current_picard("fres")
        assert len(redchi2) == res["iters"] and len(fres) == res["iters"]
        assert all(math.isfinite(v) for v in redchi2)
        assert all(math.isfinite(v) for v in fres)
        # line_search exposes no metric_norm_sq -> the trust-region conditioning curve stays None
        assert all(v is None for v in stepper.tel.current_picard("tr_norm"))
        assert min(redchi2) == pytest.approx(redchi2[-1], abs=1e-9)

        traj.snapshot(logx_new)
        logx = logx_new

    # exact (implicit) Euler integration of dg/dlogx = const: theta = g0 + N*dlogx*c
    assert toy.theta.item() == pytest.approx(g0 + N * dlogx * c, abs=1e-6)
    for k, lxi in enumerate(traj.logxs):
        assert traj._snaps[lxi]["theta"].item() == pytest.approx(g0 + k * dlogx * c, abs=1e-6)


def test_sigma_rel_and_wall_meters_recorded():
    """The scan25 cross-run meters land in the committed slot: per-species sigma_rel (IS-integrated
    relative MC sigma = sum(std/q)/sum(|s|/q); the outer q cancels for a constant term, so the mock's
    std/|const| is exact) and the per-attempt wall split (wall_train only under a madnis bath)."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    toy = ConstParticle(0.5)
    stepper = _stepper(toy, MockBath(const=2.0, std=1.0), batchsize=8)
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))
    res = stepper.run_step(0.0, 0.1)
    assert res["converged"]
    sig = stepper.tel.current_species("sigma_rel")
    assert len(sig) == 1 and sig[0] == pytest.approx(0.5, rel=1e-9)
    assert stepper.tel.current("wall_coll") >= 0.0
    assert stepper.tel.current("wall_train") is None


def test_stepper_number_measure_routes_and_integrates():
    """g_measure="number" routes draws through sample_outer + outer_log_prob. With a flat-E toy the
    tilt is the identity, so the integration result must match the eta measure (sample/get_log_prob)
    exactly."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    g0, c, dlogx, N, Ns = 0.5, 2.0, 0.1, 5, 8

    toy = ConstParticle(g0)
    toy.g_measure, toy.g_power = "number", 1  # tilted outer surface (sample_outer/outer_log_prob)
    stepper = _stepper(toy, MockBath(const=c), batchsize=Ns)
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(Ns, -1))

    logx = 0.0
    for _ in range(N):
        res = stepper.run_step(logx, logx + dlogx)
        assert res["converged"] and res["flag"] == "healthy"
        logx += dlogx
    assert toy.theta.item() == pytest.approx(g0 + N * dlogx * c, abs=1e-6)


def test_stepper_g_measure_dispatch():
    """_draw_outer / _sampling_density always call sample_outer/outer_log_prob, which resolve the
    tilt from the particle's OWN g_power -- p=0 falling back to sample/get_log_prob internally.
    Every particle declares g_measure, so all three values must route."""
    torch.set_default_dtype(torch.float64)

    class _RoutingSpy:  # not a real particle; only the outer draw/density surface is exercised
        def sample(self, n):
            return torch.full((1, n), 2.0), torch.full((1, n), -2.0)

        def sample_outer(self, n):
            p = self.g_power
            if p == 0:
                return self.sample(n)
            return torch.full((1, n), 5.0 + p), torch.full((1, n), -5.0 - p)

        def get_log_prob(self, y):
            return torch.full_like(y, 3.0)

        def outer_log_prob(self, y):
            p = self.g_power
            if p == 0:
                return self.get_log_prob(y)
            return torch.full_like(y, 8.0 + p)

    spy, y = _RoutingSpy(), torch.ones(1, 4)
    stepper = _stepper(ConstParticle(0.5), MockBath(const=0.0))
    cases = [("eta", 2.0, 3.0), ("number", 6.0, 9.0), ("energy", 7.0, 10.0)]
    for measure, draw_val, dens_logval in cases:
        spy.g_power = G_MEASURE_POWERS[measure]  # the particle's own measure selects the surface
        assert torch.all(stepper._draw_outer(spy, 4) == draw_val)
        q = stepper._sampling_density(spy, y)
        torch.testing.assert_close(q, torch.full((4,), math.exp(dens_logval)))


def test_stepper_two_species_independent():
    """Two species integrate independently to g0_k + N*dlogx*c_k via the positional batch<->particle map."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    (g0A, g0B), (cA, cB), dlogx, N, Ns = (0.5, 1.5), (2.0, -1.5), 0.1, 4, 8

    toyA, toyB = ConstParticle(g0A), ConstParticle(g0B)
    particles = [toyA, toyB]
    stepper = _stepper(particles, MockBath(const=[cA, cB]), batchsize=Ns)

    logx = 0.0
    for p in particles:
        p.set_logx(logx)
        p.prepare(torch.zeros(1, 0).expand(Ns, -1))
    ctrl = FixedStep(dlogx)
    for _ in range(N):
        logx_new = logx + ctrl.next_dlogx()
        res = stepper.run_step(logx, logx_new)
        assert res["converged"]
        logx = logx_new

    assert toyA.theta.item() == pytest.approx(g0A + N * dlogx * cA, abs=1e-6)
    assert toyB.theta.item() == pytest.approx(g0B + N * dlogx * cB, abs=1e-6)


def test_stepper_integrates_noise_free_species():
    """A NOISE-FREE species (std=0, e.g. the neff EM sector) must be driven each step, not frozen: it
    integrates the constant ODE to g0 + N*dlogx*c like any other species, to the SOLVER floor (not the
    rtol scale, whose one-signed per-step residual would accumulate ~N*rtol over the march)."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    g0, c, dlogx, N, Ns = 0.5, 2.0, 0.1, 5, 8
    toy = ConstParticle(g0)
    stepper = _stepper(toy, MockBath(const=c, std=0.0), batchsize=Ns)  # std=0 -> noise-free
    logx = 0.0
    toy.set_logx(logx)
    toy.prepare(torch.zeros(1, 0).expand(Ns, -1))
    for _ in range(N):
        res = stepper.run_step(logx, logx + dlogx)
        assert res["converged"]
        logx += dlogx
    assert toy.theta.item() != pytest.approx(g0, abs=1e-3)  # NOT frozen
    assert toy.theta.item() == pytest.approx(g0 + N * dlogx * c, abs=1e-9)  # solver-floor accurate


def test_noop_leaves_theta_unmoved():
    """Zero drift -> the warm start already sits at the target (chi^2 ~ 0) -> iteration-0 no-op: accept
    without moving theta (the massless-gate logic). ConstParticle has no pin channel; a pin-capable
    species does still solve its moments on a noop (see test_noop_exit_runs_the_pin_channel)."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    toy = ConstParticle(0.7)
    stepper = _stepper(toy, MockBath(const=0.0))
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))

    res = stepper.run_step(0.0, 0.1)
    assert res["flag"] == "noop" and res["converged"]
    assert res["iters"] == 1  # accepted on the first iterate, no descent step
    assert toy.theta.item() == pytest.approx(0.7, abs=1e-12)


def test_by_species_fold_keeps_per_species_list():
    """_history_entry's *_by channels expose the raw per-species optimizer lists (None-padded)."""
    assert ODEStepper._by_species({"rank": [11, None, 1]}, "rank") == [11, None, 1]
    assert ODEStepper._by_species({}, "rank") == []
    assert ODEStepper._by_species({"rank": None}, "rank") == []


def test_zero_drift_both_species_is_immediate_noop():
    """When every species sits at its target (zero drift), the warm start is already at the fixed
    point: iteration-0 mc-floor accept (flag 'noop'), nothing solved, both thetas untouched."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    toyA, toyB = ConstParticle(0.7), ConstParticle(1.5)
    particles = [toyA, toyB]
    stepper = _stepper(particles, MockBath(const=[0.0, 0.0]), batchsize=8)
    for p in particles:
        p.set_logx(0.0)
        p.prepare(torch.zeros(1, 0).expand(8, -1))

    res = stepper.run_step(0.0, 0.1)
    assert res["flag"] == "noop" and res["converged"]
    assert res["iters"] == 1
    assert toyA.theta.item() == pytest.approx(0.7, abs=1e-12)
    assert toyB.theta.item() == pytest.approx(1.5, abs=1e-12)


def test_cfl_guard_rejects_implausible_moment_jump():
    """A committed step whose g=y^2*f moves implausibly far in one step is a huge Fisher-Rao length,
    which cfl_guard rejects as the blow-up backstop. Here a huge constant source drives theta ~21x
    its start -> reject with reason 'cfl'; with the guard off, nothing backstops it and the noisy
    mc-floor accepts."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    toy = ConstParticle(0.5)
    # target = g0 + dlogx*const = 0.5 + 0.1*100 = 10.5 -> a ~21x moment jump: a large Fisher-Rao move
    stepper = _stepper(toy, MockBath(const=100.0, std=1e-6), batchsize=8, cfl_guard=1e-3)
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))

    res = stepper.run_step(0.0, 0.1)
    assert not res["converged"] and res["reason"] == "cfl"

    # control: same jump with the guard off -> no backstop, accepted.
    torch.manual_seed(0)
    toy2 = ConstParticle(0.5)
    stepper2 = _stepper(toy2, MockBath(const=100.0, std=1e-6), batchsize=8, cfl_guard=None)
    toy2.set_logx(0.0)
    toy2.prepare(torch.zeros(1, 0).expand(8, -1))
    res2 = stepper2.run_step(0.0, 0.1)
    assert res2["converged"] and res2["flag"] in ("healthy", "noop")


def test_plateau_accepts_at_expressivity_floor():
    """A per-sample alternating drift a constant model cannot fit: the solve converges to a plateau
    ABOVE the MC floor (expressivity-limited) -> accept as healthy, NOT reject."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    toy = ConstParticle(0.3)
    stepper = _stepper(toy, SplitBath(a=1.0, std=1e-2), plateau_patience=3)
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))

    res = stepper.run_step(0.0, 0.1)
    assert res["flag"] == "healthy" and res["converged"]
    assert (
        stepper.tel.current_picard("redchi2")[-1] > stepper.chi2_acc
    )  # plateaued above the MC noise floor (expressivity-limited)
    assert res["iters"] >= 2  # descended, then plateaued for `patience` iters


def test_inner_tol_stops_the_solve_at_a_fraction_of_the_embedded_error():
    """inner_tol couples the inner solve to the scheme's OWN embedded error: accept once
    sqrt(fres) <= inner_tol*err. Both sides go through the same _conv_scale band, so the criterion is
    the scale-free ratio "solve residual / predictor error". Off by default; a ratio the solve cannot
    reach never fires (mc-floor still governs), so it can only ever exit EARLIER; and on a self-start
    rung, where there is no embedded estimate at all, it is simply inactive."""
    torch.set_default_dtype(torch.float64)

    def run(**kw):
        torch.manual_seed(0)
        toy = ConstParticle(1.0)
        # contracts ~10x per Picard iterate, std=1e-9 << the atol+rtol|g| band
        stepper = _stepper(
            toy, LinearBath(toy, lam=0.5), scheme=BDF2(), max_iters=20, plateau_patience=3, **kw
        )
        toy.set_logx(0.0)
        toy.prepare(torch.zeros(1, 0).expand(8, -1))
        r1 = stepper.run_step(0.0, 0.1)  # self-start rung: err is None
        r2 = stepper.run_step(0.1, 0.2, old_solutions=[r1["solution_carry"]], dlogx_prevs=[0.1])
        return r1, r2

    (b1, b2) = run()
    assert b1["err"] is None and b2["err"] is not None
    assert b2["reason"] == "mc-floor"  # off by default: solves down to the noise
    assert math.sqrt(b2["fres"]) < 1e-3 * b2["err"]  # ... decades below the committed error

    for inner_tol in (0.1, 0.01):
        r1, r2 = run(inner_tol=inner_tol)
        # no embedded estimate on the self-start rung -> the criterion cannot have fired there
        assert r1["reason"] != "tol-conv"
        assert r2["flag"] == "healthy" and r2["converged"] and r2["reason"] == "tol-conv"
        assert r2["iters"] < b2["iters"]
        assert math.sqrt(r2["fres"]) <= inner_tol * r2["err"]  # inside the ratio it was asked for

    assert run(inner_tol=0.1)[1]["iters"] < run(inner_tol=0.01)[1]["iters"]  # monotone
    # unreachable ratio -> never fires, mc-floor governs exactly as with inner_tol off
    assert run(inner_tol=1e-12)[1]["iters"] == b2["iters"]


def test_inner_tol_never_accepts_before_a_gn_step():
    """The FREEZE guard. A wide-open inner_tol still has to spend one applied GN step: at iteration 0
    the residual measures the WARM START, not a solve, and a march whose whole per-step motion sits
    inside the error band would otherwise never update theta at all -- measured, phi4_1 froze 27/27
    steps under the absolute form, reporting a perfect n/n0 because nothing moved. `min_iters` can
    raise the floor but never lower it."""
    torch.set_default_dtype(torch.float64)

    def run(**kw):
        torch.manual_seed(0)
        toy = ConstParticle(1.0)
        stepper = _stepper(toy, LinearBath(toy, lam=0.5), scheme=BDF2(), inner_tol=1e6, **kw)
        toy.set_logx(0.0)
        toy.prepare(torch.zeros(1, 0).expand(8, -1))
        r1 = stepper.run_step(0.0, 0.1)
        return stepper.run_step(0.1, 0.2, old_solutions=[r1["solution_carry"]], dlogx_prevs=[0.1])

    res = run()
    assert res["converged"] and res["reason"] == "tol-conv"
    assert res["iters"] == 2  # one applied GN step, then the exit test -- never 1
    assert run(min_iters=3)["iters"] >= 4  # min_iters raises the floor


def test_windowed_plateau_lets_steady_slow_descent_continue():
    """The exit-plateau criterion is windowed: a steady descent that improves the solve loss by less
    than eta_plateau EACH iteration but clears it CUMULATIVELY over `patience` iterations is NOT a
    plateau. A genuinely flat loss still plateaus."""
    patience, eta = 3, 0.05
    # 4%/iter descent: each step < 5%, but 1-(0.96**3) ~ 11.5% over the window -> keep going
    steady = [1.0 * 0.96**k for k in range(patience + 1)]
    assert not ODEStepper._windowed_plateau(steady, patience, eta)
    # 1%/iter: ~3% over the window < 5% -> plateau
    flat = [1.0 * 0.99**k for k in range(patience + 1)]
    assert ODEStepper._windowed_plateau(flat, patience, eta)
    # not enough history yet -> never a plateau
    assert not ODEStepper._windowed_plateau(steady[:patience], patience, eta)


def test_diverging_step_rejected():
    """A non-contractive implicit map (dlogx*lambda = 4 > 1) makes the Picard solve blow up -> stall.
    A GENUINE divergence sits outside the tolerance band (fres > div_fres), so that half of the test
    does not rescue it.

    This branch is NOT deletable, which is why it is still here: _windowed_plateau's test is
    one-sided (a GROWING solve loss trivially "improved by less than eta_plateau"), so without the
    divergence reject this very case exits `healthy`/plateau instead of rejecting."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    toy = ConstParticle(1.0)
    stepper = _stepper(toy, LinearBath(toy, lam=40.0), max_iters=10, div_factor=5.0)
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))

    res = stepper.run_step(0.0, 0.1)  # dlogx*lambda = 0.1*40 = 4 -> diverges
    assert res["flag"] == "stall" and not res["converged"]
    assert res["reason"] == "diverged"
    assert res["fres"] > stepper.div_fres  # outside the tolerance band -> a real divergence


def test_solve_loss_spike_at_a_warm_start_still_accepts():
    """The counter-case the deleted divergence branch needed its fres floor for: a near-fixed-point
    warm start plus a resolved step-term jump spikes the Fisher solve loss by orders of magnitude
    while the residual stays far below the tolerance band. That must converge and accept -- a growth
    test on sval alone would have rejected it."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    # large g so sc ~ rtol*|g| ~ 0.1 dominates the MC std (1e-3)
    seq = [0.01, 0.05, 0.05, 0.05, 0.05, 0.05]  # jump at iter 1 spikes sval, then settles
    toy = ConstParticle(100.0)
    stepper = _stepper(toy, RelapseBath(seq, std=1e-3))
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))

    res = stepper.run_step(0.0, 0.1)
    assert res["converged"] and res["flag"] in ("healthy", "noop")
    assert res["fres"] < 1.0


def _integrate_linear(scheme, lam, h, n_steps, g0=1.0, Ns=8):
    toy = ConstParticle(g0)
    stepper = _stepper(toy, LinearBath(toy, lam), scheme=scheme, batchsize=Ns, max_iters=80)
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(Ns, -1))
    # 2-deep solution-history carry (inert for ImplicitEuler; BDF2 uses only the first slot; CN
    # uses both once it reaches full history depth).
    old_solution, old_solution2 = None, None
    dlogx_prev, dlogx_prev2 = None, None
    logx = 0.0
    for _ in range(n_steps):
        res = stepper.run_step(
            logx,
            logx + h,
            old_solutions=[old_solution, old_solution2],
            dlogx_prevs=[dlogx_prev, dlogx_prev2],
        )
        assert res["converged"], f"linear ODE step did not converge ({res['flag']})"
        if res["solution_carry"] is not None:
            old_solution2 = old_solution
            old_solution = res["solution_carry"]
        dlogx_prev2 = dlogx_prev
        dlogx_prev = h
        logx += h
    return toy.theta.item()


def test_crank_nicolson_is_second_order():
    """Global-error Richardson check on g'=lambda*g: implicit Euler ~ O(h), Crank-Nicolson ~ O(h^2)."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    lam, T = 0.5, 0.4
    exact = math.exp(lam * T)

    def err(scheme, h):
        return abs(_integrate_linear(scheme, lam, h, round(T / h)) - exact)

    eE1, eE2 = err(ImplicitEuler(), 0.1), err(ImplicitEuler(), 0.05)
    eC1, eC2 = err(CrankNicolson(), 0.1), err(CrankNicolson(), 0.05)

    assert 1.7 < eE1 / eE2 < 2.4  # 1st order: error halves
    assert 3.3 < eC1 / eC2 < 4.7  # 2nd order: error quarters
    assert eC1 < eE1  # CN strictly more accurate at the same step


def test_bdf2_is_second_order():
    """Global-error Richardson check on g'=lambda*g: BDF2 ~ O(h^2) (one Euler self-start step aside,
    which itself contributes O(h^2) globally). Also strictly beats implicit Euler at equal step."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    lam, T = 0.5, 0.4
    exact = math.exp(lam * T)

    def err(scheme, h):
        return abs(_integrate_linear(scheme, lam, h, round(T / h)) - exact)

    eB1, eB2 = err(BDF2(), 0.1), err(BDF2(), 0.05)
    eE1 = err(ImplicitEuler(), 0.1)
    assert 3.3 < eB1 / eB2 < 4.7  # 2nd order: error quarters
    assert eB1 < eE1  # BDF2 strictly more accurate than 1st-order Euler at the same step


def test_bdf2_solution_carry_and_embedded_error():
    """BDF2 returns a solution_carry every step, self-starts as Euler (no embedded error on step 1),
    then exposes a finite err from step 2 using the carried g_{n-1}."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    toy = ConstParticle(1.0)
    stepper = _stepper(toy, LinearBath(toy, lam=0.5), scheme=BDF2())
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))

    r1 = stepper.run_step(0.0, 0.1)  # self-start (no g_{n-1}) -> implicit Euler
    assert r1["converged"] and r1["err"] is None
    assert r1["solution_carry"] is not None and len(r1["solution_carry"]) == 1
    r2 = stepper.run_step(
        0.1, 0.2, old_solutions=[r1["solution_carry"]], dlogx_prevs=[0.1]
    )  # BDF2 proper
    assert r2["converged"] and r2["err"] is not None and math.isfinite(r2["err"])


def test_crank_nicolson_self_start_chain_reaches_full_history():
    """CN's 3-rung self-start (Euler -> BDF2 -> full 3-snapshot CN) all converge in sequence, and by
    the 3rd step (2 carried snapshots available) the target routes through the full formula."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    toy = ConstParticle(1.0)
    stepper = _stepper(toy, LinearBath(toy, lam=0.5), scheme=CrankNicolson())
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))

    r1 = stepper.run_step(0.0, 0.1)  # rung 1: no history -> implicit Euler
    assert r1["converged"] and r1["err"] is None
    r2 = stepper.run_step(0.1, 0.2, old_solutions=[r1["solution_carry"]], dlogx_prevs=[0.1])
    assert r2["converged"] and r2["err"] is not None  # rung 2: BDF2-equivalent
    r3 = stepper.run_step(
        0.2,
        0.3,
        old_solutions=[r2["solution_carry"], r1["solution_carry"]],
        dlogx_prevs=[0.1, 0.1],
    )
    assert r3["converged"] and r3["err"] is not None and math.isfinite(r3["err"])  # full history


class _WeightP:  # minimal particle double exposing q = exp(log_prob) and g = fit_quantity
    g_measure, g_power = "eta", 0  # p=0: the outer surface IS get_log_prob (the only one here)

    @staticmethod
    def weight_quantity(g, y):  # AbstractParticle's passthrough default
        return g

    def __init__(self, q, g):
        self._logq, self._g = q.log(), g

    def get_log_prob(self, y):
        return self._logq

    def outer_log_prob(self, y):  # p=0 -> get_log_prob, as AbstractParticle does
        return self.get_log_prob(y)

    def fit_quantity(self, condition, y):
        return self._g


def test_weights_are_pure_fisher():
    """GN weights are exactly the pure Fisher weight 1/(q*g) -- eps-clamped only, never capped, so a
    single dominating draw keeps its full share of the metric."""
    torch.set_default_dtype(torch.float64)
    stepper = _stepper(ConstParticle(0.5), MockBath(const=1.0))
    q = torch.ones(6)
    g = torch.tensor([0.1, 0.2, 0.5, 1.0, 2.0, 5.0])
    w = stepper._weights_and_pre_gn(_WeightP(q, g), condition_s=None, y=None)[0]
    assert torch.allclose(w, 1.0 / (q * g))

    gh = torch.full((200,), 1.0)
    gh[0] = 1e-6
    wh = stepper._weights_and_pre_gn(_WeightP(torch.ones(200), gh), condition_s=None, y=None)[0]
    assert float((wh / wh.sum()).max()) > 0.9  # the dominator keeps its full share (no cap)


def test_natgrad_constants_batched():
    """LearnedParticle.fit_quantity works at B=Ns and at B=1."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    Ns = 8
    p = LearnedParticle(
        condition_dim=0,
        mass=2.0,
        is_boson=True,
        temperature=1.0,
        dofs=1,
        generator_kwargs=dict(n_dist=5, **GEN_KWARGS),
    )
    y = torch.linspace(0.2, 2.0, Ns)
    condition_s = torch.zeros(Ns, 0)

    p.prepare(condition_s)  # B=Ns
    g = p.fit_quantity(condition_s, y)
    assert g.shape == (Ns,) and torch.isfinite(g).all()

    p.prepare(torch.zeros(1, 0))  # B=1
    g1 = p.fit_quantity(condition_s, y)
    assert g1.shape == (Ns,) and torch.isfinite(g1).all()


def _eta_particle(seed=0, Ns=64, is_boson=True, mass=2.0):
    """A prepared massive LearnedParticle with the eta/scale channel live (supports_pins=True). It keeps
    the default g_measure="number", so the outer draw density (_sampling_density) is outer_log_prob
    at power=1 -- the density the pin tests below reference directly as `q`."""
    torch.manual_seed(seed)
    p = LearnedParticle(
        condition_dim=0,
        mass=mass,
        is_boson=is_boson,
        temperature=1.0,
        dofs=1,
        generator_kwargs=dict(n_dist=5, **GEN_KWARGS),
    )
    condition_s = torch.zeros(Ns, 0)
    p.prepare(condition_s)
    return p, condition_s


def _sharpen_rate(p, b):
    """Shift every mixture component's rate channel by b -- a reachable distortion of the fit, used
    to build a target the pin solve can actually hit. b > 0 sharpens (a colder spectrum)."""
    gen = p.generator.generator
    with torch.no_grad():
        gp = p.net.generator_params
        raw = gp.reshape(*gp.shape[:-1], gen.n_dist, gen.CHANNELS).clone()
        raw[..., 1] += b
        gp.copy_(raw.reshape(gp.shape))


def _run_pin_solve(s, condition_s, ys, targets):
    """The production sequence minus the shape step: build the batch (which carries each species'
    PinChannel), let the optimizer factorize and bind it, then run the pin solve."""
    ws, qs, gs = [], [], []
    for j, p in enumerate(s.particles):
        w_j, g_j, q_j = s._weights_and_pre_gn(p, condition_s, ys[j])
        ws.append(w_j)
        qs.append(q_j)
        gs.append(g_j.reshape(-1))
    batch = s._pin_batch(condition_s, ys, targets, ws, qs, gs)
    s.optimizer.step_batch(batch, apply=False)
    s.pins.solve(condition_s, ys, qs)
    return [item[4] for item in batch]


def _moments(p, condition_s, y, q, E):
    g = p.fit_quantity(condition_s, y).reshape(-1).detach()
    n = float((g / q).sum())
    return n, float((E * g / q).sum()) / n, g


def test_fermion_number_pin_matches_is_number_moment():
    """The fermion number pin zeroes the IS number residual exactly, for a plain scale mismatch and
    a near-saturation (f~1) target -- with no analytic fugacity, only autodiff moment gradients."""
    torch.set_default_dtype(torch.float64)
    Ns = 64
    y = torch.linspace(0.05, 6.0, Ns)

    def run(factor):
        p, rs = _eta_particle(Ns=Ns, is_boson=False)
        q = p.outer_log_prob(y).reshape(-1).exp().detach()
        target = factor * p.fit_quantity(rs, y).reshape(-1).detach()
        s = _stepper(p, MockBath(const=0.0), pins=dict(number=True, energy=False))
        _run_pin_solve(s, rs, [y], [target])
        g = p.fit_quantity(rs, y).reshape(-1).detach()
        return float((g / q).sum()), float((target / q).sum())

    n, n_t = run(1.3)
    assert n == pytest.approx(n_t, rel=1e-9)
    n2, n_t2 = run(1.2)
    assert n2 == pytest.approx(n_t2, rel=1e-9)


def test_fermion_energy_pin_recovers_reachable_target():
    """Both pins on a fermion match BOTH the number and the mean energy per particle. The two are
    coupled through Pauli blocking, and the target here is generated by a known reweight+fugacity --
    the solve reaches that STATE (the moments), not necessarily along the analytic coordinates."""
    torch.set_default_dtype(torch.float64)
    Ns = 64
    y = torch.linspace(0.05, 6.0, Ns)
    p0, rs = _eta_particle(Ns=Ns, is_boson=False)
    q = p0.outer_log_prob(y).reshape(-1).exp().detach()
    E = p0.get_energy(y).reshape(-1).detach()

    p_ref, _ = _eta_particle(Ns=Ns, is_boson=False)  # same seed -> same start
    _sharpen_rate(p_ref, 0.3)  # a reachable distortion of the mixture
    p_ref.shift_corr(0.2)
    p_ref.prepare(rs)
    t = p_ref.fit_quantity(rs, y).reshape(-1).detach()
    n_t = float((t / q).sum())
    ebar_t = float((E * t / q).sum()) / n_t

    p, _ = _eta_particle(Ns=Ns, is_boson=False)
    s = _stepper(p, MockBath(const=0.0), pins=dict(number=True, energy=True))
    _run_pin_solve(s, rs, [y], [t])
    n, ebar, _ = _moments(p, rs, y, q, E)
    # to the solve's own exit tolerance: the loop stops at max|r| <= pin_tol, so the achieved
    # moments track that knob rather than machine precision.
    assert n == pytest.approx(n_t, rel=s.pins.tol)  # number pinned to tolerance
    assert ebar == pytest.approx(ebar_t, rel=s.pins.tol)  # <E> pinned to tolerance
    assert abs(s.pins.diag[0].pin_n) > 1e-6 and abs(s.pins.diag[0].pin_E) > 1e-6  # both moved
    assert s.pins.diag[0].skipped == 0.0


def test_pin_rows_fermion_two_rows():
    """Both pins on yields a (Ns, 2) row block for a fermion (the number row and the
    <E>-centered energy row)."""
    torch.set_default_dtype(torch.float64)
    Ns = 32
    y = torch.linspace(0.05, 6.0, Ns)
    p, rs = _eta_particle(Ns=Ns, is_boson=False)
    s = _stepper(p, MockBath(const=0.0), pins=dict(number=True, energy=True))
    w, _, q = s._weights_and_pre_gn(p, rs, y)
    t = p.fit_quantity(rs, y).reshape(-1).detach() * 1.1
    rows = s.pins.rows(p, y, q, w, s.pins.targets(p, y, q, t))
    assert rows.shape == (Ns, 2)


def test_unreachable_target_refuses_and_flags():
    """A target above the Pauli ceiling sum(y^2/q) cannot be met by any theta. No move clears the
    minimum drop, so the solve REFUSES: theta is restored exactly and the skip is flagged, rather
    than half-applying a walk into f->1 where J goes dead."""
    torch.set_default_dtype(torch.float64)
    Ns = 48
    y = torch.linspace(0.05, 6.0, Ns)
    p, rs = _eta_particle(Ns=Ns, is_boson=False)
    theta0 = p.net.generator_params.detach().clone()
    g0 = p.fit_quantity(rs, y).reshape(-1).detach().clone()
    target = 1.5 * y**2  # f_target = 1.5 > 1 everywhere -> unreachable by ~160x in n
    s = _stepper(p, MockBath(const=0.0), pins=dict(number=True, energy=False))
    _run_pin_solve(s, rs, [y], [target])
    g = p.fit_quantity(rs, y).reshape(-1).detach()
    assert s.pins.diag[0].skipped == 1.0  # visible in the pin-skip event log, not silent
    torch.testing.assert_close(p.net.generator_params.detach(), theta0, rtol=0, atol=0)
    torch.testing.assert_close(g, g0, rtol=0, atol=0)
    assert (g <= y**2 + 1e-9).all()  # never pushed past the Pauli ceiling


def test_pin_number_and_energy_each_pin_their_moment():
    """A single active row pins exactly its own moment: the number row matches sum(t/q); the
    <E>-centered energy row matches the intensive sum(E t/q)/sum(t/q). Each leaves the OTHER free."""
    torch.set_default_dtype(torch.float64)
    Ns = 64
    y = torch.linspace(0.05, 6.0, Ns)
    p0, condition_s = _eta_particle(Ns=Ns)
    g0 = p0.fit_quantity(condition_s, y).reshape(-1).detach()
    E = p0.get_energy(y).reshape(-1).detach()
    q = (
        p0.outer_log_prob(y).reshape(-1).exp().detach()
    )  # scale/reweight leave the draw density fixed
    target = g0 * (1.3 + 0.2 * torch.tanh(E - E.mean()))  # scale + reshape -> the moments differ
    n_t = float((target / q).sum())
    ebar_t = float((E * target / q).sum()) / n_t  # target mean energy per particle

    def solve(pin_number, pin_energy):
        p, rs = _eta_particle(Ns=Ns)
        s = _stepper(p, MockBath(const=0.0), pins=dict(number=pin_number, energy=pin_energy))
        _run_pin_solve(s, rs, [y], [target])
        return _moments(p, rs, y, q, E)[:2]

    n_num, ebar_num = solve(pin_number=True, pin_energy=False)
    n_tmp, ebar_tmp = solve(pin_number=False, pin_energy=True)
    assert n_num == pytest.approx(n_t, rel=1e-9)  # number mode pins the number moment
    assert ebar_tmp == pytest.approx(ebar_t, rel=1e-9)  # energy mode pins the mean energy
    assert abs(ebar_num / ebar_t - 1) > 1e-3  # each pins ONLY its own moment
    assert abs(n_tmp / n_t - 1) > 1e-3


def test_pin_both_pins_number_and_energy():
    """Both rows on pin BOTH moments at once, where a single row (test above) pins only one."""
    torch.set_default_dtype(torch.float64)
    Ns = 64
    y = torch.linspace(0.05, 6.0, Ns)
    p0, condition_s = _eta_particle(Ns=Ns)
    g0 = p0.fit_quantity(condition_s, y).reshape(-1).detach()
    E = p0.get_energy(y).reshape(-1).detach()
    q = p0.outer_log_prob(y).reshape(-1).exp().detach()  # sampling density at draw time (pre-solve)
    target = g0 * (1.3 + 0.2 * torch.tanh(E - E.mean()))  # scale + reshape -> both moments differ
    n_t = float((target / q).sum())
    e_t = float((E * target / q).sum())

    p, rs = _eta_particle(Ns=Ns)
    s = _stepper(p, MockBath(const=0.0), pins=dict(number=True, energy=True))
    _run_pin_solve(s, rs, [y], [target])
    n, ebar, _ = _moments(p, rs, y, q, E)
    assert n == pytest.approx(n_t, rel=1e-9)
    assert n * ebar == pytest.approx(e_t, rel=1e-9)
    assert abs(s.pins.diag[0].pin_E) > 1e-6  # a non-trivial energy correction was applied


def test_pin_both_degenerate_falls_back_to_number():
    """With no energy spread (heavy non-rel limit, e ~ m*n) the <E>-centered row carries no leverage,
    so the Gram filter drops it and 'both' degrades to the pure number pin -- which there also fixes
    energy. The point is that a degenerate row costs rank, never a blow-up."""
    torch.set_default_dtype(torch.float64)
    Ns = 48
    y = torch.linspace(0.01, 0.05, Ns)  # tiny momenta at mass=2 -> E~m, negligible kinetic spread
    p, rs = _eta_particle(Ns=Ns)
    q = p.outer_log_prob(y).reshape(-1).exp().detach()
    g0 = p.fit_quantity(rs, y).reshape(-1).detach()
    target = 1.4 * g0  # pure scale mismatch
    s = _stepper(p, MockBath(const=0.0), pins=dict(number=True, energy=True))
    _run_pin_solve(s, rs, [y], [target])
    g = p.fit_quantity(rs, y).reshape(-1).detach()
    assert float((g / q).sum()) == pytest.approx(float((target / q).sum()), rel=1e-7)
    assert float(p.net.generator_params.abs().max()) < 10.0


def test_batch_carries_the_pin_channel():
    """The GN batch's 5th element carries the species' PinChannel: k=1 for number only, k=2 for
    both, None when both bools are off (nothing to constrain -> the plain unconstrained GN)."""
    torch.set_default_dtype(torch.float64)
    Ns = 32
    y = torch.linspace(0.05, 6.0, Ns)
    p, condition_s = _eta_particle(Ns=Ns)
    g_t = p.fit_quantity(condition_s, y).reshape(-1).detach() * 1.1
    w, q = torch.ones(Ns), torch.ones(Ns)

    def item(**over):
        s = _stepper(p, MockBath(const=0.0), **over)
        return s._pin_batch(condition_s, [y], [g_t], [w], [q], [torch.ones(Ns)])[0]

    num = item(pins=dict(number=True, energy=False))
    assert len(num) == 6 and num[4].k == 1  # number row only

    both = item(pins=dict(number=True, energy=True))
    assert both[4].k == 2  # number + energy rows

    off = item(pins=dict(number=False, energy=False))
    assert off[4] is None  # trick off -> no constraint


def test_pin_channel_works_with_mlp_head():
    """The whole point of the rank-k solve: it needs only autodiff moment gradients, so it pins an
    MLP-predicted mixture exactly -- where the analytic reparametrizations do not exist at all."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    Ns = 64
    y = torch.linspace(0.05, 6.0, Ns)

    def net(in_channels, out_channels):
        return MLP(in_channels, out_channels, hidden_channels=16, hidden_layers=2)

    p = LearnedParticle(
        net=net,
        condition_dim=0,
        force_mlp=True,
        mass=2.0,
        is_boson=True,
        temperature=1.0,
        dofs=1,
        generator_kwargs=dict(n_dist=5, **GEN_KWARGS),
    )
    rs = torch.zeros(Ns, 0)
    p.prepare(rs)
    assert p.supports_pins and not hasattr(p.net, "generator_params")

    q = p.outer_log_prob(y).reshape(-1).exp().detach()
    E = p.get_energy(y).reshape(-1).detach()
    g0 = p.fit_quantity(rs, y).reshape(-1).detach()
    target = g0 * (1.02 + 0.01 * torch.tanh(E - E.mean()))
    n_t = float((target / q).sum())
    ebar_t = float((E * target / q).sum()) / n_t

    s = _stepper(
        p,
        MockBath(const=0.0),
        solver=GramEighSolver(rcond=1e-12, diag_shift=1e-8),  # Np >> Ns: the MLP-head regime
        pins=dict(number=True, energy=True),
    )
    _run_pin_solve(s, rs, [y], [target])
    n, ebar, g = _moments(p, rs, y, q, E)
    assert n == pytest.approx(n_t, rel=1e-8)
    assert ebar == pytest.approx(ebar_t, rel=1e-8)
    assert torch.isfinite(g).all() and s.pins.diag[0].skipped == 0.0


def test_solve_motion_recorded_when_pin_off():
    """With both pins off there is no channel and theta is never touched by the
    pin solve, but the gn checkpoint is still computed every step -- that is the pins-off shadow
    diagnostic, so solve_mot must carry the unconstrained solve's REAL moment motion, not a zero
    hole. pin_n/pin_E are 0 (nothing transmitted)."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    p, _ = _eta_particle(Ns=64)
    # small std -> the residual sits above the MC floor, so the step really iterates (a noop exit
    # takes no shape step at all and would leave the checkpoint at 0 for the honest reason)
    s = _stepper(
        p, MockBath(const=0.3, std=1e-2), batchsize=64, pins=dict(number=False, energy=False)
    )
    p.set_logx(0.0)
    p.prepare(torch.zeros(64, 0))

    s.run_step(0.0, 0.05)
    tel = s.tel
    assert tel.current_species("pin_n") == [0.0] and tel.current_species("pin_E") == [0.0]
    assert abs(tel.current_species("solve_mot_n")[0]) > 1e-6  # the shape solve did move n
    assert abs(tel.current_species("solve_mot_E")[0]) > 1e-6
    assert s.pins.diag[0].pin_n == 0.0 and s.pins.diag[0].pin_E == 0.0
    assert s.pins.diag[0].skipped == 0.0


def test_gn_pin_zero_for_species_without_supports_pins():
    """A species with no pin channel (supports_pins False, e.g. a plain ConstParticle) never
    participates in the checkpoint decomposition -- its gn_n/pin_n stay exactly 0.0."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    toy = ConstParticle(0.7)
    eta_p, _ = _eta_particle(Ns=8)
    particles = [toy, eta_p]
    s = _stepper(particles, MockBath(const=[0.3, 0.3]), pins=dict(number=True, energy=True))
    for p in particles:
        p.set_logx(0.0)
        p.prepare(torch.zeros(8, 0))

    s.run_step(0.0, 0.05)
    assert (
        s.pins.diag[0].gn_n == 0.0 and s.pins.diag[0].pin_n == 0.0
    )  # species 0 (ConstParticle): no supports_pins


def test_shape_direction_is_pin_free_end_to_end():
    """The channel built by _pin_batch reaches the optimizer and neutralizes its direction: the
    step the solver returns carries exactly zero moment content, where the same solve without the
    channel moves the moments by O(1). This is the LINEAR statement -- the realized moments still
    drift at second order in the step, which is why Pins.solve re-measures them."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    Ns = 64
    y = torch.linspace(0.05, 6.0, Ns)
    p, condition_s = _eta_particle(Ns=Ns)
    s = _stepper(p, MockBath(const=0.0), batchsize=Ns, pins=dict(number=True, energy=True))
    target = p.fit_quantity(condition_s, y).reshape(-1).detach() * 1.05

    w, g, q = s._weights_and_pre_gn(p, condition_s, y)
    ch = s._pin_batch(condition_s, [y], [target], [w], [q], [g.reshape(-1)])[0][4]

    op = s.optimizer._build_op(0, condition_s, y)
    r = op.value_and_jac(s.optimizer.chunk_size)[0] - target
    d_free = s.optimizer.flatten(0, s.optimizer._direction(0, op, r, w, None)[0])
    d_pin = s.optimizer.flatten(0, s.optimizer._direction(0, op, r, w, ch)[0])

    assert float(ch.project(d_free).abs().max()) > 1e-3  # unconstrained: the moments move
    torch.testing.assert_close(ch.project(d_pin), torch.zeros(2), rtol=0, atol=1e-12)


def test_noop_exit_runs_the_pin_channel():
    """A noop applies no shape step at all, so without the moment solve it would advance logx while
    transporting exactly nothing (dn == 0) -- and the drift it drops is one-signed physics, not
    zero-mean noise. The channel must still run and move the moments."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    p, _ = _eta_particle(Ns=8)
    s = _stepper(p, MockBath(const=0.02, std=50.0), pins=dict(number=True, energy=True))
    p.set_logx(0.0)
    p.prepare(torch.zeros(8, 0))

    res = s.run_step(0.0, 0.05)
    assert res["flag"] == "noop" and res["converged"] and res["iters"] == 1
    assert abs(res["dn"][0]) > 1e-6  # transported, not dropped
    assert abs(s.pins.diag[0].pin_n) > 1e-6 and s.pins.diag[0].skipped == 0.0


def test_rejected_exit_does_not_run_the_pin_channel():
    """A rejected exit (stall/cap) must leave theta where the last APPLIED iteration put it: the
    rejecting iteration solves no moments, or a retry would compound a step that is being thrown
    away. Species 1 is pin-capable; the joint stall comes from species 0."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    toy = ConstParticle(0.7)
    eta_p, _ = _eta_particle(Ns=8)
    particles = [toy, eta_p]
    s = _stepper(
        particles,
        LinearBath([toy, toy], lam=40),
        max_iters=10,
        pins=dict(number=True, energy=True),
    )
    for p in particles:
        p.set_logx(0.0)
        p.prepare(torch.zeros(8, 0))

    res = s.run_step(0.0, 0.1)
    assert res["flag"] == "stall" and not res["converged"]
    assert s.pins.diag[1].pin_n == 0.0 and s.pins.diag[1].gn_n == 0.0


def test_error_norm_is_max_over_species_not_pooled():
    """The WRMS local-error norm combines species by MAX, not by a pooled RMS over all samples. A
    small heterogeneous block (e.g. a 1-DOF sector) must not be diluted by 1/sqrt(N) behind many
    well-fit samples -- the controller tracks whichever species is least converged."""
    torch.set_default_dtype(torch.float64)
    stepper = _stepper([ConstParticle(0.5), ConstParticle(0.5)], MockBath(const=[0.0, 0.0]))
    stepper.atol, stepper.rtol, stepper.c_mc = 0.0, 0.0, 1.0  # sc = std -> err = rms(e/std)
    N_big, N_small = 400, 1
    # neutrino-like block: many samples, all at the noise scale (per-sample e/std = 1) -> WRMS = 1.
    err_big = torch.ones(N_big)
    std_big = torch.ones(N_big)
    g_big = torch.ones(N_big)
    # EM-like block: a single badly-resolved sample, e/std = 10.
    err_small = 10.0 * torch.ones(N_small)
    std_small = torch.ones(N_small)
    g_small = torch.ones(N_small)
    norm = stepper._error_norm([err_big, err_small], [g_big, g_small], [std_big, std_small])
    assert norm == pytest.approx(10.0, rel=1e-9)  # max(1.0, 10.0), the least-converged species
    # a pooled RMS over the concatenation would bury the lone bad sample: sqrt((400*1 + 100)/401) ~ 1.12
    pooled = math.sqrt((N_big * 1.0 + N_small * 100.0) / (N_big + N_small))
    assert pooled < 1.2 and norm > 8 * pooled  # the max exposes what the pooled norm hides


def test_reduced_chi2_worst_species_and_noisefree_residual():
    """Worst-species mc-floor exit: the joint reduced chi^2 is the MAX over species. A noise-free
    species (std ~ 0) has no MC floor to divide by, so its convergence is judged by the FIT RESIDUAL
    vs sc = noisefree_atol + noisefree_rtol|g|: ~0 when the fit already matches the target (does not
    block), but LARGE for an unsolved warm start (must NOT read as converged)."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    a, b = ConstParticle(0.7), ConstParticle(0.7)
    stepper = _stepper([a, b], MockBath(const=[0.0, 0.0]))
    stepper.atol = 1e-6
    Ns = 8
    condition_s = torch.zeros(
        Ns, 0
    )  # one condition row per outer sample (fit_quantity vmaps condition and y together)
    for p in (a, b):
        p.prepare(torch.zeros(1, 0).expand(Ns, -1))
    ys = [torch.zeros(Ns), torch.zeros(Ns)]

    g_minus = [0.7 * torch.ones(Ns), 0.7 * torch.ones(Ns)]
    w = [torch.ones(Ns), torch.ones(Ns)]

    # noise-free species (std=0) whose fit ALREADY matches the target -> residual 0 -> reads 0 (no block)
    g_matched = [0.7 + 3.0 * torch.ones(Ns), 0.7 + torch.zeros(Ns)]
    stds = [torch.ones(Ns), torch.zeros(Ns)]
    chi, _sval, _fres, _err, (by, _by_fres) = stepper._residual_metrics(
        condition_s, ys, g_matched, g_minus, stds, w
    )
    assert by[1] == 0.0  # converged warm start: does not block the joint accept
    assert by[0] > 0.0
    assert chi == max(by)  # worst-species

    # SAME noise-free species with an UNSOLVED target (residual = 0.35 >> sc) -> must read >> chi2_acc so
    # the step keeps solving to the SOLVER floor instead of accepting a frozen moment at the rtol scale.
    g_unsolved = [0.7 * torch.ones(Ns), (0.7 + 0.35) * torch.ones(Ns)]
    _chi2, _sval2, fres2, _err2, (by2, by_fres2) = stepper._residual_metrics(
        condition_s, ys, g_unsolved, g_minus, stds, w
    )
    sc = stepper.noisefree_atol + stepper.noisefree_rtol * (
        0.7 + 0.35
    )  # tight: solver floor, not rtol
    assert by2[1] == pytest.approx((0.35 / sc) ** 2, rel=1e-9)
    assert by2[1] > stepper.chi2_acc  # not at the floor -> the mc-floor exit will NOT accept yet

    # ... while `fres` scores the SAME residual against the local-error band (atol + rtol|g_minus| +
    # c_mc*std), which is the tolerance the step is actually held to -- decades looser.
    sc_f = stepper.atol + stepper.rtol * 0.7  # std == 0 for the noise-free species
    assert by_fres2[1] == pytest.approx((0.35 / sc_f) ** 2, rel=1e-9)
    assert fres2 == max(by_fres2)


def test_snr_by_species_is_per_species():
    """The per-species SNR diagnostic (|C/H|/std) resolves each species independently -- one
    well-resolved species does not lift a co-marched sub-resolution species' reported value; the
    recorded curve keeps both so the least-resolved species is visible."""
    torch.set_default_dtype(torch.float64)
    stepper = _stepper([ConstParticle(0.7), ConstParticle(0.7)], MockBath(const=[0.0, 0.0]))
    N = 64
    loud = Step(step_term=5.0 * torch.ones(N), std=torch.ones(N), c_over_h=torch.zeros(N))
    quiet = Step(step_term=0.01 * torch.ones(N), std=torch.ones(N), c_over_h=torch.zeros(N))
    by = stepper._snr_by_species([loud, quiet])
    assert by[0] == pytest.approx(5.0, rel=1e-9)  # loud species
    assert min(by) < 0.1  # driven by the quiet species


def test_low_ess_warns_once_with_tail_k(caplog):
    """When the fit-weight ESS collapses far below the outer batch, the stepper logs an advisory to
    widen the proposal tail (NOT to raise batchsize, which backfires at tail_k>=1), reports the worst
    tail_k alongside -- rate-limited to one per march, and silent when the ESS is healthy."""
    import logging

    toy = ConstParticle(1.0)
    s = _stepper(toy, MockBath(const=1.0), scheme=ImplicitEuler(), batchsize=100)

    with caplog.at_level(logging.WARNING, logger="beans.ode.stepper"):
        s._warn_low_ess([3.0, 80.0], [1.4, float("nan")])  # min 3 << 0.1*100 -> warns
        s._warn_low_ess([1.0], [0.2])  # already warned this march -> silent (rate-limited)
    warnings = [r for r in caplog.records if "ESS" in r.message]
    assert len(warnings) == 1
    assert "tail coverage" in warnings[0].message
    assert "tail_k=1.40" in warnings[0].message  # nan skipped, worst finite k reported
    assert "Raise training.batchsize" not in warnings[0].message

    caplog.clear()
    s2 = _stepper(toy, MockBath(const=1.0), scheme=ImplicitEuler(), batchsize=100)
    with caplog.at_level(logging.WARNING, logger="beans.ode.stepper"):
        s2._warn_low_ess([50.0, 90.0], [0.1, 0.1])  # all >= 0.1*100 -> healthy, no warning
    assert not [r for r in caplog.records if "ESS" in r.message]

    caplog.clear()
    s3 = _stepper(toy, MockBath(const=1.0), scheme=ImplicitEuler(), batchsize=100)
    with caplog.at_level(logging.WARNING, logger="beans.ode.stepper"):
        s3._warn_low_ess([3.0], [float("nan")])  # no fittable tail -> still warns, k=nan
    assert "tail_k=nan" in [r for r in caplog.records if "ESS" in r.message][0].message


def test_both_pins_land_on_the_two_raw_unbiased_target_sums():
    """What the pin pair actually imposes, stated in the targets' own units.

    r_n = (n_t - n)/n_t and r_E = (ebar_t*n - e)/e_t with e_t = n_t*ebar_t, so r_E = n/n_t - e/e_t
    and driving both to zero gives n = sum(t/q) and e = sum(E t/q) -- two PLAIN IS SUMS, each
    unbiased, with no self-normalized ratio anywhere in the pinned pair. The intensive <E> is a
    basis label, not the estimand, which is why a jackknife debias of ebar_t has nothing to correct:
    it would be undone by the n_t it is multiplied back by, and would move the pinned energy off the
    unbiased sum by exactly that correction."""
    torch.set_default_dtype(torch.float64)
    Ns = 64
    y = torch.linspace(0.05, 6.0, Ns)
    p, rs = _eta_particle(Ns=Ns)
    q = p.outer_log_prob(y).reshape(-1).exp().detach()
    E = p.get_energy(y).reshape(-1).detach()
    target = 1.03 * p.fit_quantity(rs, y).reshape(-1).detach() * (1.0 + 0.02 * torch.tanh(E - 1.0))

    s = _stepper(p, MockBath(const=0.0), pins=dict(number=True, energy=True))
    _run_pin_solve(s, rs, [y], [target])

    n_raw = float((target / q).sum())  # the two raw target sums, formed independently here
    e_raw = float((E * target / q).sum())
    g = p.fit_quantity(rs, y).reshape(-1).detach()
    assert float((g / q).sum()) == pytest.approx(n_raw, rel=1e-9)
    assert float((E * g / q).sum()) == pytest.approx(e_raw, rel=1e-9)
