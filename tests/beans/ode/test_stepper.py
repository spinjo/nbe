"""ODEStepper: analytic ODE integration, the g-measure dispatch, CN/BDF2 order, and the
per-species embedded-error and reduced-chi2 reductions."""

import math

import pytest
import torch

from beans.ode import (
    BDF2,
    CrankNicolson,
    FixedStep,
    ImplicitEuler,
    ParameterTrajectory,
    PicardConfig,
)
from beans.particle import G_MEASURE_POWERS

from ...conftest import direct_particle
from .conftest import ConstBath, ConstParticle, LinearBath, make_stepper


def test_stepper_integrates_constant_ode():
    torch.manual_seed(0)
    g0, c, dlogx, N, Ns = 0.5, 2.0, 0.1, 5, 8

    toy = ConstParticle(g0)
    stepper = make_stepper(toy, ConstBath(const=c), batchsize=Ns)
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
        redchi2 = stepper.tel._spic.get("redchi2", [])
        fres = stepper.tel._spic.get("fres", [])
        assert len(redchi2) == res["iters"] and len(fres) == res["iters"]
        assert all(math.isfinite(v) for v in redchi2)
        assert all(math.isfinite(v) for v in fres)
        # line_search exposes no metric_norm_sq -> the trust-region conditioning curve stays None
        assert all(v is None for v in stepper.tel._spic.get("tr_norm", []))
        assert min(redchi2) == pytest.approx(redchi2[-1], abs=1e-9)

        traj.snapshot(logx_new)
        logx = logx_new

    # exact (implicit) Euler integration of dg/dlogx = const: theta = g0 + N*dlogx*c
    assert toy.theta.item() == pytest.approx(g0 + N * dlogx * c, abs=1e-6)
    for k, lxi in enumerate(traj.logxs):
        assert traj._snaps[lxi]["theta"].item() == pytest.approx(g0 + k * dlogx * c, abs=1e-6)


def test_sigma_rel_and_wall_meters_recorded():
    """The cross-run meters land in the committed slot: per-species sigma_rel (IS-integrated
    relative MC sigma = sum(std/q)/sum(|s|/q); the outer q cancels for a constant term, so the mock's
    std/|const| is exact) and the per-attempt wall split (wall_train only under a madnis bath)."""
    torch.manual_seed(0)
    toy = ConstParticle(0.5)
    stepper = make_stepper(toy, ConstBath(const=2.0, std=1.0), batchsize=8)
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))
    res = stepper.run_step(0.0, 0.1)
    assert res["converged"]
    sig = stepper.tel._sspec.get("sigma_rel")
    assert len(sig) == 1 and sig[0] == pytest.approx(0.5, rel=1e-9)
    assert stepper.tel._sstep.get("wall_coll") >= 0.0
    assert stepper.tel._sstep.get("wall_train") is None


def test_stepper_number_measure_routes_and_integrates():
    """g_measure="number" routes draws through sample_outer + outer_log_prob. With a flat-E toy the
    tilt is the identity, so the integration result must match the eta measure (sample/get_log_prob)
    exactly."""
    torch.manual_seed(0)
    g0, c, dlogx, N, Ns = 0.5, 2.0, 0.1, 5, 8

    toy = ConstParticle(g0)
    toy.g_measure, toy.g_power = "number", 1  # tilted outer surface (sample_outer/outer_log_prob)
    stepper = make_stepper(toy, ConstBath(const=c), batchsize=Ns)
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(Ns, -1))

    logx = 0.0
    for _ in range(N):
        res = stepper.run_step(logx, logx + dlogx)
        assert res["converged"] and res["flag"] == "healthy"
        logx += dlogx
    assert toy.theta.item() == pytest.approx(g0 + N * dlogx * c, abs=1e-6)


def test_stepper_g_measure_dispatch():
    """_draw_outer / _gn_inputs always call sample_outer/outer_log_prob, which resolve the
    tilt from the particle's OWN g_power -- p=0 falling back to sample/get_log_prob internally.
    Every particle declares g_measure, so all three values must route."""

    class _RoutingSpy:  # not a real particle; only the outer draw/density surface is exercised
        def fit_quantity(self, condition, y):
            return torch.ones_like(y)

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
    stepper = make_stepper(ConstParticle(0.5), ConstBath(const=0.0))
    cases = [("eta", 2.0, 3.0), ("number", 6.0, 9.0), ("energy", 7.0, 10.0)]
    for measure, draw_val, dens_logval in cases:
        spy.g_power = G_MEASURE_POWERS[measure]  # the particle's own measure selects the surface
        assert torch.all(stepper._draw_outer(spy, 4) == draw_val)
        q = stepper._gn_inputs(spy, None, y)[2]
        torch.testing.assert_close(q, torch.full((4,), math.exp(dens_logval)))


def test_stepper_two_species_independent():
    """Two species integrate independently to g0_k + N*dlogx*c_k via the positional batch<->particle map."""
    torch.manual_seed(0)
    (g0A, g0B), (cA, cB), dlogx, N, Ns = (0.5, 1.5), (2.0, -1.5), 0.1, 4, 8

    toyA, toyB = ConstParticle(g0A), ConstParticle(g0B)
    particles = [toyA, toyB]
    stepper = make_stepper(particles, ConstBath(const=[cA, cB]), batchsize=Ns)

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
    torch.manual_seed(0)
    g0, c, dlogx, N, Ns = 0.5, 2.0, 0.1, 5, 8
    toy = ConstParticle(g0)
    stepper = make_stepper(toy, ConstBath(const=c, std=0.0), batchsize=Ns)  # std=0 -> noise-free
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
    torch.manual_seed(0)
    toy = ConstParticle(0.7)
    stepper = make_stepper(toy, ConstBath(const=0.0))
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))

    res = stepper.run_step(0.0, 0.1)
    assert res["flag"] == "noop" and res["converged"]
    assert res["iters"] == 1  # accepted on the first iterate, no descent step
    assert toy.theta.item() == pytest.approx(0.7, abs=1e-12)


def test_zero_drift_both_species_is_immediate_noop():
    """When every species sits at its target (zero drift), the warm start is already at the fixed
    point: iteration-0 mc-floor accept (flag 'noop'), nothing solved, both thetas untouched."""
    torch.manual_seed(0)
    toyA, toyB = ConstParticle(0.7), ConstParticle(1.5)
    particles = [toyA, toyB]
    stepper = make_stepper(particles, ConstBath(const=[0.0, 0.0]), batchsize=8)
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
    torch.manual_seed(0)
    toy = ConstParticle(0.5)
    # target = g0 + dlogx*const = 0.5 + 0.1*100 = 10.5 -> a ~21x moment jump: a large Fisher-Rao move
    stepper = make_stepper(toy, ConstBath(const=100.0, std=1e-6), batchsize=8, cfl_guard=1e-3)
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))

    res = stepper.run_step(0.0, 0.1)
    assert not res["converged"] and res["reason"] == "cfl"

    # control: same jump with the guard off -> no backstop, accepted.
    torch.manual_seed(0)
    toy2 = ConstParticle(0.5)
    stepper2 = make_stepper(toy2, ConstBath(const=100.0, std=1e-6), batchsize=8, cfl_guard=None)
    toy2.set_logx(0.0)
    toy2.prepare(torch.zeros(1, 0).expand(8, -1))
    res2 = stepper2.run_step(0.0, 0.1)
    assert res2["converged"] and res2["flag"] in ("healthy", "noop")


def _integrate_linear(scheme, lam, h, n_steps, g0=1.0, Ns=8):
    toy = ConstParticle(g0)
    stepper = make_stepper(
        toy, LinearBath(toy, lam), scheme=scheme, batchsize=Ns, picard=dict(max_iters=80)
    )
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
    torch.manual_seed(0)
    toy = ConstParticle(1.0)
    stepper = make_stepper(toy, LinearBath(toy, lam=0.5), scheme=BDF2())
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
    torch.manual_seed(0)
    toy = ConstParticle(1.0)
    stepper = make_stepper(toy, LinearBath(toy, lam=0.5), scheme=CrankNicolson())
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
    stepper = make_stepper(ConstParticle(0.5), ConstBath(const=1.0))
    q = torch.ones(6)
    g = torch.tensor([0.1, 0.2, 0.5, 1.0, 2.0, 5.0])
    w = stepper._gn_inputs(_WeightP(q, g), None, None)[0]
    assert torch.allclose(w, 1.0 / (q * g))

    gh = torch.full((200,), 1.0)
    gh[0] = 1e-6
    wh = stepper._gn_inputs(_WeightP(torch.ones(200), gh), None, None)[0]
    assert float((wh / wh.sum()).max()) > 0.9  # the dominator keeps its full share (no cap)


def test_natgrad_constants_batched():
    """LearnedParticle.fit_quantity works at B=Ns and at B=1."""
    torch.manual_seed(0)
    Ns = 8
    p = direct_particle(mass=2.0, n_dist=5)
    y = torch.linspace(0.2, 2.0, Ns)
    condition_s = torch.zeros(Ns, 0)

    p.prepare(condition_s)  # B=Ns
    g = p.fit_quantity(condition_s, y)
    assert g.shape == (Ns,) and torch.isfinite(g).all()

    p.prepare(torch.zeros(1, 0))  # B=1
    g1 = p.fit_quantity(condition_s, y)
    assert g1.shape == (Ns,) and torch.isfinite(g1).all()


def test_embedded_error_combines_species_by_max_not_pooled():
    """The WRMS local-error norm combines species by MAX, not by a pooled RMS over all samples. A
    small heterogeneous block (e.g. a 1-DOF sector) must not be diluted by 1/sqrt(N) behind many
    well-fit samples -- the controller tracks whichever species is least converged."""
    stepper = make_stepper([ConstParticle(0.5), ConstParticle(0.5)], ConstBath(const=[0.0, 0.0]))
    en = stepper.error_norm
    en.atol, en.rtol, en.c_mc = 0.0, 0.0, 1.0  # sc = std -> err = rms(e/std)
    N_big, N_small = 400, 1
    # neutrino-like block: many samples, all at the noise scale (per-sample e/std = 1) -> WRMS = 1.
    err_big = torch.ones(N_big)
    std_big = torch.ones(N_big)
    g_big = torch.ones(N_big)
    # EM-like block: a single badly-resolved sample, e/std = 10.
    err_small = 10.0 * torch.ones(N_small)
    std_small = torch.ones(N_small)
    g_small = torch.ones(N_small)
    gs = [g_big, g_small]  # residual 0: only the embedded-error term is under test
    _chi, _sval, _fres, norm = stepper._residual_metrics(
        gs, gs, [std_big, std_small], gs, gs, errs=[err_big, err_small]
    )
    assert norm == pytest.approx(10.0, rel=1e-9)  # max(1.0, 10.0), the least-converged species
    # a pooled RMS over the concatenation would bury the lone bad sample: sqrt((400*1 + 100)/401) ~ 1.12
    pooled = math.sqrt((N_big * 1.0 + N_small * 100.0) / (N_big + N_small))
    assert pooled < 1.2 and norm > 8 * pooled  # the max exposes what the pooled norm hides


def test_reduced_chi2_worst_species_and_noisefree_residual():
    """Worst-species mc-floor exit: the joint reduced chi^2 is the MAX over species. A noise-free
    species (std ~ 0) has no MC floor to divide by, so its convergence is judged by the FIT RESIDUAL
    vs sc = noisefree_atol + noisefree_rtol|g|: ~0 when the fit already matches the target (does not
    block), but LARGE for an unsolved warm start (must NOT read as converged)."""
    torch.manual_seed(0)
    a, b = ConstParticle(0.7), ConstParticle(0.7)
    stepper = make_stepper([a, b], ConstBath(const=[0.0, 0.0]))
    stepper.error_norm.atol = 1e-6
    Ns = 8
    condition_s = torch.zeros(
        Ns, 0
    )  # one condition row per outer sample (fit_quantity vmaps condition and y together)
    for p in (a, b):
        p.prepare(torch.zeros(1, 0).expand(Ns, -1))
    ys = [torch.zeros(Ns), torch.zeros(Ns)]

    g_minus = [0.7 * torch.ones(Ns), 0.7 * torch.ones(Ns)]
    w = [torch.ones(Ns), torch.ones(Ns)]
    p_hats = [p.fit_quantity(condition_s, ys[j]).reshape(-1) for j, p in enumerate((a, b))]

    # noise-free species (std=0) whose fit ALREADY matches the target -> residual 0 -> reads 0 (no block)
    g_matched = [0.7 + 3.0 * torch.ones(Ns), 0.7 + torch.zeros(Ns)]
    stds = [torch.ones(Ns), torch.zeros(Ns)]
    chi, _sval, _fres, _err = stepper._residual_metrics(g_matched, g_minus, stds, w, p_hats)
    # the max is the noisy species' z^2 alone, so the matched noise-free one read 0
    assert chi == pytest.approx(9.0 / stepper._CHI2_1_MEDIAN, rel=1e-9)
    both_matched = [0.7 * torch.ones(Ns), 0.7 * torch.ones(Ns)]
    assert stepper._residual_metrics(both_matched, g_minus, stds, w, p_hats)[0] == 0.0

    # SAME noise-free species with an UNSOLVED target (residual = 0.35 >> sc) -> must read >> chi2_acc so
    # the step keeps solving to the SOLVER floor instead of accepting a frozen moment at the rtol scale.
    # Species 0 is matched here, so the worst-species max IS the noise-free species' own score.
    g_unsolved = [0.7 * torch.ones(Ns), (0.7 + 0.35) * torch.ones(Ns)]
    chi2, _sval2, fres2, _err2 = stepper._residual_metrics(g_unsolved, g_minus, stds, w, p_hats)
    sc = stepper.error_norm.noisefree_atol + stepper.error_norm.noisefree_rtol * (
        0.7 + 0.35
    )  # tight: solver floor, not rtol
    assert chi2 == pytest.approx((0.35 / sc) ** 2, rel=1e-9)
    assert chi2 > stepper.picard.chi2_acc  # not at the floor -> mc-floor will NOT accept yet

    # ... while `fres` scores the SAME residual against the local-error band (atol + rtol|g_minus| +
    # c_mc*std), which is the tolerance the step is actually held to -- decades looser.
    sc_f = (
        stepper.error_norm.atol + stepper.error_norm.rtol * 0.7
    )  # std == 0 for the noise-free species
    assert fres2 == pytest.approx((0.35 / sc_f) ** 2, rel=1e-9)

    # the four maxima are reductions of per-species vectors, and the vectors go to telemetry
    # before they are collapsed: which species owns the error band is what a regional reading needs
    tel = stepper.tel
    assert tel._sspec["res_redchi2"] == pytest.approx([0.0, (0.35 / sc) ** 2], rel=1e-9)
    assert tel._sspec["res_fres"][1] == pytest.approx((0.35 / sc_f) ** 2, rel=1e-9)
    assert tel._sspec["res_err"] is None  # no embedded estimate was supplied
    # sval is an unnormalised objective in each species' own units, so its argmax is not a ranking --
    # but the plateau/diverged tests compare across the window as if it were, so record the owner
    assert tel._sstep["sval_owner"] == max(range(2), key=tel._sspec["res_sval"].__getitem__)


def test_has_accept_sees_every_opt_in_exit():
    # every exit in _exit_decision is opt-in, so disarming the last leaves a config that can run
    # one step (it caps, unusable) but can never march -- it holds every slot, commits 0 steps and
    # still exits 0 with a full npz holding the untouched initial value. build_stepper is what
    # refuses it; the dataclass stays constructible so run_step can still be unit-tested.
    assert not PicardConfig(chi2_acc=None, eta_plateau=None).has_accept
    assert PicardConfig().has_accept  # the default arms chi2_acc and eta_plateau
    for armed in (
        dict(cap_commits=True),
        dict(inner_tol=0.1),
        dict(res_acc=0.1),
        dict(fixed_iters=5),
        dict(chi2_acc=1.2),
        dict(eta_plateau=0.05),
    ):
        assert PicardConfig(**{"chi2_acc": None, "eta_plateau": None, **armed}).has_accept


def test_solver_conditioning_is_recorded_per_species_not_only_folded():
    """`dof` is folded to the MINIMUM over species, which on a coupled march reports the smallest
    model and never the one whose conditioning is in question.

    On `neff_nomix` that fold pins the curve at the 2-parameter EM particle's dof = 1.0000 at every
    iterate of every arm, while the 150-parameter ansatz -- the thing `rcond` and `diag_shift`
    actually act on -- is invisible. The per-species record is what makes that ladder readable."""
    torch.manual_seed(0)
    particles = [ConstParticle(0.5), ConstParticle(1.5)]
    stepper = make_stepper(particles, ConstBath(const=[2.0, -1.5]), batchsize=8)
    for p in particles:
        p.set_logx(0.0)
        p.prepare(torch.zeros(1, 0).expand(8, -1))
    stepper.run_step(0.0, 0.1)

    per_species = stepper.tel._sspec["solver_dof"]
    assert len(per_species) == len(particles)
    assert all(v is not None for v in per_species)
    # the folded curve is exactly the worst of them, so it carries no information the other way
    solved = [v for v in stepper.tel._spic["dof"] if v is not None]  # the exit iterate has no solve
    assert solved[-1] == pytest.approx(min(per_species))
    assert len(stepper.tel._sspec["solver_rank"]) == len(particles)
