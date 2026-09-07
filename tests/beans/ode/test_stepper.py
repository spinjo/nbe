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

from .conftest import ConstBath, ConstParticle, LinearBath, iterate, make_stepper


def _residuals(g_targets, g_minuses, err_stds, weights, gs, errs=None):
    return iterate(
        g_targets=g_targets,
        g_minuses=g_minuses,
        errs=errs if errs is not None else [None] * len(gs),
        err_stds=err_stds,
        weights=weights,
        gs=gs,
    )


def test_stepper_integrates_constant_ode():
    torch.manual_seed(0)
    g0, c, dlogx, N, Ns = 0.5, 2.0, 0.1, 5, 8

    toy = ConstParticle(g0)
    stepper = make_stepper(toy, ConstBath(const=c), batchsize=Ns)
    traj = ParameterTrajectory(toy, [toy])
    ctrl = FixedStep(dlogx)

    logx = 0.0
    toy.set_logx(logx)
    toy.prepare(torch.zeros(1, 0).expand(Ns, -1))
    traj.snapshot(logx)

    for _ in range(N):
        logx_new = logx + ctrl.next_dlogx(None, logx)
        res = stepper.run_step(logx, logx_new)
        assert res["converged"] and res["flag"] == "healthy"

        # one record per Picard iteration; val == min redchi2 (monotone descent)
        redchi2 = stepper.tel._open_picard.get("redchi2", [])
        fres = stepper.tel._open_picard.get("fres", [])
        assert len(redchi2) == res["iters"] and len(fres) == res["iters"]
        assert all(math.isfinite(v) for v in redchi2)
        assert all(math.isfinite(v) for v in fres)
        assert min(redchi2) == pytest.approx(redchi2[-1], abs=1e-9)

        traj.snapshot(logx_new)
        logx = logx_new

    # exact (implicit) Euler integration of dg/dlogx = const: theta = g0 + N*dlogx*c
    assert toy.theta.item() == pytest.approx(g0 + N * dlogx * c, abs=1e-6)
    for k, lxi in enumerate(traj.logxs):
        assert traj._snaps[lxi]["theta"].item() == pytest.approx(g0 + k * dlogx * c, abs=1e-6)


def test_sigma_rel_and_wall_meters_recorded():
    """The cross-run meters land in the committed slot: per-species sigma_rel =
    sum(std/q)/sum(|s|/q) (the outer q cancels for a constant term) and the wall split."""
    torch.manual_seed(0)
    toy = ConstParticle(0.5)
    stepper = make_stepper(toy, ConstBath(const=2.0, std=1.0), batchsize=8)
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))
    res = stepper.run_step(0.0, 0.1)
    assert res["converged"]
    sig = stepper.tel._open_species.get("sigma_rel")
    assert len(sig) == 1 and sig[0] == pytest.approx(0.5, rel=1e-9)
    assert stepper.tel._open_step.get("wall_coll") >= 0.0
    assert stepper.tel._open_step.get("wall_train") is None  # wall_train only under a madnis bath


def test_stepper_g_measure_dispatch():
    """_draw_outer / _gn_inputs always call sample_outer/outer_log_prob, which resolve the tilt from
    the particle's own g_power -- p=0 falling back to sample/get_log_prob internally."""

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
    """Two species integrate independently via the positional batch<->particle map."""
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
        logx_new = logx + ctrl.next_dlogx(None, logx)
        res = stepper.run_step(logx, logx_new)
        assert res["converged"]
        logx = logx_new

    assert toyA.theta.item() == pytest.approx(g0A + N * dlogx * cA, abs=1e-6)
    assert toyB.theta.item() == pytest.approx(g0B + N * dlogx * cB, abs=1e-6)


def test_stepper_integrates_noise_free_species():
    """A noise-free species (std=0) must be driven each step to the solver floor, not frozen at the
    rtol scale, whose one-signed per-step residual would accumulate over the march."""
    torch.manual_seed(0)
    g0, c, dlogx, N, Ns = 0.5, 2.0, 0.1, 5, 8
    toy = ConstParticle(g0)
    stepper = make_stepper(toy, ConstBath(const=c, std=0.0), batchsize=Ns)
    logx = 0.0
    toy.set_logx(logx)
    toy.prepare(torch.zeros(1, 0).expand(Ns, -1))
    for _ in range(N):
        res = stepper.run_step(logx, logx + dlogx)
        assert res["converged"]
        logx += dlogx
    assert toy.theta.item() != pytest.approx(g0, abs=1e-3)  # not frozen
    assert toy.theta.item() == pytest.approx(g0 + N * dlogx * c, abs=1e-9)  # solver-floor accurate


def test_noop_leaves_theta_unmoved():
    """Zero drift -> the warm start already sits at the target -> accept without moving theta. A
    pin-capable species does still solve its moments (see test_noop_exit_runs_the_pin_channel)."""
    torch.manual_seed(0)
    toy = ConstParticle(0.7)
    stepper = make_stepper(toy, ConstBath(const=0.0))
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))

    res = stepper.run_step(0.0, 0.1)
    assert res["flag"] == "noop" and res["converged"]
    assert res["iters"] == 1  # accepted on the first iterate, no descent step
    assert toy.theta.item() == pytest.approx(0.7, abs=1e-12)


def test_cfl_guard_rejects_implausible_moment_jump():
    """A committed step whose g moves implausibly far is a huge Fisher-Rao length, which cfl_guard
    rejects as the blow-up backstop; with the guard off the noisy mc-floor accepts it."""
    torch.manual_seed(0)
    toy = ConstParticle(0.5)
    # target = 0.5 + 0.1*100 = 10.5 -> a ~21x moment jump
    stepper = make_stepper(toy, ConstBath(const=100.0, std=1e-6), batchsize=8, cfl_guard=1e-3)
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))

    res = stepper.run_step(0.0, 0.1)
    assert not res["converged"] and res["reason"] == "cfl"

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
    # 2-deep solution-history carry: inert for ImplicitEuler, first slot only for BDF2, both for CN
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
    """Global-error Richardson check on g'=lambda*g: implicit Euler ~ O(h), CN ~ O(h^2)."""
    torch.manual_seed(0)
    lam, T = 0.5, 0.4
    exact = math.exp(lam * T)

    def err(scheme, h):
        return abs(_integrate_linear(scheme, lam, h, round(T / h)) - exact)

    eE1, eE2 = err(ImplicitEuler(), 0.1), err(ImplicitEuler(), 0.05)
    eC1, eC2 = err(CrankNicolson(), 0.1), err(CrankNicolson(), 0.05)

    assert 1.7 < eE1 / eE2 < 2.4  # 1st order: error halves
    assert 3.3 < eC1 / eC2 < 4.7  # 2nd order: error quarters
    assert eC1 < eE1


def test_bdf2_is_second_order():
    """The same Richardson check for BDF2, one Euler self-start step aside."""
    torch.manual_seed(0)
    lam, T = 0.5, 0.4
    exact = math.exp(lam * T)

    def err(scheme, h):
        return abs(_integrate_linear(scheme, lam, h, round(T / h)) - exact)

    eB1, eB2 = err(BDF2(), 0.1), err(BDF2(), 0.05)
    assert 3.3 < eB1 / eB2 < 4.7  # 2nd order: error quarters
    assert eB1 < err(ImplicitEuler(), 0.1)


def test_bdf2_solution_carry_and_embedded_error():
    """BDF2 carries a solution every step, self-starts as Euler, then exposes a finite err."""
    torch.manual_seed(0)
    toy = ConstParticle(1.0)
    stepper = make_stepper(toy, LinearBath(toy, lam=0.5), scheme=BDF2())
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))

    r1 = stepper.run_step(0.0, 0.1)
    assert r1["converged"] and r1["err"] is None
    assert r1["solution_carry"] is not None and len(r1["solution_carry"]) == 1
    r2 = stepper.run_step(0.1, 0.2, old_solutions=[r1["solution_carry"]], dlogx_prevs=[0.1])
    assert r2["converged"] and r2["err"] is not None and math.isfinite(r2["err"])


def test_crank_nicolson_self_start_chain_reaches_full_history():
    """CN's three rungs (Euler -> BDF2 -> full 3-snapshot CN) all converge in sequence."""
    torch.manual_seed(0)
    toy = ConstParticle(1.0)
    stepper = make_stepper(toy, LinearBath(toy, lam=0.5), scheme=CrankNicolson())
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))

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
    assert r3["converged"] and r3["err"] is not None and math.isfinite(r3["err"])


class _WeightP:  # minimal particle double exposing q = exp(log_prob) and g = fit_quantity
    g_measure, g_power = "eta", 0  # p=0: the outer surface IS get_log_prob (the only one here)

    def __init__(self, q, g):
        self._logq, self._g = q.log(), g

    def get_log_prob(self, y):
        return self._logq

    def outer_log_prob(self, y):
        return self.get_log_prob(y)

    def fit_quantity(self, condition, y):
        return self._g


def test_weights_are_pure_fisher():
    """GN weights are exactly 1/(q*g), eps-clamped only, so a dominating draw keeps its full
    share."""
    stepper = make_stepper(ConstParticle(0.5), ConstBath(const=1.0))
    q = torch.ones(6)
    g = torch.tensor([0.1, 0.2, 0.5, 1.0, 2.0, 5.0])
    w = stepper._gn_inputs(_WeightP(q, g), None, None)[0]
    assert torch.allclose(w, 1.0 / (q * g))

    gh = torch.full((200,), 1.0)
    gh[0] = 1e-6
    wh = stepper._gn_inputs(_WeightP(torch.ones(200), gh), None, None)[0]
    assert float((wh / wh.sum()).max()) > 0.9  # no cap


def test_embedded_error_combines_species_by_max_not_pooled():
    """The WRMS local-error norm combines species by max: a small heterogeneous block must not be
    diluted by 1/sqrt(N) behind many well-fit samples."""
    stepper = make_stepper([ConstParticle(0.5), ConstParticle(0.5)], ConstBath(const=[0.0, 0.0]))
    en = stepper.error_norm
    en.atol, en.rtol, en.c_mc = 0.0, 0.0, 1.0  # sc = std -> err = rms(e/std)
    N_big, N_small = 400, 1
    err_big = torch.ones(N_big)  # many samples at the noise scale -> WRMS = 1
    std_big = torch.ones(N_big)
    g_big = torch.ones(N_big)
    err_small = 10.0 * torch.ones(N_small)  # a single badly-resolved sample, e/std = 10
    std_small = torch.ones(N_small)
    g_small = torch.ones(N_small)
    gs = [g_big, g_small]  # residual 0: only the embedded-error term is under test
    _chi, _sval, _fres, norm = stepper._residual_metrics(
        _residuals(gs, gs, [std_big, std_small], gs, gs, errs=[err_big, err_small])
    )
    assert norm == pytest.approx(10.0, rel=1e-9)  # max(1.0, 10.0), the least-converged species
    pooled = math.sqrt((N_big * 1.0 + N_small * 100.0) / (N_big + N_small))
    assert pooled < 1.2 and norm > 8 * pooled  # the max exposes what the pooled norm hides


def test_reduced_chi2_worst_species_and_noisefree_residual():
    """The joint reduced chi^2 is the max over species. A noise-free species has no MC floor, so it
    is judged by the fit residual against noisefree_atol + noisefree_rtol|g|."""
    torch.manual_seed(0)
    a, b = ConstParticle(0.7), ConstParticle(0.7)
    stepper = make_stepper([a, b], ConstBath(const=[0.0, 0.0]))
    stepper.error_norm.atol = 1e-6
    Ns = 8
    condition_s = torch.zeros(Ns, 0)  # one row per outer sample: fit_quantity vmaps them together
    for p in (a, b):
        p.prepare(torch.zeros(1, 0).expand(Ns, -1))
    ys = [torch.zeros(Ns), torch.zeros(Ns)]

    g_minus = [0.7 * torch.ones(Ns), 0.7 * torch.ones(Ns)]
    w = [torch.ones(Ns), torch.ones(Ns)]
    p_hats = [p.fit_quantity(condition_s, ys[j]).reshape(-1) for j, p in enumerate((a, b))]

    # noise-free species whose fit already matches the target -> residual 0 -> does not block
    g_matched = [0.7 + 3.0 * torch.ones(Ns), 0.7 + torch.zeros(Ns)]
    stds = [torch.ones(Ns), torch.zeros(Ns)]
    chi, _sval, _fres, _err = stepper._residual_metrics(
        _residuals(g_matched, g_minus, stds, w, p_hats)
    )
    assert chi == pytest.approx(9.0 / stepper._CHI2_1_MEDIAN, rel=1e-9)  # the noisy species alone
    both_matched = [0.7 * torch.ones(Ns), 0.7 * torch.ones(Ns)]
    assert stepper._residual_metrics(_residuals(both_matched, g_minus, stds, w, p_hats))[0] == 0.0

    # the same noise-free species with an unsolved target must read >> chi2_acc, so the step keeps
    # solving to the solver floor instead of accepting a frozen moment at the rtol scale
    g_unsolved = [0.7 * torch.ones(Ns), (0.7 + 0.35) * torch.ones(Ns)]
    chi2, _sval2, fres2, _err2 = stepper._residual_metrics(
        _residuals(g_unsolved, g_minus, stds, w, p_hats)
    )
    sc = stepper.error_norm.noisefree_atol + stepper.error_norm.noisefree_rtol * (0.7 + 0.35)
    assert chi2 == pytest.approx((0.35 / sc) ** 2, rel=1e-9)
    assert chi2 > stepper.picard.chi2_acc

    # fres scores the same residual against the local-error band, which is decades looser
    sc_f = stepper.error_norm.atol + stepper.error_norm.rtol * 0.7  # std == 0 here
    assert fres2 == pytest.approx((0.35 / sc_f) ** 2, rel=1e-9)

    # the per-species vectors reach telemetry before the maxima collapse them
    tel = stepper.tel
    assert tel._open_species["res_redchi2"] == pytest.approx([0.0, (0.35 / sc) ** 2], rel=1e-9)
    assert tel._open_species["res_fres"][1] == pytest.approx((0.35 / sc_f) ** 2, rel=1e-9)
    assert tel._open_species["res_err"] is None  # no embedded estimate was supplied
    # sval is unnormalised and in each species' own units, so record whose it is
    assert tel._open_step["sval_owner"] == max(
        range(2), key=tel._open_species["res_sval"].__getitem__
    )


def test_has_accept_sees_every_opt_in_exit():
    """Every exit is opt-in, so disarming the last leaves a config that can never march.
    build_stepper is what refuses it; the dataclass stays constructible for run_step's tests."""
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
    """`dof` is folded to the minimum over species, which reports the smallest model and never the
    one whose conditioning rcond and diag_shift actually act on."""
    torch.manual_seed(0)
    particles = [ConstParticle(0.5), ConstParticle(1.5)]
    stepper = make_stepper(particles, ConstBath(const=[2.0, -1.5]), batchsize=8)
    for p in particles:
        p.set_logx(0.0)
        p.prepare(torch.zeros(1, 0).expand(8, -1))
    stepper.run_step(0.0, 0.1)

    per_species = stepper.tel._open_species["solver_dof"]
    assert len(per_species) == len(particles)
    assert all(v is not None for v in per_species)
    solved = [v for v in stepper.tel._open_picard["dof"] if v is not None]  # the exit has no solve
    assert solved[-1] == pytest.approx(min(per_species))  # the fold is exactly the worst of them
    assert len(stepper.tel._open_species["solver_rank"]) == len(particles)
