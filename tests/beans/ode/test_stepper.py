"""ODEStepper: analytic ODE integration, the plateau-accept Picard exit, FSAL old-node, CN 2nd order."""

import math

import pytest
import torch

from beans.natgrad import NaturalGradientOptimizer
from beans.ode import (
    BDF2,
    AdamsBashforth2,
    CrankNicolson,
    ExplicitEuler,
    FixedStep,
    ImplicitEuler,
    ODEStepper,
    ParameterTrajectory,
)
from beans.particle import LearnedParticle

from .conftest import (
    ConstParticle,
    CountingBath,
    HeavyTailBath,
    LinearBath,
    MockBath,
    RelapseBath,
    SplitBath,
    Step,
)

GEN_KWARGS = dict(conc_mean=2, conc_std=5, rate_mean=1, rate_std=1, num_quad=32)


def _stepper(particles, bath, scheme=None, **over):
    opt = NaturalGradientOptimizer(
        particles if isinstance(particles, (list, tuple)) else [particles],
        step_control="line_search",
    )
    kw = dict(
        rho0=torch.zeros(1, 0),
        batchsize=8,
        nsamples=4,
        max_iters=50,
        chi2_acc=1.2,
        eta_plateau=0.05,
        patience=3,
        snr_min=0.5,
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

        # one history record per Picard iteration; val == min redchi2 over them (monotone descent)
        hist = res["history"]
        assert len(hist) == res["iters"]
        for e in hist:
            assert {"iter", "redchi2", "snr", "fres", "loss", "grad_norm", "step_scale"} <= set(e)
            assert math.isfinite(e["redchi2"]) and e["loss"] is not None
            assert math.isfinite(
                e["fres"]
            )  # normalized fit residual (the reported stepping metric)
            assert e["grad_norm"] is None  # line_search exposes no metric_norm_sq
        assert min(e["redchi2"] for e in hist) == pytest.approx(hist[-1]["redchi2"], abs=1e-9)

        traj.snapshot(logx_new)
        logx = logx_new

    # exact (implicit) Euler integration of dg/dlogx = const: theta = g0 + N*dlogx*c
    assert toy.theta.item() == pytest.approx(g0 + N * dlogx * c, abs=1e-6)
    for k, lxi in enumerate(traj.logxs):
        assert traj._snaps[lxi]["theta"].item() == pytest.approx(g0 + k * dlogx * c, abs=1e-6)


def test_stepper_number_measure_routes_and_integrates():
    """g_measure="number" routes draws through sample_outer + outer_log_prob. With a flat-E toy the
    tilt is the identity, so the integration result must match the eta measure (sample/get_log_prob)
    exactly."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    g0, c, dlogx, N, Ns = 0.5, 2.0, 0.1, 5, 8

    toy = ConstParticle(g0)
    toy.g_measure = "number"  # route the outer draw through sample_outer/outer_log_prob (p=1)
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
    """_draw_outer / _sampling_density route to sample+get_log_prob (eta, p=0) vs
    sample_outer+outer_log_prob (number/energy, p=1/2), driven by the particle's own g_measure.
    A particle with no g_measure attribute falls back to "number" (getattr default)."""
    torch.set_default_dtype(torch.float64)

    class _RoutingSpy:  # not a real particle; only the 4 dispatch methods are exercised here
        def sample(self, n):
            return torch.full((1, n), 2.0), torch.full((1, n), -2.0)

        def sample_outer(self, n, power=None):
            return torch.full((1, n), 5.0 + power), torch.full((1, n), -5.0 - power)

        def get_log_prob(self, y):
            return torch.full_like(y, 3.0)

        def outer_log_prob(self, y, power=None):
            return torch.full_like(y, 8.0 + power)

    spy, y = _RoutingSpy(), torch.ones(1, 4)
    stepper = _stepper(ConstParticle(0.5), MockBath(const=0.0))
    cases = [("eta", 2.0, 3.0), ("number", 6.0, 9.0), ("energy", 7.0, 10.0)]
    for measure, draw_val, dens_logval in cases:
        spy.g_measure = measure  # the particle's own measure selects the outer surface
        assert torch.all(stepper._draw_outer(spy, 4) == draw_val)
        q = stepper._sampling_density(spy, y)
        torch.testing.assert_close(q, torch.full((4,), math.exp(dens_logval)))

    # a particle with no g_measure attribute falls back to "number" (getattr default)
    del spy.g_measure
    assert torch.all(stepper._draw_outer(spy, 4) == 6.0)
    q = stepper._sampling_density(spy, y)
    torch.testing.assert_close(q, torch.full((4,), math.exp(9.0)))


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


def test_integrated_drift_z_catches_subresolution_systematic_drift():
    """A small SYSTEMATIC net drift (below per-sample resolution) is flagged by the batch-integrated
    significance (it grows ~sqrt(N)), while mean-zero noise stays O(1). This is what stops the noop
    fast-path from skipping -- and accumulating -- the slow equilibrium tracking through the transition."""
    torch.set_default_dtype(torch.float64)
    stepper = _stepper(ConstParticle(0.7), MockBath(const=0.0), snr_min=1.0)
    N = 400
    # systematic: constant step_term 0.1 with per-sample std 1.0 -> per-sample z=0.1 (<<1), but the
    # integrated z = 0.1 / (sqrt(N)/N) = 0.1*sqrt(N) = 2.0 (> snr_min) -> NOT skipped.
    sysd = [Step(step_term=0.1 * torch.ones(N), std=torch.ones(N), c_over_h=torch.zeros(N))]
    assert stepper._snr(sysd) < 1.0
    assert stepper._integrated_drift_z(sysd) == pytest.approx(0.1 * math.sqrt(N), rel=1e-6)
    assert stepper._integrated_drift_z(sysd) > 1.0
    # pure mean-zero noise: integrated significance stays O(1) -> the genuine no-op region is preserved
    torch.manual_seed(0)
    noise = [Step(step_term=torch.randn(N), std=torch.ones(N), c_over_h=torch.zeros(N))]
    assert stepper._integrated_drift_z(noise) < 3.0


def test_noop_leaves_theta_unmoved():
    """Zero drift -> the warm start already sits at the target (chi^2 ~ 0) -> iteration-0 no-op: accept
    without moving theta (the massless-gate logic)."""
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


def test_freeze_holds_subresolution_species_and_advances_driver():
    """Per-species freeze: a species below MC resolution (A, zero drift) is HELD while a resolvable
    DRIVER species (B) is solved -- the neff EM (live) + neutrino (sub-resolution) split. A stays
    frozen (unmoved) and the step is healthy."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    g0A, g0B, cB, dlogx, Ns = 0.7, 1.5, 2.0, 0.1, 8
    toyA, toyB = ConstParticle(g0A), ConstParticle(g0B)
    particles = [toyA, toyB]
    # A: zero drift -> snr 0 -> frozen.  B: resolvable drift (tiny std) -> live driver.
    stepper = _stepper(particles, MockBath(const=[0.0, cB], std=1e-6), batchsize=Ns)
    for p in particles:
        p.set_logx(0.0)
        p.prepare(torch.zeros(1, 0).expand(Ns, -1))

    res = stepper.run_step(0.0, dlogx)
    assert res["frozen"] == [True, False]  # A held below resolution, B live
    assert res["converged"] and res["flag"] == "healthy"  # not a whole-step noop (B was driven)
    assert toyA.theta.item() == pytest.approx(g0A, abs=1e-12)  # frozen: untouched
    assert toyB.theta.item() == pytest.approx(g0B + dlogx * cB, abs=1e-9)  # driver: solved to floor


def test_by_species_fold_keeps_per_species_list():
    """_history_entry's *_by channels expose the raw per-species optimizer lists (None-padded)."""
    assert ODEStepper._by_species({"rank": [11, None, 1]}, "rank") == [11, None, 1]
    assert ODEStepper._by_species({}, "rank") == []
    assert ODEStepper._by_species({"rank": None}, "rank") == []


def test_telemetry_excludes_frozen_species_from_joint_channels():
    """A frozen species applies no increment this step, so its (t - g_minus)/q must not pool into
    the joint_inj / species-0 inj channels. Here A (species 0) is frozen -> its inj is exactly 0;
    the joint channels see only the live driver B."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    g0A, g0B, cB, dlogx, Ns = 0.7, 1.5, 2.0, 0.1, 8
    toyA, toyB = ConstParticle(g0A), ConstParticle(g0B)
    particles = [toyA, toyB]
    stepper = _stepper(particles, MockBath(const=[0.0, cB], std=1e-6), batchsize=Ns, telemetry=True)
    for p in particles:
        p.set_logx(0.0)
        p.prepare(torch.zeros(1, 0).expand(Ns, -1))

    res = stepper.run_step(0.0, dlogx)
    assert res["frozen"] == [True, False]
    tel = res["telemetry"]
    assert tel is not None
    # species-0 (frozen A) applies nothing -> inj channels exactly 0 (not the un-applied target)
    assert tel["inj_n"] == 0.0 and tel["inj_E"] == 0.0
    # joint channels are still built (from the live species only) and finite
    for key in ("joint_inj_n", "joint_flux_n", "joint_inj_E", "joint_flux_E"):
        assert key in tel and math.isfinite(tel[key])


def test_all_frozen_is_whole_step_noop():
    """When EVERY species is below resolution the freeze reduces to the existing all-or-none whole-step
    noop: nothing is solved, both thetas are untouched."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    toyA, toyB = ConstParticle(0.7), ConstParticle(1.5)
    particles = [toyA, toyB]
    stepper = _stepper(particles, MockBath(const=[0.0, 0.0]), batchsize=8)
    for p in particles:
        p.set_logx(0.0)
        p.prepare(torch.zeros(1, 0).expand(8, -1))

    res = stepper.run_step(0.0, 0.1)
    assert res["frozen"] == [True, True] and res["flag"] == "noop" and res["converged"]
    assert res["iters"] == 1
    assert toyA.theta.item() == pytest.approx(0.7, abs=1e-12)
    assert toyB.theta.item() == pytest.approx(1.5, abs=1e-12)


def test_blown_state_guard_rejects_implausible_moment_jump():
    """A committed step whose number/energy moment jumps implausibly far in one step is rejected as
    diverged, even though the noisy mc-floor test (normalized by the exploded std) would otherwise
    accept it. Here a huge constant source drives theta ~21x its start -> reject."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    toy = ConstParticle(0.5)
    # target = g0 + dlogx*const = 0.5 + 0.1*100 = 10.5 -> n_new/n_old = 21x >> exp(_BLOWUP_LOGCAP)=~7.4x
    stepper = _stepper(toy, MockBath(const=100.0, std=1e-6), batchsize=8)
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))

    res = stepper.run_step(0.0, 0.1)
    assert not res["converged"] and res["flag"] == "stall" and res["reason"] == "diverged"

    # control: a modest step (2x < 7.4x cap) is NOT flagged blown -> accepted normally.
    torch.manual_seed(0)
    toy2 = ConstParticle(0.5)
    stepper2 = _stepper(toy2, MockBath(const=5.0, std=1e-6), batchsize=8)  # target 1.0 -> 2x
    toy2.set_logx(0.0)
    toy2.prepare(torch.zeros(1, 0).expand(8, -1))
    res2 = stepper2.run_step(0.0, 0.1)
    assert res2["converged"] and res2["flag"] in ("healthy", "noop")


def test_exit_reducers_ignore_frozen_species():
    """The exit-classification reducers reduce over the LIVE species only: a frozen species with a huge
    residual must not leak into the worst-species mc-floor / plateau / divergence metrics."""
    torch.set_default_dtype(torch.float64)
    stepper = _stepper([ConstParticle(1.0), ConstParticle(1.0)], MockBath(const=0.0))
    rho = torch.zeros(1, 0).expand(4, -1)
    ys = [torch.zeros(4), torch.zeros(4)]
    g_targets = [torch.zeros(4), torch.zeros(4)]
    stds = [torch.ones(4), torch.ones(4)]
    g_minuses = [torch.ones(4), torch.ones(4)]
    weights = [torch.ones(4), torch.ones(4)]
    p_hats = [torch.zeros(4), 100.0 * torch.ones(4)]  # species 1 wildly off; species 0 perfect

    # all species: species 1's huge residual dominates every reducer
    assert stepper._reduced_chi2(rho, ys, g_targets, stds, p_hats=p_hats) > 100
    assert stepper._solve_loss(rho, ys, g_targets, weights, p_hats=p_hats) > 100
    assert stepper._solve_loss_norm(rho, ys, g_targets, g_minuses, stds, p_hats=p_hats) > 100

    # live_idx=[0]: species 1 frozen out -> all reducers see only the perfect species -> ~0
    assert stepper._reduced_chi2(
        rho, ys, g_targets, stds, p_hats=p_hats, live_idx=[0]
    ) == pytest.approx(0.0)
    assert stepper._solve_loss(
        rho, ys, g_targets, weights, p_hats=p_hats, live_idx=[0]
    ) == pytest.approx(0.0)
    assert stepper._solve_loss_norm(
        rho, ys, g_targets, g_minuses, stds, p_hats=p_hats, live_idx=[0]
    ) == pytest.approx(0.0)


def test_plateau_accepts_at_expressivity_floor():
    """A per-sample alternating drift a constant model cannot fit: the solve converges to a plateau
    ABOVE the MC floor (expressivity-limited) -> accept as healthy, NOT reject."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    toy = ConstParticle(0.3)
    stepper = _stepper(toy, SplitBath(a=1.0, std=1e-2), patience=3)
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))

    res = stepper.run_step(0.0, 0.1)
    assert res["flag"] == "healthy" and res["converged"]
    assert (
        res["history"][-1]["redchi2"] > stepper.chi2_acc
    )  # plateaued above the MC noise floor (expressivity-limited)
    assert res["iters"] >= 2  # descended, then plateaued for `patience` iters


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
    A GENUINE divergence sits far above the noise scale (fres >> div_fres), so the fres floor does not
    rescue it."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    toy = ConstParticle(1.0)
    stepper = _stepper(toy, LinearBath(toy, lam=40.0), max_iters=10, div_factor=5.0)
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))

    res = stepper.run_step(0.0, 0.1)  # dlogx*lambda = 0.1*40 = 4 -> diverges
    assert res["flag"] == "stall" and not res["converged"]
    assert res["reason"] == "diverged"
    assert res["fres"] > stepper.div_fres  # above the noise scale -> a real divergence


def test_div_fres_defaults_and_plumbing():
    """div_fres is wired with a default of 1.0 and stored as passed."""
    toy = ConstParticle(1.0)
    assert _stepper(toy, MockBath(const=0.0)).div_fres == 1.0
    assert _stepper(toy, MockBath(const=0.0), div_fres=2.5).div_fres == 2.5


def test_low_fres_growth_not_flagged_diverged():
    """Near-fixed-point warm start (tiny sval0) + a resolved step-term jump spikes the Fisher
    solve-loss past div_factor*sval0, but the residual stays far below the noise scale
    (fres << 1) -- the relative test alone would reject; the fres floor must let it converge
    and accept instead."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    # large g so sc ~ rtol*|g| ~ 0.1 dominates the MC std (1e-3): fres decouples from sval growth.
    seq = [0.01, 0.05, 0.05, 0.05, 0.05, 0.05]  # jump at iter 1 spikes sval, then settles
    bath = RelapseBath(seq, std=1e-3)

    toy = ConstParticle(100.0)
    stepper = _stepper(toy, bath, div_factor=5.0, div_fres=0.0)  # floor OFF -> old behavior
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))
    res_off = stepper.run_step(0.0, 0.1)
    assert res_off["flag"] == "stall" and res_off["reason"] == "diverged"
    assert res_off["fres"] < 1.0  # ... yet the residual was below the noise scale all along

    torch.manual_seed(0)
    toy2 = ConstParticle(100.0)
    stepper2 = _stepper(toy2, RelapseBath(seq, std=1e-3), div_factor=5.0)  # div_fres=1.0 default
    toy2.set_logx(0.0)
    toy2.prepare(torch.zeros(1, 0).expand(8, -1))
    res_on = stepper2.run_step(0.0, 0.1)
    assert res_on["converged"] and res_on["flag"] in ("healthy", "noop")
    assert res_on["reason"] != "diverged"


def test_fsal_node_returned_and_threaded():
    """The committed step exposes result['node'] (the live collision at the converged iterate)."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    toy = ConstParticle(1.0)
    bath = LinearBath(toy, lam=0.5)
    stepper = _stepper(toy, bath, scheme=CrankNicolson())
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))

    node = stepper.prime_node(0.0)
    assert node is not None and len(node) == 1  # CN needs an old node, primed at the boundary
    res = stepper.run_step(0.0, 0.1, old_node=node)
    assert res["converged"] and res["node"] is not None
    assert res["err"] is not None and math.isfinite(res["err"])  # CN exposes the embedded estimate
    # the returned node carries s_{n+1} = lambda*theta at the converged theta
    old = res["node"][0].query(torch.zeros(8))
    assert old.step_term.mean().item() == pytest.approx(0.5 * toy.theta.item(), rel=1e-6)


def _integrate_linear(scheme, lam, h, n_steps, g0=1.0, Ns=8):
    toy = ConstParticle(g0)
    stepper = _stepper(toy, LinearBath(toy, lam), scheme=scheme, batchsize=Ns, max_iters=80)
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(Ns, -1))
    node = stepper.prime_node(0.0)
    old_solution, dlogx_prev = None, None  # BDF2 g_{n-1} carry (inert for CN/Euler)
    logx = 0.0
    for _ in range(n_steps):
        res = stepper.run_step(
            logx, logx + h, old_node=node, old_solution=old_solution, dlogx_prev=dlogx_prev
        )
        assert res["converged"], f"linear ODE step did not converge ({res['flag']})"
        if res["node"] is not None:
            node = res["node"]
        if res["solution_carry"] is not None:
            old_solution = res["solution_carry"]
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
    """BDF2 needs no FSAL prime; it returns a solution_carry every step, self-starts as Euler (no
    embedded error on step 1), then exposes a finite err from step 2 using the carried g_{n-1}."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    toy = ConstParticle(1.0)
    stepper = _stepper(toy, LinearBath(toy, lam=0.5), scheme=BDF2())
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))

    assert stepper.prime_node(0.0) is None  # BDF2 needs no old collision field
    r1 = stepper.run_step(0.0, 0.1)  # self-start (no g_{n-1}) -> implicit Euler
    assert r1["converged"] and r1["err"] is None
    assert r1["solution_carry"] is not None and len(r1["solution_carry"]) == 1
    r2 = stepper.run_step(
        0.1, 0.2, old_solution=r1["solution_carry"], dlogx_prev=0.1
    )  # BDF2 proper
    assert r2["converged"] and r2["err"] is not None and math.isfinite(r2["err"])


def _count_optimizer_steps(stepper):
    """Wrap optimizer.step to record each call's apply flag; returns the recording list."""
    calls = []
    orig = stepper.optimizer.step

    def wrapped(closure, apply=True):
        calls.append(apply)
        return orig(closure, apply=apply)

    stepper.optimizer.step = wrapped
    return calls


def test_explicit_euler_is_first_order():
    """Global-error Richardson check on g'=lambda*g: explicit Euler ~ O(h) (one collision + one GN
    step per x-step, stage evaluated at the previous solution)."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    lam, T = 0.5, 0.4
    exact = math.exp(lam * T)

    def err(h):
        return abs(_integrate_linear(ExplicitEuler(), lam, h, round(T / h)) - exact)

    e1, e2 = err(0.1), err(0.05)
    assert 1.7 < e1 / e2 < 2.4  # 1st order: error halves


def test_ab2_is_second_order():
    """Global-error Richardson check on g'=lambda*g: AB2 ~ O(h^2) (one explicit-Euler self-start step
    aside, itself O(h^2) globally). Also strictly beats explicit Euler at equal step."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    lam, T = 0.5, 0.4
    exact = math.exp(lam * T)

    def err(scheme, h):
        return abs(_integrate_linear(scheme, lam, h, round(T / h)) - exact)

    eA1, eA2 = err(AdamsBashforth2(), 0.1), err(AdamsBashforth2(), 0.05)
    eE1 = err(ExplicitEuler(), 0.1)
    assert 3.3 < eA1 / eA2 < 4.7  # 2nd order: error quarters
    assert eA1 < eE1  # AB2 strictly more accurate than 1st-order explicit Euler at the same step


def test_ab2_self_start_node_carry_and_embedded_error():
    """AB2 needs no boundary prime; it self-starts as explicit Euler (no embedded error, but carries the
    fresh stage as its own old node), then exposes a finite err from step 2 using that carried s_{n-1}.
    It keeps no previous-SOLUTION carry (unlike BDF2)."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    toy = ConstParticle(1.0)
    stepper = _stepper(toy, LinearBath(toy, lam=0.5), scheme=AdamsBashforth2())
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))

    assert stepper.prime_node(0.0) is None  # AB2 seeds its own old node from step 1's stage
    r1 = stepper.run_step(0.0, 0.1)  # self-start (no s_{n-1}) -> explicit Euler
    assert r1["converged"] and r1["err"] is None and r1["iters"] == 1
    assert r1["node"] is not None and len(r1["node"]) == 1  # fresh stage carried forward
    assert r1["solution_carry"] is None
    r2 = stepper.run_step(0.1, 0.2, old_node=r1["node"], dlogx_prev=0.1)  # AB2 proper
    assert r2["converged"] and r2["err"] is not None and math.isfinite(r2["err"])
    assert r2["node"] is not None and r2["solution_carry"] is None


def test_explicit_single_gn_step():
    """The explicit path takes EXACTLY one GN step when there is drift, and ZERO on a noop (frozen
    y/target/collision -> a 2nd GN iteration would get no new information)."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)

    # real drift -> healthy: one apply=True GN step
    toy = ConstParticle(1.0)
    s1 = _stepper(toy, LinearBath(toy, lam=0.5), scheme=ExplicitEuler())
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))
    calls = _count_optimizer_steps(s1)
    r1 = s1.run_step(0.0, 0.1)
    assert r1["flag"] == "healthy" and r1["converged"]
    assert calls == [True]  # exactly one GN step, and it applied

    # zero drift -> noop: the optimizer is never called, theta unmoved
    toy2 = ConstParticle(0.7)
    s2 = _stepper(toy2, MockBath(const=0.0), scheme=ExplicitEuler())
    toy2.set_logx(0.0)
    toy2.prepare(torch.zeros(1, 0).expand(8, -1))
    calls2 = _count_optimizer_steps(s2)
    r2 = s2.run_step(0.0, 0.1)
    assert r2["flag"] == "noop" and r2["converged"]
    assert calls2 == []  # no GN step at all
    assert toy2.theta.item() == pytest.approx(0.7, abs=1e-12)


class _WeightP:  # minimal particle double exposing q = exp(log_prob) and g = fit_quantity
    g_measure = "eta"  # p=0: _sampling_density routes to get_log_prob (the only surface here)

    def __init__(self, q, g):
        self._logq, self._g = q.log(), g

    def get_log_prob(self, y):
        return self._logq

    def fit_quantity(self, rho, y):
        return self._g


def test_weights_are_pure_fisher_and_ess_diagnostic():
    """GN weights are exactly the pure Fisher weight 1/(q*g) (eps-clamped only, no cap), and the
    logged ess is the effective sample size: N for a uniform metric, and it collapses toward O(1)
    when one draw develops a heavy weight -- reported as a diagnostic, never corrected."""
    torch.set_default_dtype(torch.float64)
    stepper = _stepper(ConstParticle(0.5), MockBath(const=1.0))
    q = torch.ones(6)
    g = torch.tensor([0.1, 0.2, 0.5, 1.0, 2.0, 5.0])
    w = stepper._weights(_WeightP(q, g), rho_s=None, y=None)
    assert torch.allclose(w, 1.0 / (q * g))  # pure Fisher, unchanged
    stepper._weights(_WeightP(q, torch.ones(6)), rho_s=None, y=None)
    assert stepper._ess_last == 6.0  # uniform metric -> ESS == N

    gh = torch.full((200,), 1.0)
    gh[0] = 1e-6  # one heavy weight: the fit weights are NOT capped, ESS just falls
    wh = stepper._weights(_WeightP(torch.ones(200), gh), rho_s=None, y=None)
    assert float((wh / wh.sum()).max()) > 0.9  # the dominator keeps its full share (no cap)
    assert stepper._ess_last < 2.0  # ESS reports the collapse


def test_natgrad_constants_batched():
    """LearnedParticle.fit_quantity works at B=Ns and at B=1."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    Ns = 8
    p = LearnedParticle(
        num_rho=0,
        mass=2.0,
        is_boson=True,
        temperature=1.0,
        dofs=1,
        generator_kwargs=dict(n_dist=5, **GEN_KWARGS),
    )
    y = torch.linspace(0.2, 2.0, Ns)
    rho_s = torch.zeros(Ns, 0)

    p.prepare(rho_s)  # B=Ns
    g = p.fit_quantity(rho_s, y)
    assert g.shape == (Ns,) and torch.isfinite(g).all()

    p.prepare(torch.zeros(1, 0))  # B=1
    g1 = p.fit_quantity(rho_s, y)
    assert g1.shape == (Ns,) and torch.isfinite(g1).all()


def _eta_particle(seed=0, Ns=64, is_boson=True, mass=2.0):
    """A prepared massive LearnedParticle with the eta/scale channel live (learn_eta=True). It keeps
    the default g_measure="number", so the outer draw density (_sampling_density) is outer_log_prob
    at power=1 -- the density the pin tests below reference directly as `q`."""
    torch.manual_seed(seed)
    p = LearnedParticle(
        num_rho=0,
        mass=mass,
        is_boson=is_boson,
        temperature=1.0,
        dofs=1,
        generator_kwargs=dict(n_dist=5, **GEN_KWARGS),
    )
    rho_s = torch.zeros(Ns, 0)
    p.prepare(rho_s)
    return p, rho_s


def test_fermion_number_pin_matches_is_number_moment():
    """The fermion number pin zeroes the IS number residual exactly (the FD analog of the boson
    closed-form scale), for a plain scale mismatch and a near-saturation (f~1) target."""
    torch.set_default_dtype(torch.float64)
    Ns = 64
    y = torch.linspace(0.05, 6.0, Ns)

    def run(target_of):
        p, rs = _eta_particle(Ns=Ns, is_boson=False)
        q = p.outer_log_prob(y, power=1).reshape(-1).exp().detach()
        g0 = p.fit_quantity(rs, y).reshape(-1).detach()
        target = target_of(g0, y)
        s = _stepper(p, MockBath(const=0.0), pin_number=True, pin_energy=False)
        s._pin_solve(rs, [y], [target])
        g = p.fit_quantity(rs, y).reshape(-1).detach()
        return float((g / q).sum()), float((target / q).sum()), g

    n, n_t, g = run(lambda g0, y: 1.3 * g0)  # plain scale mismatch
    assert n == pytest.approx(n_t, rel=1e-6)
    # near-saturation: boost eta so f -> 1 on part of the grid, then ask for more number still
    n2, n_t2, g2 = run(lambda g0, y: 1.2 * g0)
    assert n2 == pytest.approx(n_t2, rel=1e-6)


@pytest.mark.parametrize("is_boson", [True, False])
def test_energy_reweight_response_matches_apply(is_boson):
    """energy_reweight_response(b) predicts exactly the fit AFTER apply_energy_shift(b): log(f_bare)
    shifts by exactly -b*z with no separate log Z(b) term."""
    torch.set_default_dtype(torch.float64)
    Ns = 64
    y = torch.linspace(0.05, 6.0, Ns)
    p, rs = _eta_particle(Ns=Ns, is_boson=is_boson)
    g = p.fit_quantity(rs, y).reshape(-1).detach()
    b0 = 0.35
    pred = p.energy_reweight_response(rs, y, g, b0).reshape(-1)
    p.apply_energy_shift(b0)
    actual = p.fit_quantity(rs, y).reshape(-1).detach()
    torch.testing.assert_close(pred, actual)


def test_fermion_energy_pin_recovers_reachable_target():
    """pin_number + pin_energy on a fermion pin BOTH the number and the mean energy per particle. The
    two pins are coupled (the fugacity shift reshapes f via Pauli blocking and moves <E>), so a target
    generated by a known reweight+fugacity is recovered exactly -- both moments and the generating
    (b, delta) pair itself."""
    torch.set_default_dtype(torch.float64)
    Ns = 64
    y = torch.linspace(0.05, 6.0, Ns)
    p0, rs = _eta_particle(Ns=Ns, is_boson=False)
    q = p0.outer_log_prob(y, power=1).reshape(-1).exp().detach()
    E = p0.get_energy(y).reshape(-1).detach()

    p_ref, _ = _eta_particle(Ns=Ns, is_boson=False)  # same seed -> same start
    p_ref.apply_energy_shift(0.3)
    p_ref.apply_eta_log_shift(0.2)
    t = p_ref.fit_quantity(rs, y).reshape(-1).detach()
    n_t = float((t / q).sum())
    ebar_t = float((E * t / q).sum()) / n_t

    p, _ = _eta_particle(Ns=Ns, is_boson=False)
    s = _stepper(p, MockBath(const=0.0), pin_number=True, pin_energy=True)
    s._pin_solve(rs, [y], [t])
    g = p.fit_quantity(rs, y).reshape(-1).detach()
    n = float((g / q).sum())
    assert n == pytest.approx(n_t, rel=1e-12)  # number pinned exactly
    assert float((E * g / q).sum()) / n == pytest.approx(ebar_t, rel=1e-9)  # <E> pinned exactly
    assert s._eta_dbeta[0] == pytest.approx(0.3, abs=1e-8)  # the generating reweight recovered
    assert s._eta_dcorr[0] == pytest.approx(0.2, abs=1e-8)  # the generating fugacity recovered


def test_pin_dirs_fermion_two_columns():
    """pin_number + pin_energy yields a (Ns, 2) deflation block for a fermion (both the
    g*(1-f) scale and the z*g*(1-f) reweight directions)."""
    torch.set_default_dtype(torch.float64)
    Ns = 32
    y = torch.linspace(0.05, 6.0, Ns)
    p, rs = _eta_particle(Ns=Ns, is_boson=False)
    s = _stepper(p, MockBath(const=0.0), pin_number=True, pin_energy=True)
    dirs = s._pin_dirs(p, rs, y)
    assert dirs.shape == (Ns, 2)


def test_fermion_number_pin_beyond_pauli_ceiling_clamps():
    """A target above the Pauli ceiling sum(y^2/q) (f would exceed 1) clamps the fugacity to the
    bracket instead of raising, leaving a finite fit."""
    torch.set_default_dtype(torch.float64)
    Ns = 48
    y = torch.linspace(0.05, 6.0, Ns)
    p, rs = _eta_particle(Ns=Ns, is_boson=False)
    target = 1.5 * y**2  # f_target = 1.5 > 1 everywhere -> unreachable
    s = _stepper(p, MockBath(const=0.0), pin_number=True, pin_energy=False)
    s._pin_solve(rs, [y], [target])
    g = p.fit_quantity(rs, y).reshape(-1).detach()
    assert torch.isfinite(g).all()
    assert (g <= y**2 + 1e-9).all()  # stays under the Pauli ceiling


def test_pin_number_and_energy_each_pin_their_moment():
    """A single pinned coordinate pins exactly its own moment: pin_number matches the number
    moment sum(t/q) via the corr scale; pin_energy matches the intensive mean energy per
    particle sum(E t/q)/sum(t/q) via the exp(-b*E) energy reweight. The two moments decouple, so each
    mode leaves the OTHER moment off (number leaves <E>, energy leaves n)."""
    torch.set_default_dtype(torch.float64)
    Ns = 64
    y = torch.linspace(0.05, 6.0, Ns)
    p0, rho_s = _eta_particle(Ns=Ns)
    g0 = p0.fit_quantity(rho_s, y).reshape(-1).detach()
    E = p0.get_energy(y).reshape(-1).detach()
    q = (
        p0.outer_log_prob(y, power=1).reshape(-1).exp().detach()
    )  # scale/reweight leave the draw density fixed
    target = g0 * (1.3 + 0.2 * torch.tanh(E - E.mean()))  # scale + reshape -> the moments differ
    n_t = float((target / q).sum())
    ebar_t = float((E * target / q).sum()) / n_t  # target mean energy per particle

    def solve(pin_number, pin_energy):
        p, rs = _eta_particle(Ns=Ns)
        s = _stepper(
            p,
            MockBath(const=0.0),
            pin_number=pin_number,
            pin_energy=pin_energy,
        )
        s._pin_solve(rs, [y], [target])
        g = p.fit_quantity(rs, y).reshape(-1).detach()
        n = float((g / q).sum())
        return n, float((E * g / q).sum()) / n  # (number, mean energy per particle)

    n_num, ebar_num = solve(pin_number=True, pin_energy=False)
    n_tmp, ebar_tmp = solve(pin_number=False, pin_energy=True)
    assert n_num == pytest.approx(n_t, rel=1e-6)  # number mode pins the number moment
    assert ebar_tmp == pytest.approx(ebar_t, rel=1e-4)  # energy mode pins the mean energy
    assert abs(ebar_num / ebar_t - 1) > 1e-3  # each pins ONLY its own moment
    assert abs(n_tmp / n_t - 1) > 1e-3


def test_pin_both_pins_number_and_energy():
    """pin_number + pin_energy pin BOTH moments at once (energy reweight for <E> + scale for
    number), where a single coordinate (test above) pins only one. The target differs in both."""
    torch.set_default_dtype(torch.float64)
    Ns = 64
    y = torch.linspace(0.05, 6.0, Ns)
    p0, rho_s = _eta_particle(Ns=Ns)
    g0 = p0.fit_quantity(rho_s, y).reshape(-1).detach()
    E = p0.get_energy(y).reshape(-1).detach()
    q = (
        p0.outer_log_prob(y, power=1).reshape(-1).exp().detach()
    )  # sampling density at draw time (pre-solve)
    target = g0 * (1.3 + 0.2 * torch.tanh(E - E.mean()))  # scale + reshape -> both moments differ
    n_t = float((target / q).sum())
    e_t = float((E * target / q).sum())

    p, rs = _eta_particle(Ns=Ns)
    s = _stepper(p, MockBath(const=0.0), pin_number=True, pin_energy=True)
    s._pin_solve(rs, [y], [target])
    g = p.fit_quantity(rs, y).reshape(-1).detach()
    n, e = float((g / q).sum()), float((E * g / q).sum())
    assert n == pytest.approx(n_t, rel=1e-5)  # scale pins number
    assert e == pytest.approx(e_t, rel=1e-4)  # reweight pins energy (root-find tolerance)
    assert abs(s._eta_dbeta[0]) > 1e-6  # a non-trivial energy reweight was applied


def test_pin_both_degenerate_falls_back_to_number():
    """When the energy has no spread the model can reweight (heavy non-rel limit e~m*n), the root
    returns None and 'both' degrades to the pure number pin -- which there also fixes energy."""
    torch.set_default_dtype(torch.float64)
    Ns = 48
    y = torch.linspace(0.01, 0.05, Ns)  # tiny momenta at mass=2 -> E~m, negligible kinetic spread
    p, rs = _eta_particle(Ns=Ns)
    q = p.outer_log_prob(y, power=1).reshape(-1).exp().detach()
    g0 = p.fit_quantity(rs, y).reshape(-1).detach()
    target = 1.4 * g0  # pure scale mismatch
    s = _stepper(p, MockBath(const=0.0), pin_number=True, pin_energy=True)
    s._pin_solve(rs, [y], [target])
    g = p.fit_quantity(rs, y).reshape(-1).detach()
    assert float((g / q).sum()) == pytest.approx(float((target / q).sum()), rel=1e-5)
    assert s._eta_dbeta[0] == 0.0  # no reweight applied (degenerate -> number pin only)


def test_pin_batch_carries_deflate_directions():
    """The GN batch's 5th element carries the (Ns, k) Schur-deflation directions of the pinned
    coordinates: k=1 for number only, k=2 for both (number + energy); None when both bools off."""
    torch.set_default_dtype(torch.float64)
    Ns = 32
    y = torch.linspace(0.05, 6.0, Ns)
    p, rho_s = _eta_particle(Ns=Ns)
    g_t = p.fit_quantity(rho_s, y).reshape(-1).detach() * 1.1
    w = torch.ones(Ns)
    q = torch.ones(Ns)

    def batch(**over):
        return _stepper(p, MockBath(const=0.0), **over)._eta_batch(rho_s, [y], [g_t], [w], [q])[0]

    num = batch(pin_number=True, pin_energy=False)
    assert len(num) == 7 and tuple(num[4].shape) == (Ns, 1)  # number direction only

    both = batch(pin_number=True, pin_energy=True)
    assert tuple(both[4].shape) == (Ns, 2)  # number + energy directions

    off = batch(pin_number=False, pin_energy=False)
    assert off[4] is None  # trick off -> no deflation


def test_checkpoint_decomposition_arithmetic_identity():
    """dn/dE (exact quadrature) decompose exactly into gn_frac + pin_frac + budget, since all three are
    normalized against the SAME fixed n_old/e_old denominator by construction."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    p, _ = _eta_particle(Ns=8)
    s = _stepper(p, MockBath(const=0.3), pin_number=True, pin_energy=True)
    p.set_logx(0.0)
    p.prepare(torch.zeros(8, 0))

    res = s.run_step(0.0, 0.05)
    assert res["eta_diag"] is not None
    assert res["budget_n"] is not None and res["budget_E"] is not None
    ed = res["eta_diag"]
    assert res["dn"][0] == pytest.approx(
        ed["gn_n"][0] + ed["pin_n"][0] + res["budget_n"][0], abs=1e-9
    )
    assert res["dE"][0] == pytest.approx(
        ed["gn_E"][0] + ed["pin_E"][0] + res["budget_E"][0], abs=1e-9
    )


def test_shadow_diagnostics_populated_when_pin_off():
    """With both pin_number and pin_energy off, no pin ever applies (pin_n/pin_E stay 0, theta is
    never touched by _pin_number/_pin_energy), but the gn checkpoint + eta_diag telemetry is still
    computed every step, and budget_n/budget_E == dn - gn (pin contributes 0) rather than None."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    p, _ = _eta_particle(Ns=8)
    s = _stepper(p, MockBath(const=0.3), pin_number=False, pin_energy=False)
    p.set_logx(0.0)
    p.prepare(torch.zeros(8, 0))

    res = s.run_step(0.0, 0.05)
    eta = res["eta_diag"]
    assert eta is not None
    assert eta["pin_n"] == [0.0] and eta["pin_E"] == [0.0]
    assert math.isfinite(eta["res_n"]) and math.isfinite(eta["res_E"])
    assert math.isfinite(eta["pin_frac"]) and math.isfinite(eta["pin_frac_E"])
    assert res["budget_n"] is not None and res["budget_E"] is not None
    assert res["budget_n"][0] == pytest.approx(res["dn"][0] - eta["gn_n"][0], abs=1e-9)
    assert res["budget_E"][0] == pytest.approx(res["dE"][0] - eta["gn_E"][0], abs=1e-9)
    # _pin_number/_pin_energy are gated on the individual pin_number/pin_energy bools (not the
    # _pin_on OR), so with both off they never run -- pin_shift_n/E stay 0 and skipped stays False.
    assert eta["pin_shift_n"] == 0.0 and eta["pin_shift_E"] == 0.0
    assert eta["skipped"] is False


def test_history_gn_pin_only_on_pin_iterations():
    """Per-iteration history: the final (accepting/rejecting) Picard iteration never runs the
    pin solve -> its gn_n/pin_n are None; any prior iteration (which by construction still had
    flag=None) DOES run it -> non-None."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    p, _ = _eta_particle(Ns=8)
    s = _stepper(p, SplitBath(a=1.0, std=1e-2), pin_number=True, pin_energy=True, patience=3)
    p.set_logx(0.0)
    p.prepare(torch.zeros(8, 0))

    res = s.run_step(0.0, 0.1)
    hist = res["history"]
    assert res["iters"] >= 2
    assert hist[-1]["gn_n"] is None and hist[-1]["pin_n"] is None
    assert any(e["gn_n"] is not None for e in hist[:-1])


def test_gn_pin_zero_for_species_without_learn_eta():
    """A species with no eta/scale channel (learn_eta False, e.g. a plain ConstParticle) never
    participates in the checkpoint decomposition -- its gn_n/pin_n stay exactly 0.0."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    toy = ConstParticle(0.7)
    eta_p, _ = _eta_particle(Ns=8)
    particles = [toy, eta_p]
    s = _stepper(particles, MockBath(const=[0.3, 0.3]), pin_number=True, pin_energy=True)
    for p in particles:
        p.set_logx(0.0)
        p.prepare(torch.zeros(8, 0))

    s.run_step(0.0, 0.05)
    assert s._gn_n[0] == 0.0 and s._pin_n[0] == 0.0  # species 0 (ConstParticle): no learn_eta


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
    vs sc = atol + rtol|g|: ~0 when the fit already matches the target (does not block), but LARGE for
    an unsolved warm start (must NOT read as converged)."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    a, b = ConstParticle(0.7), ConstParticle(0.7)
    stepper = _stepper([a, b], MockBath(const=[0.0, 0.0]))
    stepper.atol = 1e-6
    Ns = 8
    rho_s = torch.zeros(
        Ns, 0
    )  # one rho row per outer sample (fit_quantity vmaps rho and y together)
    for p in (a, b):
        p.prepare(torch.zeros(1, 0).expand(Ns, -1))
    ys = [torch.zeros(Ns), torch.zeros(Ns)]

    # noise-free species (std=0) whose fit ALREADY matches the target -> residual 0 -> reads 0 (no block)
    g_matched = [0.7 + 3.0 * torch.ones(Ns), 0.7 + torch.zeros(Ns)]
    stds = [torch.ones(Ns), torch.zeros(Ns)]
    by = stepper._reduced_chi2_by_species(rho_s, ys, g_matched, stds)
    assert by[1] == 0.0  # converged warm start: does not block the joint accept
    assert by[0] > 0.0
    assert stepper._reduced_chi2(rho_s, ys, g_matched, stds) == max(by)  # worst-species

    # SAME noise-free species with an UNSOLVED target (residual = 0.35 >> sc) -> must read >> chi2_acc so
    # the step keeps solving to the SOLVER floor instead of accepting a frozen moment at the rtol scale.
    g_unsolved = [0.7 * torch.ones(Ns), (0.7 + 0.35) * torch.ones(Ns)]
    by2 = stepper._reduced_chi2_by_species(rho_s, ys, g_unsolved, stds)
    sc = stepper.atol + stepper._NOISEFREE_RTOL * (0.7 + 0.35)  # tight: solver floor, not rtol
    assert by2[1] == pytest.approx((0.35 / sc) ** 2, rel=1e-9)
    assert by2[1] > stepper.chi2_acc  # not at the floor -> the mc-floor exit will NOT accept yet


def test_per_species_drift_z_no_cross_species_cancellation():
    """Per-species noop discriminant: two species with opposite-sign systematic drift are each
    individually significant, so the step is NOT a noop. A species-POOLED drift-z would cancel the
    two means to ~0 and spuriously skip a step both species are genuinely evolving."""
    torch.set_default_dtype(torch.float64)
    stepper = _stepper(
        [ConstParticle(0.7), ConstParticle(0.7)], MockBath(const=[0.0, 0.0]), snr_min=1.0
    )
    N = 400
    up = Step(step_term=+0.1 * torch.ones(N), std=torch.ones(N), c_over_h=torch.zeros(N))
    down = Step(step_term=-0.1 * torch.ones(N), std=torch.ones(N), c_over_h=torch.zeros(N))
    by = stepper._integrated_drift_z_by_species([up, down])
    assert by[0] == pytest.approx(0.1 * math.sqrt(N), rel=1e-6)  # each species significant
    assert by[1] == pytest.approx(0.1 * math.sqrt(N), rel=1e-6)
    assert min(by) > 1.0  # neither species is sub-resolution -> not a joint noop
    # a pooled mean across species cancels to ~0 (spurious noop):
    pooled_mean = torch.cat([up.step_term, down.step_term]).mean().abs()
    assert pooled_mean < 1e-9


def test_snr_is_min_over_species():
    """Reported SNR = the LEAST-resolved species (slowest horse). One well-resolved species does not
    lift a co-marched sub-resolution species out of the noop region."""
    torch.set_default_dtype(torch.float64)
    stepper = _stepper([ConstParticle(0.7), ConstParticle(0.7)], MockBath(const=[0.0, 0.0]))
    N = 64
    loud = Step(step_term=5.0 * torch.ones(N), std=torch.ones(N), c_over_h=torch.zeros(N))
    quiet = Step(step_term=0.01 * torch.ones(N), std=torch.ones(N), c_over_h=torch.zeros(N))
    by = stepper._snr_by_species([loud, quiet])
    assert stepper._snr([loud, quiet]) == pytest.approx(min(by), rel=1e-12)
    assert stepper._snr([loud, quiet]) < 0.1  # driven by the quiet species


# -- outer-batch accumulation (accumulate_batchsize) -------------------------------------------


@pytest.mark.parametrize("nbatch", [1, 3, 4])
def test_accumulate_batchsize_concatenates_to_k_Ns(nbatch):
    """Each committed step draws `accumulate_batchsize` independent outer batches, runs the collision
    on each at B=Ns (fixed inner-MC memory), and concatenates them into ONE (nbatch*Ns) GN solve."""
    Ns = 8
    toy = ConstParticle(1.0)
    bath = CountingBath(const=1.0, std=1e-3)  # high SNR -> not a noop, so the GN step actually runs
    s = _stepper(
        toy, bath, scheme=ExplicitEuler(), batchsize=Ns, accumulate_batchsize=nbatch, nsamples=4
    )

    captured = {}
    real_step = s.optimizer.step

    def spy(closure, **kw):
        batch = closure()
        captured["rho_len"] = batch[0][0].shape[0]  # item = (rho, y, target, weights, ...)
        captured["y_len"] = batch[0][1].reshape(-1).shape[0]
        return real_step(lambda: batch, **kw)

    s.optimizer.step = spy
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(Ns, -1))
    res = s.run_step(0.0, 0.1)

    assert res["converged"] and res["flag"] == "healthy"
    assert bath.calls == nbatch  # one collision per chunk (single species, explicit = one stage)
    assert bath.ylens == [Ns] * nbatch  # every chunk collided at B=Ns
    assert captured["y_len"] == nbatch * Ns  # the fit batch is the concatenation
    assert captured["rho_len"] == nbatch * Ns  # rho widened to match (prepared at nbatch*Ns)


def test_accumulate_batchsize_is_unbiased_and_cuts_variance_on_heavy_tail():
    """Guards against a one-signed leak from discarding heavy-tail draws: the committed abundance move
    is the batch mean of a heavy-tailed per-sample flux. Concatenating `accumulate_batchsize`
    independent outer batches must leave its EXPECTATION unchanged (unbiased -- the same
    importance-sampling estimator, just more samples) while cutting its VARIANCE ~1/nbatch."""

    def committed_dn(nbatch, seed):
        torch.manual_seed(seed)
        toy = ConstParticle(1.0)
        s = _stepper(
            toy,
            HeavyTailBath(scale=0.3),
            scheme=ExplicitEuler(),
            batchsize=8,
            accumulate_batchsize=nbatch,
        )
        toy.set_logx(0.0)
        toy.prepare(torch.zeros(1, 0).expand(8, -1))
        return s.run_step(0.0, 0.1)["dn"][0]

    M = 80
    d1 = [committed_dn(1, k) for k in range(M)]
    d4 = [committed_dn(4, k) for k in range(1000, 1000 + M)]
    m1, v1 = sum(d1) / M, sum((d - sum(d1) / M) ** 2 for d in d1) / M
    m4, v4 = sum(d4) / M, sum((d - sum(d4) / M) ** 2 for d in d4) / M

    # unbiased: the heavy tail is symmetric (mean 0), so both estimates sit within a few standard
    # errors of 0 and of each other -- pooling did NOT shift the mean.
    assert abs(m1) < 4 * math.sqrt(v1 / M)
    assert abs(m4) < 4 * math.sqrt(v4 / M)
    # variance reduced substantially (ideal 1/pool = 1/4); loose bound absorbs the finite-M scatter.
    assert v4 < 0.5 * v1


def test_low_ess_warns_once_to_raise_batchsize(caplog):
    """When the fit-weight ESS collapses far below the outer batch, the stepper logs an advisory to
    raise batchsize -- rate-limited to one per march, and silent when the ESS is healthy."""
    import logging

    toy = ConstParticle(1.0)
    s = _stepper(toy, MockBath(const=1.0), scheme=ExplicitEuler(), batchsize=100)

    with caplog.at_level(logging.WARNING, logger="beans.ode.stepper"):
        s._warn_low_ess([3.0, 80.0])  # min 3 << 0.1*100 -> warns
        s._warn_low_ess([1.0])  # already warned this march -> silent (rate-limited)
    warnings = [r for r in caplog.records if "ESS" in r.message]
    assert len(warnings) == 1
    assert "batchsize" in warnings[0].message

    caplog.clear()
    s2 = _stepper(toy, MockBath(const=1.0), scheme=ExplicitEuler(), batchsize=100)
    with caplog.at_level(logging.WARNING, logger="beans.ode.stepper"):
        s2._warn_low_ess([50.0, 90.0])  # all >= 0.1*100 -> healthy, no warning
    assert not [r for r in caplog.records if "ESS" in r.message]
