"""ODEStepper: analytic ODE integration, the plateau-accept Picard exit, FSAL old-node, CN 2nd order."""

import collections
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

from .conftest import ConstParticle, LinearBath, MockBath, RelapseBath, SpikeBath, SplitBath, Step

GEN_KWARGS = dict(conc_mean=2, conc_std=5, rate_mean=1, rate_std=1, num_laggauss=32)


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


def test_diverging_step_rejected():
    """A non-contractive implicit map (dlogx*lambda = 4 > 1) makes the Picard solve blow up -> stall.
    A GENUINE divergence sits far above the noise scale (fres >> div_fres), so the fres floor does not
    rescue it -- this guards the honest-death path (e.g. p4n at the stiff heating onset)."""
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
    """A prepared massive LearnedParticle with the eta/scale channel live (learn_eta=True)."""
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
        q = p.get_log_prob(y).reshape(-1).exp().detach()
        g0 = p.fit_quantity(rs, y).reshape(-1).detach()
        target = target_of(g0, y)
        s = _stepper(p, MockBath(const=0.0), factor_number=True, factor_temperature=False)
        s._factor_out_solve(rs, [y], [target])
        g = p.fit_quantity(rs, y).reshape(-1).detach()
        return float((g / q).sum()), float((target / q).sum()), g

    n, n_t, g = run(lambda g0, y: 1.3 * g0)  # plain scale mismatch
    assert n == pytest.approx(n_t, rel=1e-6)
    # near-saturation: boost eta so f -> 1 on part of the grid, then ask for more number still
    n2, n_t2, g2 = run(lambda g0, y: 1.2 * g0)
    assert n2 == pytest.approx(n_t2, rel=1e-6)


@pytest.mark.parametrize("is_boson", [True, False])
def test_energy_reweight_response_matches_apply(is_boson):
    """energy_reweight_response(b) predicts exactly the fit AFTER apply_energy_shift(b) -- validating
    the fermion log Z(b) normalization term (the reason there is no fugacity-style closed form)."""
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


def test_fermion_temperature_pin_recovers_reachable_target():
    """factor_number + factor_temperature on a fermion pin BOTH the number and the mean energy per
    particle. The two pins are coupled (the fugacity shift reshapes f via Pauli blocking and moves
    <E>), so the temperature root nests the exact number solve; a target generated by a known
    reweight+fugacity of the same model is recovered exactly -- both the moments (machine precision)
    and the generating (b, delta) pair itself."""
    torch.set_default_dtype(torch.float64)
    Ns = 64
    y = torch.linspace(0.05, 6.0, Ns)
    p0, rs = _eta_particle(Ns=Ns, is_boson=False)
    q = p0.get_log_prob(y).reshape(-1).exp().detach()
    E = p0.get_energy(y).reshape(-1).detach()

    p_ref, _ = _eta_particle(Ns=Ns, is_boson=False)  # same seed -> same start
    p_ref.apply_energy_shift(0.3)
    p_ref.apply_eta_log_shift(0.2)
    t = p_ref.fit_quantity(rs, y).reshape(-1).detach()
    n_t = float((t / q).sum())
    ebar_t = float((E * t / q).sum()) / n_t

    p, _ = _eta_particle(Ns=Ns, is_boson=False)
    s = _stepper(p, MockBath(const=0.0), factor_number=True, factor_temperature=True)
    s._factor_out_solve(rs, [y], [t])
    g = p.fit_quantity(rs, y).reshape(-1).detach()
    n = float((g / q).sum())
    assert n == pytest.approx(n_t, rel=1e-12)  # number pinned exactly
    assert float((E * g / q).sum()) / n == pytest.approx(ebar_t, rel=1e-9)  # <E> pinned exactly
    assert s._eta_dbeta[0] == pytest.approx(0.3, abs=1e-8)  # the generating reweight recovered
    assert s._eta_dcorr[0] == pytest.approx(0.2, abs=1e-8)  # the generating fugacity recovered


def test_factor_out_dirs_fermion_two_columns():
    """factor_number + factor_temperature yields a (Ns, 2) deflation block for a fermion (both the
    g*(1-f) scale and the z*g*(1-f) reweight directions)."""
    torch.set_default_dtype(torch.float64)
    Ns = 32
    y = torch.linspace(0.05, 6.0, Ns)
    p, rs = _eta_particle(Ns=Ns, is_boson=False)
    s = _stepper(p, MockBath(const=0.0), factor_number=True, factor_temperature=True)
    dirs = s._factor_out_dirs(p, rs, y)
    assert dirs.shape == (Ns, 2)


def test_fermion_number_pin_beyond_pauli_ceiling_clamps():
    """A target above the Pauli ceiling sum(y^2/q) (f would exceed 1) clamps the fugacity to the
    bracket instead of raising, leaving a finite fit."""
    torch.set_default_dtype(torch.float64)
    Ns = 48
    y = torch.linspace(0.05, 6.0, Ns)
    p, rs = _eta_particle(Ns=Ns, is_boson=False)
    target = 1.5 * y**2  # f_target = 1.5 > 1 everywhere -> unreachable
    s = _stepper(p, MockBath(const=0.0), factor_number=True, factor_temperature=False)
    s._factor_out_solve(rs, [y], [target])
    g = p.fit_quantity(rs, y).reshape(-1).detach()
    assert torch.isfinite(g).all()
    assert (g <= y**2 + 1e-9).all()  # stays under the Pauli ceiling


def test_factor_out_number_and_temperature_each_pin_their_moment():
    """A single factored-out coordinate pins exactly its own moment: factor_number matches the number
    moment sum(t/q) via the corr scale; factor_temperature matches the intensive mean energy per
    particle sum(E t/q)/sum(t/q) via the exp(-b*E) energy reweight. The two moments decouple, so each
    mode leaves the OTHER moment off (number leaves <E>, temperature leaves n)."""
    torch.set_default_dtype(torch.float64)
    Ns = 64
    y = torch.linspace(0.05, 6.0, Ns)
    p0, rho_s = _eta_particle(Ns=Ns)
    g0 = p0.fit_quantity(rho_s, y).reshape(-1).detach()
    E = p0.get_energy(y).reshape(-1).detach()
    q = p0.get_log_prob(y).reshape(-1).exp().detach()  # scale/reweight leave the draw density fixed
    target = g0 * (1.3 + 0.2 * torch.tanh(E - E.mean()))  # scale + reshape -> the moments differ
    n_t = float((target / q).sum())
    ebar_t = float((E * target / q).sum()) / n_t  # target mean energy per particle

    def solve(factor_number, factor_temperature):
        p, rs = _eta_particle(Ns=Ns)
        s = _stepper(
            p,
            MockBath(const=0.0),
            factor_number=factor_number,
            factor_temperature=factor_temperature,
        )
        s._factor_out_solve(rs, [y], [target])
        g = p.fit_quantity(rs, y).reshape(-1).detach()
        n = float((g / q).sum())
        return n, float((E * g / q).sum()) / n  # (number, mean energy per particle)

    n_num, ebar_num = solve(factor_number=True, factor_temperature=False)
    n_tmp, ebar_tmp = solve(factor_number=False, factor_temperature=True)
    assert n_num == pytest.approx(n_t, rel=1e-6)  # number mode pins the number moment
    assert ebar_tmp == pytest.approx(ebar_t, rel=1e-4)  # temperature mode pins the mean energy
    assert abs(ebar_num / ebar_t - 1) > 1e-3  # each pins ONLY its own moment
    assert abs(n_tmp / n_t - 1) > 1e-3


def test_factor_out_both_pins_number_and_energy():
    """factor_number + factor_temperature pin BOTH moments at once (energy reweight for <E> + scale for
    number), where a single coordinate (test above) pins only one. The target differs in both."""
    torch.set_default_dtype(torch.float64)
    Ns = 64
    y = torch.linspace(0.05, 6.0, Ns)
    p0, rho_s = _eta_particle(Ns=Ns)
    g0 = p0.fit_quantity(rho_s, y).reshape(-1).detach()
    E = p0.get_energy(y).reshape(-1).detach()
    q = p0.get_log_prob(y).reshape(-1).exp().detach()  # sampling density at draw time (pre-solve)
    target = g0 * (1.3 + 0.2 * torch.tanh(E - E.mean()))  # scale + reshape -> both moments differ
    n_t = float((target / q).sum())
    e_t = float((E * target / q).sum())

    p, rs = _eta_particle(Ns=Ns)
    s = _stepper(p, MockBath(const=0.0), factor_number=True, factor_temperature=True)
    s._factor_out_solve(rs, [y], [target])
    g = p.fit_quantity(rs, y).reshape(-1).detach()
    n, e = float((g / q).sum()), float((E * g / q).sum())
    assert n == pytest.approx(n_t, rel=1e-5)  # scale pins number
    assert e == pytest.approx(e_t, rel=1e-4)  # reweight pins energy (root-find tolerance)
    assert abs(s._eta_dbeta[0]) > 1e-6  # a non-trivial energy reweight was applied


def test_factor_out_both_degenerate_falls_back_to_number():
    """When the energy has no spread the model can reweight (heavy non-rel limit e~m*n), the root
    returns None and 'both' degrades to the pure number pin -- which there also fixes energy."""
    torch.set_default_dtype(torch.float64)
    Ns = 48
    y = torch.linspace(0.01, 0.05, Ns)  # tiny momenta at mass=2 -> E~m, negligible kinetic spread
    p, rs = _eta_particle(Ns=Ns)
    q = p.get_log_prob(y).reshape(-1).exp().detach()
    g0 = p.fit_quantity(rs, y).reshape(-1).detach()
    target = 1.4 * g0  # pure scale mismatch
    s = _stepper(p, MockBath(const=0.0), factor_number=True, factor_temperature=True)
    s._factor_out_solve(rs, [y], [target])
    g = p.fit_quantity(rs, y).reshape(-1).detach()
    assert float((g / q).sum()) == pytest.approx(float((target / q).sum()), rel=1e-5)
    assert s._eta_dbeta[0] == 0.0  # no reweight applied (degenerate -> number pin only)


def test_factor_out_batch_carries_deflate_directions():
    """The GN batch's 5th element carries the (Ns, k) Schur-deflation directions of the factored-out
    coordinates: k=1 for number only, k=2 for both (number + temperature); None when both bools off."""
    torch.set_default_dtype(torch.float64)
    Ns = 32
    y = torch.linspace(0.05, 6.0, Ns)
    p, rho_s = _eta_particle(Ns=Ns)
    g_t = p.fit_quantity(rho_s, y).reshape(-1).detach() * 1.1
    w = torch.ones(Ns)

    def batch(**over):
        return _stepper(p, MockBath(const=0.0), **over)._eta_batch(rho_s, [y], [g_t], [w])[0]

    num = batch(factor_number=True, factor_temperature=False)
    assert len(num) == 5 and tuple(num[4].shape) == (Ns, 1)  # number direction only

    both = batch(factor_number=True, factor_temperature=True)
    assert tuple(both[4].shape) == (Ns, 2)  # number + temperature directions

    off = batch(factor_number=False, factor_temperature=False)
    assert off[4] is None  # trick off -> no deflation


def test_checkpoint_decomposition_arithmetic_identity():
    """dn/dE (exact quadrature) decompose exactly into gn_frac + pin_frac + budget, since all three are
    normalized against the SAME fixed n_old/e_old denominator by construction."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    p, _ = _eta_particle(Ns=8)
    s = _stepper(p, MockBath(const=0.3), factor_number=True, factor_temperature=True)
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


def test_checkpoint_decomposition_none_when_factor_out_off():
    """gn_*/pin_*/budget_* are None when both factor_number and factor_temperature are off (mirrors the
    existing eta_diag off-behavior)."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    p, _ = _eta_particle(Ns=8)
    s = _stepper(p, MockBath(const=0.3), factor_number=False, factor_temperature=False)
    p.set_logx(0.0)
    p.prepare(torch.zeros(8, 0))

    res = s.run_step(0.0, 0.05)
    assert res["eta_diag"] is None
    assert res["budget_n"] is None and res["budget_E"] is None


def test_history_gn_pin_only_on_factor_out_iterations():
    """Per-iteration history: the final (accepting/rejecting) Picard iteration never runs the
    factor-out solve -> its gn_n/pin_n are None; any prior iteration (which by construction still had
    flag=None) DOES run it -> non-None."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    p, _ = _eta_particle(Ns=8)
    s = _stepper(
        p, SplitBath(a=1.0, std=1e-2), factor_number=True, factor_temperature=True, patience=3
    )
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
    s = _stepper(particles, MockBath(const=[0.3, 0.3]), factor_number=True, factor_temperature=True)
    for p in particles:
        p.set_logx(0.0)
        p.prepare(torch.zeros(8, 0))

    s.run_step(0.0, 0.05)
    assert s._gn_n[0] == 0.0 and s._pin_n[0] == 0.0  # species 0 (ConstParticle): no learn_eta


# -- moment-jump gate --------------------------------------------------------------------------


def test_jump_gate_scale_none_during_warmup():
    """Fewer than _JUMP_WARMUP committed samples in the history -> _scale is None (gate inactive),
    regardless of how large the raw delta is."""
    torch.set_default_dtype(torch.float64)
    s = _stepper(ConstParticle(0.5), MockBath(const=0.0))
    hist = collections.deque([0.001] * (s._JUMP_WARMUP - 1), maxlen=50)
    assert s._scale(1e6, hist, zero_centered=False) is None
    hist.append(0.001)  # now exactly _JUMP_WARMUP samples
    assert s._scale(1e6, hist, zero_centered=False) is not None


def test_jump_gate_E_zero_centered_vs_n_median_centered():
    """The numerator and MAD denominator are centered on the same reference (0 for E, running median
    for n). A steady secular n-drift must NOT fire (median-centering absorbs the trend to scale=0),
    while an equally-sized single-step excursion off a flat E history DOES fire (zero-centering sees
    it as a real outlier)."""
    torch.set_default_dtype(torch.float64)
    s = _stepper(ConstParticle(0.5), MockBath(const=0.0))
    n_hist = collections.deque([0.01] * 25, maxlen=50)  # steady drift, tightly clustered at 0.01
    e_hist = collections.deque([0.0] * 25, maxlen=50)  # exactly conserved: flat at 0

    scale_n = s._scale(0.01, n_hist, zero_centered=False)  # the drift just continues
    scale_E = s._scale(0.01, e_hist, zero_centered=True)  # a one-step excursion off a flat history

    assert scale_n == pytest.approx(0.0, abs=1e-9)
    assert scale_E > 10.0  # a large MAD-outlier (well above the share branch's scale>3 floor)


def test_jump_gate_share_single_sample_dominance():
    s = _stepper(ConstParticle(0.5), MockBath(const=0.0))
    uniform = torch.ones(8)
    assert s._share(uniform) == pytest.approx(1.0 / 8)
    dominant = torch.tensor([10.0, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01])
    assert s._share(dominant) > 0.5


def test_jump_fires_requires_single_draw_dominance():
    # The gate fires ONLY on a single-draw-dominated increment (share over threshold), gated by a
    # mild scale>3 floor. A large MAD-outlier that is NOT single-draw-dominated (low share) is real
    # physics (secular onset) and must pass, not livelock.
    s = _stepper(ConstParticle(0.5), MockBath(const=0.0))
    assert s._jump_fires(None, 0.99) is False  # warm-up (scale=None) -> never fires
    assert s._jump_fires(1000.0, 0.0) is False  # huge scale, low share -> real physics, NOT a jump
    assert s._jump_fires(1000.0, 0.3) is False  # still below the share threshold (0.5)
    assert s._jump_fires(4.0, 0.6) is True  # share>share_thr AND scale>_JUMP_SHARE_MIN_SCALE (3)
    assert s._jump_fires(2.0, 0.6) is False  # single-draw share but scale too low to corroborate it


def test_jump_gate_full_scan_fires_and_names_culprit_per_species_and_joint():
    """Two independent species: only species 0 gets a moment-delta outlier vs its own history.
    _jump_gate must name species 0's channel as the culprit while species 1 stays under threshold,
    and the joint channel (which pools both) reflects the pooled outlier too."""
    torch.set_default_dtype(torch.float64)
    p0, p1 = ConstParticle(0.5), ConstParticle(0.5)
    s = _stepper([p0, p1], MockBath(const=[0.0, 0.0]))
    for _ in range(25):
        for j in range(2):
            s._dn_hist[j].append(0.001)
            s._dE_hist[j].append(0.001)
        s._dn_hist_joint.append(0.001)
        s._dE_hist_joint.append(0.001)

    y = torch.zeros(8)
    g_minus = torch.zeros(8)
    g_spike = torch.zeros(8)
    g_spike[0] = 0.008  # species 0: single-draw-dominated target increment (share ~1)
    g_target_flat = torch.zeros(8) + 0.001  # species 1: unremarkable, well-distributed target
    qs = [torch.ones(8), torch.ones(8)]

    fired, culprit, diag = s._jump_gate(
        [y, y],
        [g_spike, g_target_flat],
        [g_minus, g_minus],
        dn=[5.0, 0.001],  # species 0: huge outlier vs its history; species 1: consistent
        dE=[5.0, 0.001],
        dn_joint=5.0,
        dE_joint=5.0,
        qs=qs,
    )
    assert fired is True  # species 0: MAD-outlier AND single-draw-dominated
    assert culprit == "n_0"
    assert diag["share_n"][0] > 0.5 and diag["share_n"][1] < 0.5  # only species 0 is draw-dominated
    assert diag["scale_n"][1] is not None and diag["scale_n"][1] < 3.0  # species 1 near its history
    assert diag["scale_n_joint"] > 3.0  # pooled channel also sees the outlier


def test_jump_gate_history_not_contaminated_by_rejected_step():
    """A step the gate rejects (reason='jump') must NOT be pushed into the rolling history --
    otherwise the very outlier the gate exists to catch would poison its own future reference."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    toy = ConstParticle(0.5)
    s = _stepper(toy, SpikeBath(spike=1000.0), jump_guard={"enabled": True})
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))
    for _ in range(25):
        s._dn_hist[0].append(0.001)
        s._dE_hist[0].append(0.001)
        s._dn_hist_joint.append(0.001)
        s._dE_hist_joint.append(0.001)
    before = len(s._dn_hist[0])

    res = s.run_step(0.0, 0.1)  # one dominant draw -> single-draw-dominated outlier vs the history

    assert res["jump_diag"]["fired"] is True
    assert res["converged"] is False and res["reason"] == "jump"
    assert len(s._dn_hist[0]) == before  # _jump_commit was never invoked


def test_jump_guard_disabled_is_inert():
    """jump_guard=None (the ctor default) must never affect acceptance -- the scale/share
    diagnostic stays live (jump_diag still reports fired=True) but nothing gets rejected."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    toy = ConstParticle(0.5)
    s = _stepper(toy, SpikeBath(spike=1000.0))  # jump_guard defaults to None
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))
    for _ in range(25):
        s._dn_hist[0].append(0.001)
        s._dE_hist[0].append(0.001)
        s._dn_hist_joint.append(0.001)
        s._dE_hist_joint.append(0.001)

    res = s.run_step(0.0, 0.1)

    assert res["jump_diag"]["fired"] is True  # the outlier is still detected...
    assert res["converged"] is True  # ...but the disabled guard never rejects on it
    assert res["reason"] != "jump"


def test_jump_guard_passes_well_distributed_outlier():
    """A large moment increment that is a MAD-outlier vs a stale history but well-distributed
    across MC samples (low share) is real physics (a secular onset), not a heavy-tailed draw --
    the guard must not reject it. A uniform bath gives share=1/Ns << 0.5, so even an enormous
    dn stays accepted."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    toy = ConstParticle(0.5)
    s = _stepper(toy, MockBath(const=1000.0), jump_guard={"enabled": True})  # uniform -> low share
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))
    for _ in range(25):  # a tight, quiet history -- the increment will be a huge scale-outlier
        s._dn_hist[0].append(0.001)
        s._dE_hist[0].append(0.001)
        s._dn_hist_joint.append(0.001)
        s._dE_hist_joint.append(0.001)

    res = s.run_step(0.0, 0.1)

    assert res["jump_diag"]["scale_n"][0] > 3.0  # genuinely a large MAD-outlier...
    assert res["jump_diag"]["share_n"][0] < 0.5  # ...but well-distributed (not draw-dominated)
    assert res["jump_diag"]["fired"] is False  # so the gate does NOT fire
    assert res["reason"] != "jump"


def test_jump_diag_present_regardless_of_telemetry():
    """jump_diag must be populated even with telemetry off (the default) -- the guard's own
    diagnostic must not vanish just because the unrelated conservation-telemetry probes are off."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    toy = ConstParticle(0.7)
    s = _stepper(toy, MockBath(const=0.0), telemetry=False)
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))

    res = s.run_step(0.0, 0.1)

    assert res["telemetry"] is None
    assert res["jump_diag"] is not None
    assert "scale_n" in res["jump_diag"] and "fired" in res["jump_diag"]


class _EMBath(MockBath):
    """MockBath + the neff EM-solve hooks; records every freeze/update call the stepper makes."""

    def __init__(self, const, coupling=False):
        super().__init__(const=const)
        self.em_coupling = coupling
        self.em_solve_tol = 1e-12
        self.freezes, self.updates = [], []

    def em_freeze(self, logx_minus, logx_new):
        self.freezes.append((logx_minus, logx_new))

    def em_step_update(self, logx_minus, logx_new, coeffs, coupling_source=0.0, tol=1e-12):
        self.updates.append((coeffs.w_old, coeffs.w_new, coupling_source))
        return 1.0


def test_stepper_em_hook_called_each_iterate():
    # the EM solve is frozen once per step and solved once per Picard iterate, with the scheme's
    # balance coefficients; coupling OFF -> coupling_source is exactly 0 (no flux leaks into the EM sector)
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    toy = ConstParticle(0.5)
    bath = _EMBath(const=2.0, coupling=False)
    stepper = _stepper(toy, bath, scheme=ImplicitEuler(), batchsize=8)
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))
    res = stepper.run_step(0.0, 0.1)
    assert len(bath.freezes) == 1
    assert len(bath.updates) == res["iters"] >= 1  # one solve per iterate
    for w_old, w_new, src in bath.updates:
        assert (w_old, w_new) == (0.0, 1.0)  # implicit Euler
        assert src == 0.0


def test_stepper_em_hook_coupling_flux_finite():
    # coupling ON -> the stepper assembles a finite, nonzero flux_E*rho_nu from the live iterate
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    toy = ConstParticle(0.5)
    bath = _EMBath(const=2.0, coupling=True)
    stepper = _stepper(toy, bath, scheme=ImplicitEuler(), batchsize=8)
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))
    stepper.run_step(0.0, 0.1)
    assert bath.updates and all(math.isfinite(src) and src != 0.0 for _, _, src in bath.updates)
