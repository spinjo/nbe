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

from .conftest import ConstParticle, LinearBath, MockBath, SplitBath, Step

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
            assert {"iter", "redchi2", "snr", "mse", "loss", "grad_norm", "step_scale"} <= set(e)
            assert math.isfinite(e["redchi2"]) and e["loss"] is not None
            assert math.isfinite(e["mse"])  # normalized solve loss (the reported stepping metric)
            assert e["grad_norm"] is None  # line_search exposes no metric_norm_sq
        assert min(e["redchi2"] for e in hist) == pytest.approx(res["val"], abs=1e-9)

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
        res["val"] > stepper.chi2_acc
    )  # plateaued above the MC noise floor (expressivity-limited)
    assert res["iters"] >= 2  # descended, then plateaued for `patience` iters


def test_diverging_step_rejected():
    """A non-contractive implicit map (dlogx*lambda = 4 > 1) makes the Picard solve blow up -> stall."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    toy = ConstParticle(1.0)
    stepper = _stepper(toy, LinearBath(toy, lam=40.0), max_iters=10, div_factor=5.0)
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))

    res = stepper.run_step(0.0, 0.1)  # dlogx*lambda = 0.1*40 = 4 -> diverges
    assert res["flag"] == "stall" and not res["converged"]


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
    assert res["err2"] is not None and math.isfinite(
        res["err2"]
    )  # CN exposes the embedded estimate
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
    embedded error on step 1), then exposes a finite err2 from step 2 using the carried g_{n-1}."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    toy = ConstParticle(1.0)
    stepper = _stepper(toy, LinearBath(toy, lam=0.5), scheme=BDF2())
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))

    assert stepper.prime_node(0.0) is None  # BDF2 needs no old collision field
    r1 = stepper.run_step(0.0, 0.1)  # self-start (no g_{n-1}) -> implicit Euler
    assert r1["converged"] and r1["err2"] is None
    assert r1["solution_carry"] is not None and len(r1["solution_carry"]) == 1
    r2 = stepper.run_step(
        0.1, 0.2, old_solution=r1["solution_carry"], dlogx_prev=0.1
    )  # BDF2 proper
    assert r2["converged"] and r2["err2"] is not None and math.isfinite(r2["err2"])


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
    fresh stage as its own old node), then exposes a finite err2 from step 2 using that carried s_{n-1}.
    It keeps no previous-SOLUTION carry (unlike BDF2)."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    toy = ConstParticle(1.0)
    stepper = _stepper(toy, LinearBath(toy, lam=0.5), scheme=AdamsBashforth2())
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))

    assert stepper.prime_node(0.0) is None  # AB2 seeds its own old node from step 1's stage
    r1 = stepper.run_step(0.0, 0.1)  # self-start (no s_{n-1}) -> explicit Euler
    assert r1["converged"] and r1["err2"] is None and r1["iters"] == 1
    assert r1["node"] is not None and len(r1["node"]) == 1  # fresh stage carried forward
    assert r1["solution_carry"] is None
    r2 = stepper.run_step(0.1, 0.2, old_node=r1["node"], dlogx_prev=0.1)  # AB2 proper
    assert r2["converged"] and r2["err2"] is not None and math.isfinite(r2["err2"])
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


def test_weights_relative_floor_caps_spread():
    """The relative floor keeps the Fisher-Rao weights w=1/(q*g) finite, spread bounded by 1/floor^2."""
    torch.set_default_dtype(torch.float64)
    rel_floor = 1e-3
    stepper = _stepper(ConstParticle(0.5), MockBath(const=1.0), weight_rel_floor=rel_floor)

    class _P:  # minimal double exposing q = exp(log_prob) and g = fit_quantity
        def __init__(self, q, g):
            self._logq, self._g = q.log(), g

        def get_log_prob(self, y):
            return self._logq

        def fit_quantity(self, rho, y):
            return self._g

    q = torch.ones(6)
    g = torch.tensor([0.0, 1e-12, 1e-9, 1e-6, 1e-3, 1.0])  # q*g spans ~12 orders, including zero
    w = stepper._weights(_P(q, g), rho_s=None, y=None)
    assert torch.isfinite(w).all() and (w > 0).all()
    assert (w.max() / w.min()).item() <= 1.0 / rel_floor**2 + 1e-6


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


def _eta_particle(seed=0, Ns=64):
    """A prepared massive-boson LearnedParticle with the eta/scale channel live (learn_eta=True)."""
    torch.manual_seed(seed)
    p = LearnedParticle(
        num_rho=0,
        mass=2.0,
        is_boson=True,
        temperature=1.0,
        dofs=1,
        generator_kwargs=dict(n_dist=5, **GEN_KWARGS),
    )
    rho_s = torch.zeros(Ns, 0)
    p.prepare(rho_s)
    return p, rho_s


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
