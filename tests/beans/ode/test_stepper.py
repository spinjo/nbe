"""ODEStepper: analytic ODE integration, the plateau-accept Picard exit, FSAL old-node, CN 2nd order."""

import math

import pytest
import torch

from beans.natgrad import NaiveEighSolver, NaturalGradientOptimizer
from beans.ode import CrankNicolson, FixedStep, ImplicitEuler, ODEStepper, ParameterTrajectory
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


def test_prime_sr_momentum_smoke():
    """Np-space PRIME-SR as the stepping inner step (step_control=none) + reset_momentum_per_step:
    run_step returns finite results and populates parameter-space (Np) PRIME-SR history; a second step
    (momentum reset at its top) also runs."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    toy = ConstParticle(0.5)
    Np = sum(p.numel() for p in toy.parameters() if p.requires_grad)  # = 1
    opt = NaturalGradientOptimizer(
        [toy],
        direction="gauss_newton",
        solver=NaiveEighSolver(rcond=1e-12),
        lr=0.3,
        step_control="none",
        use_momentum=True,
        momentum_mode="prime_sr",
    )
    stepper = ODEStepper(
        [toy],
        LinearBath(toy, lam=1.0),
        opt,
        ImplicitEuler(),
        rho0=torch.zeros(1, 0),
        batchsize=8,
        nsamples=4,
        max_iters=12,
        reset_momentum_per_step=True,
    )
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))

    res = stepper.run_step(0.0, 0.1)
    assert math.isfinite(res["val"]) and res["iters"] >= 1
    assert opt._prime_sr._U_prev[0] is not None
    assert opt._prime_sr._U_prev[0].shape[0] == Np  # parameter-space history, not Ns

    res2 = stepper.run_step(0.1, 0.2)  # momentum reset at the top, then repopulated
    assert math.isfinite(res2["val"])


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
    logx = 0.0
    for _ in range(n_steps):
        res = stepper.run_step(logx, logx + h, old_node=node)
        assert res["converged"], f"linear ODE step did not converge ({res['flag']})"
        if res["node"] is not None:
            node = res["node"]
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
