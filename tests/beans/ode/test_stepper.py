"""ODEStepper: integrate a known analytic constant-step ODE + the B=Ns prerequisite."""

import math

import pytest
import torch

from beans.natgrad import NaturalGradientOptimizer
from beans.ode import EulerTarget, FixedStep, ODEStepper, ParameterTrajectory
from beans.particle import LearnedParticle

from .conftest import ConstParticle, MockBath

GEN_KWARGS = dict(conc_mean=2, conc_std=5, rate_mean=1, rate_std=1, num_laggauss=32)


def test_stepper_integrates_constant_ode():
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    g0, c, dlogx, N, Ns = 0.5, 2.0, 0.1, 5, 8

    toy = ConstParticle(g0)
    bath = MockBath(const=c)
    opt = NaturalGradientOptimizer([toy], step_control="line_search")
    rho0 = torch.zeros(1, 0)
    stepper = ODEStepper(
        toy,
        bath,
        opt,
        EulerTarget(),
        rho0=rho0,
        batchsize=Ns,
        nsamples=4,
        max_iters=10,
        patience=2,
        tol=1e-12,
        weighting=True,
    )
    traj = ParameterTrajectory(toy)
    ctrl = FixedStep(dlogx)

    logx = 0.0
    toy.set_logx(logx)
    toy.prepare(rho0.expand(Ns, -1))
    traj.snapshot(logx)

    for _ in range(N):
        logx_new = logx + ctrl.next_dlogx()
        res = stepper.run_step(logx, logx_new)
        assert res["converged"]

        # one history record per Picard iteration; val == min redchi2 over them
        hist = res["history"]
        assert len(hist) == res["iters"]
        for e in hist:
            assert {"iter", "redchi2", "loss", "grad_norm", "step_scale"} <= set(e)
            assert math.isfinite(e["redchi2"]) and e["loss"] is not None
            assert e["grad_norm"] is None  # line_search exposes no metric_norm_sq
        assert min(e["redchi2"] for e in hist) == pytest.approx(res["val"], abs=1e-9)

        traj.snapshot(logx_new)
        logx = logx_new

    # exact Euler integration of dg/dlogx = const
    assert toy.theta.item() == pytest.approx(g0 + N * dlogx * c, abs=1e-6)
    for k, lxi in enumerate(traj.logxs):
        assert traj._snaps[lxi]["theta"].item() == pytest.approx(g0 + k * dlogx * c, abs=1e-6)

    traj.restore_nearest(2 * dlogx, rho0)
    assert toy.theta.item() == pytest.approx(g0 + 2 * dlogx * c, abs=1e-6)


def test_stepper_two_species_independent():
    """Two species integrate independently to g0_k + N*dlogx*c_k via the positional batch<->particle map."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    (g0A, g0B), (cA, cB), dlogx, N, Ns = (0.5, 1.5), (2.0, -1.0), 0.1, 4, 8

    toyA, toyB = ConstParticle(g0A), ConstParticle(g0B)
    particles = [toyA, toyB]
    bath = MockBath(const=[cA, cB])
    opt = NaturalGradientOptimizer(particles, step_control="line_search")
    rho0 = torch.zeros(1, 0)
    stepper = ODEStepper(
        particles,
        bath,
        opt,
        EulerTarget(),
        rho0=rho0,
        batchsize=Ns,
        nsamples=4,
        max_iters=10,
        patience=2,
        tol=1e-12,
        weighting=True,
    )

    logx = 0.0
    for p in particles:
        p.set_logx(logx)
        p.prepare(rho0.expand(Ns, -1))
    ctrl = FixedStep(dlogx)
    for _ in range(N):
        logx_new = logx + ctrl.next_dlogx()
        res = stepper.run_step(logx, logx_new)
        assert res["converged"]
        logx = logx_new

    assert toyA.theta.item() == pytest.approx(g0A + N * dlogx * cA, abs=1e-6)
    assert toyB.theta.item() == pytest.approx(g0B + N * dlogx * cB, abs=1e-6)


def test_weights_relative_floor_caps_spread():
    """Relative std floor keeps inverse-std weights finite, spread bounded by 1/weight_rel_floor."""
    torch.set_default_dtype(torch.float64)
    toy = ConstParticle(0.5)
    opt = NaturalGradientOptimizer([toy], step_control="line_search")
    rel_floor = 1e-3
    stepper = ODEStepper(
        toy,
        MockBath(const=1.0),
        opt,
        EulerTarget(),
        rho0=torch.zeros(1, 0),
        batchsize=8,
        nsamples=4,
        max_iters=1,
        patience=1,
        weighting=True,
        weight_rel_floor=rel_floor,
    )
    # degenerate std spanning ~12 orders, including exact zero
    std = torch.tensor([0.0, 1e-12, 1e-9, 1e-6, 1e-3, 1.0])
    w = stepper._weights(std)
    assert torch.isfinite(w).all() and (w > 0).all()
    assert (w.max() / w.min()).item() <= 1.0 / rel_floor + 1e-6

    stepper.weighting = False
    assert stepper._weights(std) is None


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
