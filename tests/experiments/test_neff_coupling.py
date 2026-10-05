"""The energy-flux coupling: the committed flux a bath reads off the fit change by quadrature."""

import pytest
import torch

from beans.ode import FrozenSolution, IntegratorScheme
from experiments.neff.coupling import EnergyFluxCoupling, replay_moment
from experiments.telemetry import StepRecorder
from tests.beans.ode.conftest import ConstParticle, LinearBath, make_stepper
from tests.experiments.conftest import RecordingTelemetry


class MomentParticle(ConstParticle):
    """rho == the fitted g itself, so the moment is linear and the source is in closed form."""

    def get_energy_density(self):
        return self.theta[0].detach().expand(self._rho.shape[0]).clone()


class RecordingBath(EnergyFluxCoupling, LinearBath):
    """LinearBath coupled on species 0, keeping every pushed source."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pushed = []

    def coupling_source_ips(self):
        return (0,)

    def set_coupling_source(self, sources):
        self.pushed.append({ip: q.clone() for ip, q in sources.items()})


def _run(scheme, lam=0.5, dlogx=0.1, old_solutions=None, dlogx_prevs=None, record=False, **picard):
    torch.manual_seed(0)
    toy = MomentParticle(1.0)
    bath = RecordingBath(toy, lam=lam)
    recorder = StepRecorder(RecordingTelemetry(), bath, meters=(bath.attempt_stats,))
    over = {"observer": recorder} if record else {}
    stepper = make_stepper(toy, bath, scheme=scheme, picard=picard, **over)
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))
    g_minus = float(toy.theta[0])
    res = stepper.run_step(0.0, dlogx, old_solutions=old_solutions, dlogx_prevs=dlogx_prevs)
    return toy, bath, stepper, g_minus, res


def test_replay_returns_live_moment_theta_untouched():
    toy = MomentParticle(1.3)
    condition = torch.zeros(1, 0).expand(5, -1)
    toy.set_logx(0.0)
    toy.prepare(condition)
    params = {n: t.detach().clone() for n, t in toy.named_parameters()}
    live = toy.get_energy_density().clone()
    rho = replay_moment(toy, condition, params, ())
    assert torch.equal(rho, live)
    assert torch.equal(toy.theta.detach(), params["theta"])
    other = {"theta": params["theta"] * 2.0}
    assert torch.allclose(replay_moment(toy, condition, other, ()), 2.0 * live)
    assert torch.equal(toy.theta.detach(), params["theta"])


def test_iterate_zero_flux_seed():
    """BDF2 seeds the old slope, not its negative; with no history the predictor is g_minus."""
    h, h_prev = 0.1, 0.08
    prev = MomentParticle(0.6)  # g_{n-1}
    carry = [FrozenSolution({n: t.detach().clone() for n, t in prev.named_parameters()}, ())]
    _, bath, _, g_minus, _ = _run(
        IntegratorScheme("bdf2"),
        dlogx=h,
        old_solutions=[carry],
        dlogx_prevs=[h_prev],
        max_iters=1,
        cap_commits=True,
    )
    w = h / h_prev
    a, b, c = (1 + w) ** 2 / (1 + 2 * w), -(w**2) / (1 + 2 * w), (1 + w) / (1 + 2 * w)
    history = a * g_minus + b * 0.6
    assert float(bath.pushed[0][0][0]) == pytest.approx((history - g_minus) / (c * h), rel=1e-10)

    _, bath, _, _, _ = _run(IntegratorScheme("implicit_euler"), max_iters=1, cap_commits=True)
    assert float(bath.pushed[0][0].abs().max()) == 0.0


def test_committed_source_is_committed_step_moment():
    h = 0.05
    toy, bath, stepper, g_minus, res = _run(IntegratorScheme("implicit_euler"), lam=0.5, dlogx=h)
    assert res["flag"] in ("healthy", "noop")
    g_live = float(toy.theta[0])
    q = bath.pushed[-1][0]
    assert q.shape == (8,) and float(q.std()) == 0.0
    assert float(q[0]) == pytest.approx((g_live - g_minus) / h, rel=1e-10)
    assert float(q[0]) == pytest.approx(0.5 * g_live, rel=1e-6)


def test_row_spread_separates_uniform_from_conditional():
    toy, bath, stepper, g_minus, _ = _run(IntegratorScheme("implicit_euler"), record=True)
    assert stepper.observer.tel.step["drift_E_spread"] is not None
    rho_minus = torch.full((8,), g_minus)
    bath._snapshots = {0: (rho_minus, None, None)}
    stats = bath.attempt_stats(stepper)
    live = float(toy.theta[0])
    assert stats["drift_E_max"] == pytest.approx(abs(live - g_minus) / abs(g_minus), rel=1e-10)
    assert stats["drift_E_spread"] == 0.0
    varied = rho_minus + torch.linspace(-0.1, 0.1, 8)
    drho = live - varied
    bath._snapshots = {0: (varied, None, None)}
    assert bath.attempt_stats(stepper)["drift_E_spread"] == pytest.approx(
        float((drho - drho.mean()).abs().max() / drho.mean().abs()), rel=1e-10
    )


def test_history_hoist_follows_condition_rows():
    """Q differences a live rho against hoisted ones; the rehoist keys on tensor identity."""
    torch.manual_seed(0)
    toy = MomentParticle(1.0)
    bath = RecordingBath(toy, lam=0.5)
    picard = {"fixed_iters": 4, "max_iters": 4}
    scheme = IntegratorScheme("implicit_euler")
    stepper = make_stepper(toy, bath, scheme=scheme, picard=picard)
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))
    hoists = []
    real_hoist = bath._hoist

    def counting_hoist(*a, **kw):
        hoists.append(1)
        return real_hoist(*a, **kw)

    bath._hoist = counting_hoist
    assert stepper.run_step(0.0, 0.1)["iters"] == 4
    assert len(hoists) == 1  # a prior with no axes is not redrawn, so one hoist per attempt

    h = 0.1
    toy = MomentParticle(1.0)
    bath = RecordingBath(toy, lam=0.5)
    stepper = make_stepper(toy, bath, scheme=scheme)
    toy.set_logx(0.0)
    rows_a = torch.linspace(0.0, 1.0, 8).reshape(8, 1)
    rows_b = torch.linspace(2.0, 3.0, 8).reshape(8, 1)
    toy.prepare(rows_a)
    frozen = ([{n: t.detach().clone() for n, t in toy.named_parameters()}], [()])
    history = (None, None, None, None)

    bath.before_assemble(stepper, rows_a, h, frozen, history, it=0)
    assert bath._snap_condition is rows_a
    hoisted_a = bath._snapshots[0][0]
    bath.before_assemble(stepper, rows_a, h, frozen, history, it=1)
    assert bath._snapshots[0][0] is hoisted_a

    toy.prepare(rows_b)
    bath.before_assemble(stepper, rows_b, h, frozen, history, it=2)
    assert bath._snap_condition is rows_b
    assert bath.pushed[-1][0].shape == (8,)
    assert bool(torch.isfinite(bath.pushed[-1][0]).all())
