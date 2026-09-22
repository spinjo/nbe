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
    """LinearBath that declares its coupled species and keeps every pushed source."""

    def __init__(self, *args, coupled=(0,), **kwargs):
        super().__init__(*args, **kwargs)
        self.coupled = coupled
        self.pushed = []

    def coupling_source_ips(self):
        return self.coupled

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


def test_replay_returns_the_live_moment_and_leaves_theta_untouched():
    """The replay reads a snapshot's moment and restores the optimizer's own tensors bit for bit."""
    toy = MomentParticle(1.3)
    condition = torch.zeros(1, 0).expand(5, -1)
    toy.set_logx(0.0)
    toy.prepare(condition)
    params = {n: t.detach().clone() for n, t in toy.named_parameters()}
    live = toy.get_energy_density().clone()
    rho = replay_moment(toy, condition, params, ())
    assert torch.equal(rho, live)
    assert torch.equal(toy.theta.detach(), params["theta"])
    other = {"theta": params["theta"] * 2.0}  # a different snapshot reads its own value
    assert torch.allclose(replay_moment(toy, condition, other, ()), 2.0 * live)
    assert torch.equal(toy.theta.detach(), params["theta"])


def test_iterate_zero_is_seeded_with_the_old_slope_not_its_negative():
    """At iterate 0 the source is the scheme's own old slope, not its negative."""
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


def test_the_self_start_rung_seeds_a_zero_flux():
    """With no history the predictor is g_minus itself, so the step opens debiting nothing."""
    _, bath, _, _, _ = _run(IntegratorScheme("implicit_euler"), max_iters=1, cap_commits=True)
    assert float(bath.pushed[0][0].abs().max()) == 0.0


def test_the_committed_source_is_the_moment_of_the_step_the_scheme_commits():
    """The pushed source is the committed step term's moment, up to the solve residual."""
    h = 0.05
    toy, bath, stepper, g_minus, res = _run(IntegratorScheme("implicit_euler"), lam=0.5, dlogx=h)
    assert res["flag"] in ("healthy", "noop")
    g_live = float(toy.theta[0])
    q = bath.pushed[-1][0]
    assert q.shape == (8,) and float(q.std()) == 0.0  # one value per control point
    assert float(q[0]) == pytest.approx((g_live - g_minus) / h, rel=1e-10)
    assert float(q[0]) == pytest.approx(0.5 * g_live, rel=1e-6)  # the committed slope


def test_the_row_spread_separates_a_uniform_transfer_from_a_conditional_one():
    """drift_E_spread reads 0 for a uniform fit change and the row width for a per-row one."""
    toy, bath, stepper, g_minus, _ = _run(IntegratorScheme("implicit_euler"), record=True)
    assert stepper.observer.tel.step["drift_E_spread"] is not None  # the recorder reads the bath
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


def test_an_uncoupled_bath_is_never_pushed_a_source():
    """A bath that declares no coupled species pays for no moments at all."""
    torch.manual_seed(0)
    toy = MomentParticle(1.0)
    bath = RecordingBath(toy, lam=0.5, coupled=())
    stepper = make_stepper(toy, bath)
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))
    assert stepper.run_step(0.0, 0.1)["usable"]
    assert bath.pushed == [] and bath._snapshots == {}


def test_moving_control_points_rehoist_the_history_snapshots():
    """On a conditional march the iterate's rows are not begin_attempt's, and Q differences
    a live rho against the hoisted ones -- so the hoist has to follow the rows or every entry of Q
    would subtract a different control point."""
    h = 0.1
    toy = MomentParticle(1.0)
    bath = RecordingBath(toy, lam=0.5)
    stepper = make_stepper(toy, bath, scheme=IntegratorScheme("implicit_euler"))
    toy.set_logx(0.0)

    # a per-row moment, so a stale hoist cannot hide behind a constant
    rows_a = torch.linspace(0.0, 1.0, 8).reshape(8, 1)
    rows_b = torch.linspace(2.0, 3.0, 8).reshape(8, 1)
    toy.prepare(rows_a)
    frozen = ([{n: t.detach().clone() for n, t in toy.named_parameters()}], [()])
    history = (None, None, None, None)

    bath.begin_attempt(stepper, rows_a, frozen, history)
    assert bath._snap_condition is rows_a
    hoisted_a = bath._snapshots[0][0].clone()

    # same rows: no rebuild, and the snapshot tensor is the very one begin_attempt made
    bath.before_assemble(stepper, rows_a, h, history, it=0)
    assert bath._snap_condition is rows_a
    assert torch.equal(bath._snapshots[0][0], hoisted_a)

    # new rows: rebuilt at them, and the pushed source is finite and shaped per row
    toy.prepare(rows_b)
    bath.before_assemble(stepper, rows_b, h, history, it=1)
    assert bath._snap_condition is rows_b
    assert bath.pushed[-1][0].shape == (8,)
    assert bool(torch.isfinite(bath.pushed[-1][0]).all())


def test_no_condition_axes_means_one_hoist_per_attempt():
    """`sample_condition` hands back a fresh condition0.expand() object on every call, and the
    rehoist keys on tensor IDENTITY -- so an unconditional march that redrew would re-replay the
    whole history every iterate for bit-identical numbers. The stepper skips the redraw when the
    prior has no axes, which keeps the object stable and the hoist single."""
    torch.manual_seed(0)
    toy = MomentParticle(1.0)
    bath = RecordingBath(toy, lam=0.5)
    stepper = make_stepper(
        toy,
        bath,
        scheme=IntegratorScheme("implicit_euler"),
        picard={"fixed_iters": 4, "max_iters": 4},
    )
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))

    hoists = []
    real_hoist = bath._hoist

    def counting_hoist(*a, **kw):
        hoists.append(1)
        return real_hoist(*a, **kw)

    bath._hoist = counting_hoist
    res = stepper.run_step(0.0, 0.1)
    assert res["iters"] == 4
    assert len(hoists) == 1, f"re-hoisted {len(hoists)}x on a march with no condition axes"
