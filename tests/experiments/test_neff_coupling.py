"""The energy-flux coupling: the committed flux a bath reads off the fit change by quadrature."""

import pytest
import torch

from beans.ode import FrozenSolution, IntegratorScheme
from experiments.neff.coupling import EnergyFluxCoupling
from tests.beans.ode.conftest import ConstParticle, LinearBath, make_stepper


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


def _run(scheme, lam=0.5, dlogx=0.1, old_solutions=None, dlogx_prevs=None, **picard):
    torch.manual_seed(0)
    toy = MomentParticle(1.0)
    bath = RecordingBath(toy, lam=lam)
    stepper = make_stepper(toy, bath, scheme=scheme, picard=picard)
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))
    g_minus = float(toy.theta[0])
    res = stepper.run_step(0.0, dlogx, old_solutions=old_solutions, dlogx_prevs=dlogx_prevs)
    return toy, bath, stepper, g_minus, res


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
