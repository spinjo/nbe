"""Committed step term handed to the bath (Bath.set_committed_step_term): the semi-implicit scheme
solves for g_target, so the flux it COMMITS is s_eff = s - kappa*(g_target - g_live), not the live
term s. Guards the closed form at a warm start, the fixed-point identity s_eff == s, and that the
hook stays silent without Patankar."""

import pytest
import torch

from beans.natgrad import NaturalGradientOptimizer
from beans.ode import ImplicitEuler, ODEStepper

from .conftest import ConstParticle, LinearBath, MockBath


class _RecordingBath:
    """Wraps a bath double and records every committed term pushed back by the stepper."""

    def __init__(self, inner):
        self._inner = inner
        self.pushed = []

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def set_committed_step_term(self, ip, y, step_term):
        self.pushed.append((ip, step_term.clone()))


class _PatankarLinearBath(LinearBath):
    """LinearBath with its own-leg relaxation rate declared: dg/dlogx = lam*g -> kappa = -lam."""

    def get_collision_step_term(self, y, nsamples, ip=0, accumulate=1, for_training=True):
        st = super().get_collision_step_term(y, nsamples, ip=ip, accumulate=accumulate)
        return st._replace(kappa=-self.lam * torch.ones_like(y))


def _stepper(particles, bath, **over):
    opt = NaturalGradientOptimizer(particles, step_control="line_search")
    kw = dict(
        condition0=torch.zeros(1, 0),
        batchsize=8,
        nsamples=4,
        max_iters=50,
        chi2_acc=1.2,
        eta_plateau=0.05,
        plateau_patience=3,
    )
    kw.update(over)
    return ODEStepper(particles, bath, opt, ImplicitEuler(), **kw)


def _prep(particles, Ns=8):
    for p in particles:
        p.set_logx(0.0)
        p.prepare(torch.zeros(1, 0).expand(Ns, -1))


def test_committed_term_is_patankar_damped_at_warm_start():
    """First iterate: g_live == g_minus, so implicit Euler gives g_target - g_minus = h*s/(1+h*kappa)
    and the committed flux is exactly s/(1+h*kappa) -- the factor the un-damped live term overstates
    a coupled sector's transfer by."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    g0, s, kappa, dlogx = 0.7, 2.0, 5.0e3, 0.1  # h*kappa = 500
    toy = ConstParticle(g0)
    bath = _RecordingBath(MockBath(const=s, std=1e-6, kappa=kappa))
    stepper = _stepper([toy], bath)
    _prep([toy])
    stepper.run_step(0.0, dlogx)
    assert bath.pushed  # the hook fired
    first = bath.pushed[0][1]
    assert float(first.min()) == pytest.approx(s / (1.0 + dlogx * kappa), rel=1e-12)


def test_committed_term_equals_live_term_at_the_fixed_point():
    """At the Picard fixed point g_target == g_live, so s_eff == s: F1 changes the PATH, never the
    solution. Checked on the linear bath, whose fixed point the solve reaches to machine precision."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    toy = ConstParticle(1.0)
    bath = _RecordingBath(_PatankarLinearBath(toy, lam=-0.5))
    stepper = _stepper([toy], bath)
    _prep([toy])
    stepper.run_step(0.0, 0.2)
    last_s_eff = float(bath.pushed[-1][1].max())
    assert last_s_eff == pytest.approx(-0.5 * toy.theta.item(), rel=1e-6)


def test_no_committed_push_without_patankar():
    """kappa unset (or use_patankar off) -> the scheme is explicit in the own-leg term, the live term
    IS the committed one and the hook must stay silent rather than push a duplicate."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    toy = ConstParticle(0.7)
    bath = _RecordingBath(MockBath(const=2.0, std=1e-6, kappa=None))
    _prep([toy])
    _stepper([toy], bath).run_step(0.0, 0.1)
    assert bath.pushed == []
    toy2 = ConstParticle(0.7)
    bath2 = _RecordingBath(MockBath(const=2.0, std=1e-6, kappa=5.0e3))
    _prep([toy2])
    _stepper([toy2], bath2, use_patankar=False).run_step(0.0, 0.1)
    assert bath2.pushed == []
