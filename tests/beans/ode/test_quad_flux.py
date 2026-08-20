"""The coupling source: the committed energy flux a bath reads off the fit change by quadrature,
Q = [rho(fit) - rho(history)]/coef, instead of an MC ratio at a repeated control point."""

import pytest
import torch

from beans.ode import BDF2, CrankNicolson, FrozenSolution, ImplicitEuler
from beans.ode.schemes import SchemeInputs

from .conftest import ConstParticle, LinearBath, make_stepper


class MomentParticle(ConstParticle):
    """rho == the fitted g itself, one value per control point.

    The moment is then the identity and LINEAR in g, so the coupling source is exactly
    (g_live - history)/coef and every claim below is checkable in closed form."""

    def get_energy_density(self):
        return self.theta[0].detach().expand(self._rho.shape[0]).clone()


class RecordingBath(LinearBath):
    """LinearBath that declares species 0 as coupled and keeps every pushed source."""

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


# --- the scheme's half: history and coef, exposed ------------------------------------------------


@pytest.mark.parametrize("scheme", [ImplicitEuler(), BDF2(), CrankNicolson()])
def test_history_weights_reproduce_the_target_the_scheme_builds(scheme):
    """history_weights must name the SAME rung build() takes, on every self-start step too: the
    coupling source is a difference of moments of exactly those snapshots."""
    torch.manual_seed(0)
    n = 6
    g_minus, g_prev, g_prev2 = (torch.randn(n) for _ in range(3))
    step = torch.randn(n)
    live = type("L", (), {"step_term": step, "std": torch.zeros(n), "kappa": None})()
    for prev, prev2 in ((None, None), (g_prev, None), (g_prev, g_prev2)):
        inp = SchemeInputs(
            g_minus,
            live,
            0.1,
            g_prev=prev,
            dlogx_prev=None if prev is None else 0.08,
            g_prev2=prev2,
            dlogx_prev2=None if prev2 is None else 0.07,
        )
        w_m, w_p, w_p2, coef = scheme.history_weights(inp)
        history = w_m * g_minus
        if prev is not None:
            history = history + w_p * g_prev
        if prev2 is not None:
            history = history + w_p2 * g_prev2
        assert torch.allclose(scheme.build(inp).g_target, history + coef * step, atol=1e-12)
        # a consistent scheme reproduces a constant solution exactly
        assert w_m + (w_p if prev is not None else 0.0) + (
            w_p2 if prev2 is not None else 0.0
        ) == pytest.approx(1.0, abs=1e-12)


# --- the stepper's half: the moments and the source ----------------------------------------------


def test_replay_returns_the_live_moment_and_leaves_theta_untouched():
    """The snapshot replay swaps params in place, so it must restore them bit-for-bit -- the natgrad
    parameters it borrows are the same objects the optimizer holds."""
    toy = MomentParticle(1.3)
    bath = RecordingBath(toy, lam=0.5)
    stepper = make_stepper(toy, bath)
    condition = torch.zeros(1, 0).expand(5, -1)
    toy.set_logx(0.0)
    toy.prepare(condition)
    params = {n: t.detach().clone() for n, t in toy.named_parameters()}
    live = toy.get_energy_density().clone()
    rho = stepper._replay_moment(toy, condition, params, ())
    assert torch.equal(rho, live)
    assert torch.equal(toy.theta.detach(), params["theta"])
    # a DIFFERENT snapshot reads its own value, not the live one
    other = {"theta": params["theta"] * 2.0}
    assert torch.allclose(stepper._replay_moment(toy, condition, other, ()), 2.0 * live)
    assert torch.equal(toy.theta.detach(), params["theta"])


def test_iterate_zero_is_seeded_with_the_old_slope_not_its_negative():
    """At iterate 0 theta IS the warm start, so rho(fit) == rho(g_minus) and the general formula
    would return MINUS the scheme's old slope -- a sign error that also inflates the divergence
    guard's baseline. The seed is +stilde_old."""
    h, h_prev = 0.1, 0.08
    prev = MomentParticle(0.6)  # g_{n-1}
    carry = [FrozenSolution({n: t.detach().clone() for n, t in prev.named_parameters()}, ())]
    _, bath, _, g_minus, _ = _run(
        BDF2(), dlogx=h, old_solutions=[carry], dlogx_prevs=[h_prev], max_iters=1, cap_commits=True
    )
    # BDF2 rung: history = a*g_n + b*g_{n-1}, coef = c*h -> seed = (history - g_n)/coef
    w = h / h_prev
    a, b, c = (1 + w) ** 2 / (1 + 2 * w), -(w**2) / (1 + 2 * w), (1 + w) / (1 + 2 * w)
    history = a * g_minus + b * 0.6
    assert float(bath.pushed[0][0][0]) == pytest.approx((history - g_minus) / (c * h), rel=1e-10)


def test_the_self_start_rung_seeds_a_zero_flux():
    """With no history the scheme's own predictor is g_minus itself, so the step opens debiting the
    coupled sink nothing rather than a spurious slope."""
    _, bath, _, _, _ = _run(ImplicitEuler(), max_iters=1, cap_commits=True)
    assert float(bath.pushed[0][0].abs().max()) == 0.0


def test_the_committed_source_is_the_moment_of_the_step_the_scheme_commits():
    """The estimand: g_target = history + coef*s_eff, so [rho(fit) - rho(history)]/coef is s_eff's
    moment up to the solve residual -- and it is that residual, not MC noise, that separates them."""
    h = 0.05
    toy, bath, stepper, g_minus, res = _run(ImplicitEuler(), lam=0.5, dlogx=h)
    assert res["flag"] in ("healthy", "noop")
    g_live = float(toy.theta[0])
    q = bath.pushed[-1][0]
    assert q.shape == (8,) and float(q.std()) == 0.0  # one value per control point
    # implicit Euler: history == g_minus, coef == h
    assert float(q[0]) == pytest.approx((g_live - g_minus) / h, rel=1e-10)
    # ...and that is the committed slope, since the fit converged onto the target
    assert float(q[0]) == pytest.approx(0.5 * g_live, rel=1e-6)


def test_the_row_spread_separates_a_uniform_transfer_from_a_conditional_one():
    """drift_E_spread is what the prior-averaged meters cannot see. MomentParticle's rho is theta
    itself, so a uniform fit change spreads exactly 0 and a per-row one reads its own width."""
    toy, _, stepper, g_minus, _ = _run(ImplicitEuler())
    rho_minus = torch.full((8,), g_minus)
    worst, spread = stepper._row_drift({0: (rho_minus, None, None)})
    live = float(toy.theta[0])
    assert worst == pytest.approx(abs(live - g_minus) / abs(g_minus), rel=1e-10)
    assert spread == 0.0  # every row carries the same theta
    # a history that varies across rows: drho = live - rho_minus is per-row, so the mean hides it
    varied = rho_minus + torch.linspace(-0.1, 0.1, 8)
    drho = live - varied
    _, spread = stepper._row_drift({0: (varied, None, None)})
    assert spread == pytest.approx(
        float((drho - drho.mean()).abs().max() / drho.mean().abs()), rel=1e-10
    )


def test_an_uncoupled_bath_is_never_pushed_a_source():
    """A bath that declares no coupled species pays for no moments at all -- the plain LinearBath
    has no set_coupling_source of its own beyond the base no-op."""
    torch.manual_seed(0)
    toy = MomentParticle(1.0)
    stepper = make_stepper(toy, LinearBath(toy, lam=0.5))
    assert stepper._coupled == []
    toy.set_logx(0.0)
    toy.prepare(torch.zeros(1, 0).expand(8, -1))
    assert stepper.run_step(0.0, 0.1)["usable"]
