"""Bath.get_collision_step_term: per-outer-sample step term y_s^2*(C/H) + MC std."""

import pytest
import torch

from beans.particle import EquilibriumParticle

from ..conftest import direct_particle
from .conftest import MockBath, PosLambdaCollision


def test_sign_and_y2_factor():
    """Lambda=+1, amp>0 => c_over_h>=0; step_term == y_s^2 * c/H."""
    torch.manual_seed(0)
    ns, nsamples = 8, 64

    p = direct_particle()
    bath = MockBath([p], cls=PosLambdaCollision)
    p.prepare(torch.zeros(ns, p.condition_dim))
    y1, _ = p.sample(1)

    out = bath.get_collision_step_term(y1, nsamples)

    assert (out.c_over_h >= 0).all()
    assert (out.c_over_h > 0).any()  # non-trivial
    torch.testing.assert_close(out.step_term, y1.reshape(-1) ** 2 * out.c_over_h, rtol=0, atol=0)


def test_accumulate_shapes_and_consistency():
    """accumulate=K on the physics bath: valid shapes/finite, and the accumulated mean agrees with
    the single-chunk mean within a few combined sigma (independent draws of the same estimator)."""
    torch.manual_seed(0)
    ns, nsamples, K = 8, 128, 4

    p = direct_particle()
    bath = MockBath([p], cls=PosLambdaCollision)
    p.prepare(torch.zeros(ns, p.condition_dim))
    y1, _ = p.sample(1)

    torch.manual_seed(1)
    one = bath.get_collision_step_term(y1, nsamples, accumulate=1)
    torch.manual_seed(2)
    many = bath.get_collision_step_term(y1, nsamples, accumulate=K)

    combined = (one.std**2 + many.std**2).sqrt()
    assert ((one.step_term - many.step_term).abs() < 6 * combined).all()
    for t in (many.step_term, many.std, many.c_over_h):
        assert t.shape == (ns,) and torch.isfinite(t).all()


def test_accumulate_one_matches_direct_reduction():
    """accumulate=1 must be byte-identical to the un-accumulated path (same RNG stream)."""
    p = direct_particle()
    bath = MockBath([p], cls=PosLambdaCollision)
    p.prepare(torch.zeros(6, p.condition_dim))
    torch.manual_seed(3)
    y1, _ = p.sample(1)

    torch.manual_seed(7)
    a = bath.get_collision_step_term(y1, 48, accumulate=1)
    torch.manual_seed(7)
    b = bath.get_collision_step_term(y1, 48)  # default accumulate
    torch.testing.assert_close(a.step_term, b.step_term, rtol=0, atol=0)
    torch.testing.assert_close(a.std, b.std, rtol=0, atol=0)


def test_step_term_is_grad_free():
    """The production step term must run under no_grad: with learnable particle params, none of the
    outputs may carry an autograd graph (a retained graph multiplies the march's peak memory)."""
    torch.manual_seed(0)

    p = direct_particle()
    bath = MockBath([p], cls=PosLambdaCollision)
    p.prepare(torch.zeros(4, p.condition_dim))
    y1, _ = p.sample(1)

    out = bath.get_collision_step_term(y1, 32, accumulate=2)
    for t in (out.step_term, out.std, out.c_over_h):
        assert not t.requires_grad and t.grad_fn is None
    for proc in bath.process_list:  # results dict must not pin a graph either
        assert not proc.results["integrand"].requires_grad


def test_x0_noop_at_equilibrium():
    """Exact equilibrium fermion => detailed balance => Lambda=0 => step_term~0."""
    torch.manual_seed(0)
    ns, nsamples = 8, 256

    p = EquilibriumParticle(mass=1.0, is_boson=False, temperature=1.0, dofs=1)
    bath = MockBath([p])
    p.prepare(torch.zeros(ns, 0))  # B = Ns
    y1, _ = p.sample(1)  # (Ns, 1)

    out = bath.get_collision_step_term(y1, nsamples)

    assert torch.isfinite(out.step_term).all()
    # collision must be negligible vs the g = y^2 * f_eq scale
    g_scale = (y1.reshape(-1) ** 2 * p.get_f(y1).reshape(-1)).abs().max()
    assert out.step_term.abs().max() < 1e-6 * g_scale


def test_breakdown_shapes_and_split():
    """gain/loss/net (plus stds) are (Ns,) and finite, net == gain - loss exactly, and
    Lambda_loss=0 -> loss=0."""
    torch.manual_seed(0)
    ns, nsamples = 8, 64

    p = direct_particle()
    bath = MockBath([p], cls=PosLambdaCollision)
    p.prepare(torch.zeros(ns, p.condition_dim))  # B = Ns
    y1, _ = p.sample(1)

    bd, _ = bath.get_collision_breakdown(y1, nsamples)

    for t in (bd.gain, bd.loss, bd.net, bd.gain_std, bd.loss_std, bd.net_std):
        assert t.shape == (ns,)
        assert torch.isfinite(t).all()
    assert (bd.gain_std > 0).all()
    torch.testing.assert_close(bd.net, bd.gain - bd.loss, rtol=1e-12, atol=1e-12)
    # Lambda_loss = 0
    torch.testing.assert_close(bd.loss, torch.zeros_like(bd.loss), rtol=0, atol=0)


def test_breakdown_detailed_balance():
    """Exact equilibrium fermion => gain == loss within MC, net negligible against either."""
    torch.manual_seed(0)
    ns, nsamples = 8, 256

    p = EquilibriumParticle(mass=1.0, is_boson=False, temperature=1.0, dofs=1)
    bath = MockBath([p])
    p.prepare(torch.zeros(ns, 0))  # B = Ns
    y1, _ = p.sample(1)

    bd, _ = bath.get_collision_breakdown(y1, nsamples)

    assert (bd.gain > 0).all() and (bd.loss > 0).all()
    torch.testing.assert_close(bd.gain, bd.loss, rtol=1e-3, atol=0)  # detailed balance
    assert bd.net.abs().max() < 1e-3 * bd.gain.max()  # net = gain - loss is the small residual


class _Amp3Collision(PosLambdaCollision):
    amp = 3.0


@pytest.mark.parametrize("accumulate", [1, 4])
def test_breakdown_per_process_split_sums_to_the_total(accumulate):
    """Per-process net/gain/loss means sum to the total by linearity of the mean at any accumulate,
    and the amp=3 process contributes more than the amp=1 one."""
    ns, nsamples = 6, 64

    p = direct_particle()
    bath = MockBath([p], cls=[PosLambdaCollision, _Amp3Collision])
    p.prepare(torch.zeros(ns, p.condition_dim))
    torch.manual_seed(3)
    y1, _ = p.sample(1)

    torch.manual_seed(11)
    total, per = bath.get_collision_breakdown(y1, nsamples, accumulate=accumulate)

    assert len(per) == 2  # identical index patterns must still yield two distinct keys
    parts = list(per.values())
    for bd in (total, *parts):
        for t in (bd.gain, bd.loss, bd.net, bd.gain_std, bd.loss_std, bd.net_std):
            assert t.shape == (ns,) and torch.isfinite(t).all()
    for field in ("net", "gain", "loss"):
        summed = sum(getattr(b, field) for b in parts)
        torch.testing.assert_close(summed, getattr(total, field), rtol=1e-12, atol=1e-300)
    # amp=3 vs amp=1 (independent MC draws per process, so only an aggregate direction check)
    assert parts[1].gain.sum() > parts[0].gain.sum()
