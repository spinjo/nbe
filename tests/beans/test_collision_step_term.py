"""Bath.get_collision_step_term: per-outer-sample step term y_s^2*(C/H) + MC std."""

import torch

from beans.bath import Bath, CollisionTerm
from beans.particle import EquilibriumParticle, LearnedParticle

GEN_KWARGS = dict(conc_mean=2, conc_std=5, rate_mean=1, rate_std=1, num_laggauss=32)


class _ConstAmpCollision(CollisionTerm):
    """Constant positive amplitude; keeps the real get_Lambda (so equilibrium -> 0)."""

    amp = 1.0

    def get_amplitude(self, p):
        s = p[..., 0, 0]  # (Ns, N) shape carrier
        return self.amp * torch.ones_like(s), torch.zeros_like(s)


class _PosLambdaCollision(_ConstAmpCollision):
    """Force Lambda = +1 so integrand = det >= 0."""

    def get_Lambda(self, p):
        o = torch.ones(p.shape[:-2], dtype=p.dtype, device=p.device)  # (Ns, N)
        return o, o, torch.zeros_like(o)


class _MockBath(Bath):
    """Single self-process (0,0)<->(0,0) bath with a mock collision term."""

    def __init__(self, particles, collision_cls=_ConstAmpCollision):
        super().__init__(particles, mP=1e10, mass0=1.0, use_gpu=False)
        proc = collision_cls(idxs_in=(0, 0), idxs_out=(0, 0), particles=particles)
        self.process_list = [proc]
        self.process_list_by_particle = {0: [proc]}


def _learned_particle(mass=0.0, is_boson=True, n_dist=8):
    return LearnedParticle(
        num_rho=0,
        mass=mass,
        is_boson=is_boson,
        temperature=1.0,
        dofs=1,
        generator_kwargs=dict(n_dist=n_dist, **GEN_KWARGS),
    )


def test_shapes_and_finite():
    """step_term/std/c_over_h are (Ns,), finite, std > 0."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    ns, nsamples = 8, 64

    p = _learned_particle()
    bath = _MockBath([p])
    p.prepare(torch.zeros(ns, p.num_rho))  # B = Ns
    y1, _ = p.sample(1)  # (Ns, 1)

    out = bath.get_collision_step_term(y1, nsamples)

    for t in (out.step_term, out.std, out.c_over_h):
        assert t.shape == (ns,)
        assert torch.isfinite(t).all()
    assert (out.std > 0).all()


def test_sign_and_y2_factor():
    """Lambda=+1, amp>0 => c_over_h>=0; step_term == y_s^2 * c/H."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    ns, nsamples = 8, 64

    p = _learned_particle()
    bath = _MockBath([p], collision_cls=_PosLambdaCollision)
    p.prepare(torch.zeros(ns, p.num_rho))
    y1, _ = p.sample(1)

    out = bath.get_collision_step_term(y1, nsamples)

    assert (out.c_over_h >= 0).all()
    assert (out.c_over_h > 0).any()  # non-trivial
    torch.testing.assert_close(out.step_term, y1.reshape(-1) ** 2 * out.c_over_h, rtol=0, atol=0)


def test_x0_noop_at_equilibrium():
    """Exact equilibrium fermion => detailed balance => Lambda=0 => step_term~0."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    ns, nsamples = 8, 256

    p = EquilibriumParticle(mass=1.0, is_boson=False, temperature=1.0, dofs=1)
    bath = _MockBath([p])
    p.prepare(torch.zeros(ns, 0))  # B = Ns
    y1, _ = p.sample(1)  # (Ns, 1)

    out = bath.get_collision_step_term(y1, nsamples)

    assert torch.isfinite(out.step_term).all()
    # collision must be negligible vs the g = y^2 * f_eq scale
    g_scale = (y1.reshape(-1) ** 2 * p.get_f(y1).reshape(-1)).abs().max()
    assert out.step_term.abs().max() < 1e-6 * g_scale


def test_breakdown_shapes_and_split():
    """gain/loss/net (+ stds, hubble) are (Ns,), finite; net == gain - loss exactly; Lambda_mns=0 -> loss=0."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    ns, nsamples = 8, 64

    p = _learned_particle()
    bath = _MockBath([p], collision_cls=_PosLambdaCollision)
    p.prepare(torch.zeros(ns, p.num_rho))  # B = Ns
    y1, _ = p.sample(1)

    bd = bath.get_collision_breakdown(y1, nsamples)

    for t in (bd.gain, bd.loss, bd.net, bd.gain_std, bd.loss_std, bd.net_std, bd.hubble):
        assert t.shape == (ns,)
        assert torch.isfinite(t).all()
    assert (bd.gain_std > 0).all() and (bd.hubble > 0).all()
    torch.testing.assert_close(bd.net, bd.gain - bd.loss, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(bd.loss, torch.zeros_like(bd.loss), rtol=0, atol=0)  # Lambda_mns = 0


def test_breakdown_detailed_balance():
    """Exact equilibrium fermion => gain == loss within MC, net negligible against either."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    ns, nsamples = 8, 256

    p = EquilibriumParticle(mass=1.0, is_boson=False, temperature=1.0, dofs=1)
    bath = _MockBath([p])
    p.prepare(torch.zeros(ns, 0))  # B = Ns
    y1, _ = p.sample(1)

    bd = bath.get_collision_breakdown(y1, nsamples)

    assert (bd.gain > 0).all() and (bd.loss > 0).all()
    torch.testing.assert_close(bd.gain, bd.loss, rtol=1e-3, atol=0)  # detailed balance
    assert bd.net.abs().max() < 1e-3 * bd.gain.max()  # net = gain - loss is the small residual
