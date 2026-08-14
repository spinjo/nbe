from functools import partial

import pytest
import torch

from beans.mlp import MLP
from beans.particle import LearnedParticle, ParticleState

GEN_KWARGS = dict(conc_mean=2, conc_std=5, rate_mean=1, rate_std=1, num_quad=32)
TINY_MLP = partial(MLP, hidden_channels=8, hidden_layers=2, activation="tanh")


def _particle(n_dist=5, mass=0.0, is_boson=True, seed=0, **kwargs):
    """A detbal-like particle with the direct-params (condition_dim=0) net."""
    torch.manual_seed(seed)
    return LearnedParticle(
        condition_dim=0,
        mass=mass,
        is_boson=is_boson,
        temperature=1.0,
        dofs=1,
        generator_kwargs=dict(n_dist=n_dist, **GEN_KWARGS),
        **kwargs,
    )


def _prepared(particle, Ns):
    """prepare() at the single control point and return per-sample (condition, y, mass_T, eta_equi)."""
    condition_cp = torch.zeros(1, particle.condition_dim)
    particle.prepare(condition_cp)
    condition = condition_cp.expand(Ns, -1)
    y = torch.linspace(0.05, 6.0, Ns)
    return condition, y, *particle.natgrad_constants(condition)


def _theta(particle):
    return {n: p for n, p in particle.named_parameters() if p.requires_grad}


# --- per-sample forward: y^2*f, with eta trained via the correction channel ---


@pytest.mark.parametrize("mass", [0.0, 1.0])
@pytest.mark.parametrize("is_boson", [True, False])
def test_forward_matches_y2_get_f(is_boson, mass):
    """The pure per-sample forward returns y^2*f, matching the stateful y^2 * get_f(y) -- all four
    statistics/mass corners (no normalization divisor: f<=1 is automatic for fermions)."""
    particle = _particle(n_dist=8, mass=mass, is_boson=is_boson)
    condition, y, *consts = _prepared(particle, Ns=32)  # consts = (mass_T, eta_equi)

    out = torch.func.vmap(particle)(condition, y, *consts)
    ref = y**2 * particle.get_f(y.unsqueeze(0)).squeeze(0)
    assert out.shape == y.shape
    torch.testing.assert_close(out, ref)


def test_forward_is_pure_no_cache_leak():
    """forward reads no prepared state: garbage in particle._state / .mass leaves it unchanged
    (the per-sample constants arrive as explicit args, not via the prepared state)."""
    particle = _particle(n_dist=5)
    condition, y, *consts = _prepared(particle, Ns=8)
    before = torch.func.vmap(particle)(condition, y, *consts)

    na = particle.generator.generator.num_params
    particle._state = ParticleState(
        torch.randn(3, na), torch.rand(3, 1), torch.rand(3), torch.rand(3)
    )
    particle.mass = torch.rand(3)

    after = torch.func.vmap(particle)(condition, y, *consts)
    torch.testing.assert_close(after, before, rtol=0, atol=0)


@pytest.mark.parametrize("mass", [0.0, 1.0])
@pytest.mark.parametrize("force_mlp", [False, True])
def test_forward_grads_match_jacrev(force_mlp, mass):
    """vmap(grad(forward)) == brute-force jacrev of the batched map (the chain rule J_alpha @ Jtheta
    through the net), for the direct-params and MLP heads."""
    particle = _particle(
        n_dist=4, mass=mass, force_mlp=force_mlp, net=TINY_MLP if force_mlp else None
    )
    args = _prepared(particle, Ns=9)
    theta = _theta(particle)

    def fn(th, *args_s):
        return torch.func.functional_call(particle, th, args_s)

    grads, _ = torch.func.vmap(torch.func.grad_and_value(fn), in_dims=(None, 0, 0, 0, 0))(
        theta, *args
    )

    def F(th):
        return torch.func.vmap(lambda *a: fn(th, *a))(*args)

    jac = torch.func.jacrev(F)(theta)
    for n in theta:
        torch.testing.assert_close(grads[n], jac[n])


@pytest.mark.parametrize("is_boson", [True, False])
def test_eta_channel_has_nonzero_jacobian(is_boson):
    """The eta-correction channel carries gradient (so eta is trainable): both the _DirectParams eta
    column (index 0) and the generator columns of d(y^2 f)/dtheta are non-zero."""
    particle = _particle(n_dist=5, is_boson=is_boson)
    condition, y, *consts = _prepared(particle, Ns=12)
    theta = _theta(particle)
    assert list(theta) == ["net.generator_params"]

    def fn(th, *args_s):
        return torch.func.functional_call(particle, th, args_s)

    grads, _ = torch.func.vmap(torch.func.grad_and_value(fn), in_dims=(None, 0, 0, 0, 0))(
        theta, condition, y, *consts
    )
    J = grads["net.generator_params"]  # (Ns, 1 + Na)
    assert J[:, 0].abs().sum() > 0  # eta-correction channel is used
    assert J[:, 1:].abs().sum() > 0  # generator channels


def test_corr_and_shape_channels_both_gradient_through_mlp():
    """y2f through a real MLP head (force_mlp): corr = log_norm(params) - log(n_dist) is DERIVED from
    every logit channel (index 0 of each (n_dist, 3) triplet), not a separate row -- both the logit
    channels (feeding corr AND the mixture shape via log_softmax) and the rate/conc channels carry
    gradient through the loss."""
    particle = _particle(n_dist=4, force_mlp=True, net=TINY_MLP)
    condition, y, *consts = _prepared(particle, Ns=8)
    theta = _theta(particle)

    def fn(th, *args_s):
        return torch.func.functional_call(particle, th, args_s)

    grads, _ = torch.func.vmap(torch.func.grad_and_value(fn), in_dims=(None, 0, 0, 0, 0))(
        theta, condition, y, *consts
    )
    last = f"net.mlp.{len(particle.net.mlp) - 1}"  # final Linear: out_channels = 3*n_dist rows
    w = grads[f"{last}.weight"]  # (Ns, 3*n_dist, in_channels)
    assert w[:, 0::3, :].abs().sum() > 0  # logit channels
    assert w[:, 1::3, :].abs().sum() > 0  # rate channels
    assert w[:, 2::3, :].abs().sum() > 0  # conc channels


def test_op_value_and_jac_on_real_particle(get_flat_funcs):
    """PerSampleJacobian over the real forward: values == fit_quantity (y^2*f), J == vmap(grad)."""
    from beans.natgrad import PerSampleJacobian

    particle = _particle(n_dist=5)
    condition, y, *consts = _prepared(particle, Ns=12)
    theta, flatten, unflatten = get_flat_funcs(particle)

    def fn(th, *args_s):
        return torch.func.functional_call(particle, th, args_s)

    op = PerSampleJacobian(fn, theta, (condition, y, *consts), unflatten)
    values, J = op.value_and_jac()
    torch.testing.assert_close(values, particle.fit_quantity(condition, y), rtol=0, atol=0)

    grads = torch.func.vmap(torch.func.grad(fn), in_dims=(None, 0, 0, 0, 0))(
        theta, condition, y, *consts
    )
    torch.testing.assert_close(J, grads["net.generator_params"], rtol=0, atol=0)


@pytest.mark.parametrize("mass", [0.0, 1.0])
def test_fermion_get_f_is_bounded(mass):
    """f = f_bare/(1+f_bare) <= 1 for any generator/eta state (Pauli exclusion)."""
    particle = _particle(n_dist=8, mass=mass, is_boson=False, seed=3)
    particle.prepare(torch.zeros(1, 0))
    g = torch.linspace(1e-3, 12.0, 400)
    f = particle.get_f(g.unsqueeze(0)).squeeze(0)
    assert (f >= 0).all() and (f <= 1.0).all()


def test_natgrad_constants_guards():
    """natgrad_constants needs a prepared cache at exactly one control point."""
    particle = _particle()
    condition_cp = torch.zeros(1, particle.condition_dim)
    with pytest.raises(AssertionError):
        particle.natgrad_constants(condition_cp)  # not prepared

    particle.prepare(torch.zeros(2, particle.condition_dim))
    with pytest.raises(AssertionError):
        particle.natgrad_constants(condition_cp)  # two control points
