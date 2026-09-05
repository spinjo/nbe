import pytest
import torch

from beans.natgrad import PerSampleJacobian
from beans.particle import ParticleState

from ...conftest import TINY_MLP, direct_particle
from .conftest import functional_forward, named_theta, per_sample_grads


def _particle(n_dist=5, seed=0, **kwargs):
    torch.manual_seed(seed)
    return direct_particle(n_dist=n_dist, **kwargs)


def _prepared(particle, Ns):
    """prepare() at the single control point; returns (condition, y, mass_T, eta_equi)."""
    condition_cp = torch.zeros(1, particle.condition_dim)
    particle.prepare(condition_cp)
    condition = condition_cp.expand(Ns, -1)
    y = torch.linspace(0.05, 6.0, Ns)
    return condition, y, *particle.natgrad_constants(condition)


@pytest.mark.parametrize("mass", [0.0, 1.0])
@pytest.mark.parametrize("is_boson", [True, False])
def test_forward_matches_y2_get_f(is_boson, mass):
    """The pure per-sample forward returns y^2*f, matching the stateful y^2 * get_f(y) -- all four
    statistics/mass corners (no normalization divisor: f<=1 is automatic for fermions)."""
    particle = _particle(n_dist=8, mass=mass, is_boson=is_boson)
    condition, y, *consts = _prepared(particle, Ns=32)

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

    na = particle.generator.mixture.num_params
    particle._state = ParticleState(
        torch.randn(3, na), torch.rand(3, 1), torch.rand(3), torch.rand(3), False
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
    theta = named_theta(particle)
    grads = per_sample_grads(particle, args)

    fn = functional_forward(particle)

    def F(th):
        return torch.func.vmap(lambda *args_s: fn(th, *args_s))(*args)

    jac = torch.func.jacrev(F)(theta)
    for n in theta:
        torch.testing.assert_close(grads[n], jac[n])


@pytest.mark.parametrize("is_boson", [True, False])
def test_eta_channel_has_nonzero_jacobian(is_boson):
    """The eta-correction channel carries gradient (so eta is trainable): both the _DirectParams eta
    column (index 0) and the generator columns of d(y^2 f)/dtheta are non-zero."""
    particle = _particle(n_dist=5, is_boson=is_boson)
    args = _prepared(particle, Ns=12)
    assert list(named_theta(particle)) == ["net.generator_params"]

    J = per_sample_grads(particle, args)["net.generator_params"]  # (Ns, 1 + Na)
    assert J[:, 0].abs().sum() > 0  # eta-correction channel is used
    assert J[:, 1:].abs().sum() > 0  # generator channels


def test_corr_and_shape_channels_both_gradient_through_mlp():
    """y2f through a real MLP head: corr = log_norm(params) - log(n_dist) is derived from every
    logit channel (index 0 of each (n_dist, 3) triplet), not a separate row -- so the logit channels
    (feeding corr and the mixture shape) and the rate/conc channels all carry gradient."""
    particle = _particle(n_dist=4, force_mlp=True, net=TINY_MLP)
    args = _prepared(particle, Ns=8)
    grads = per_sample_grads(particle, args)

    last = f"net.mlp.{len(particle.net.mlp) - 1}"  # final Linear: out_channels = 3*n_dist rows
    w = grads[f"{last}.weight"]  # (Ns, 3*n_dist, in_channels)
    assert w[:, 0::3, :].abs().sum() > 0  # logit channels
    assert w[:, 1::3, :].abs().sum() > 0  # rate channels
    assert w[:, 2::3, :].abs().sum() > 0  # conc channels


def test_op_values_and_j_on_real_particle():
    """PerSampleJacobian over the real forward: values == fit_quantity (y^2*f), J == vmap(grad)."""
    particle = _particle(n_dist=5)
    args = _prepared(particle, Ns=12)
    op = PerSampleJacobian(functional_forward(particle), named_theta(particle), args)

    condition, y = args[0], args[1]
    torch.testing.assert_close(op.values, particle.fit_quantity(condition, y), rtol=0, atol=0)
    grads = per_sample_grads(particle, args)
    torch.testing.assert_close(op.J, grads["net.generator_params"], rtol=0, atol=0)


def test_natgrad_constants_guards():
    """natgrad_constants needs a prepared cache at exactly one control point."""
    particle = _particle()
    condition_cp = torch.zeros(1, particle.condition_dim)
    with pytest.raises(AssertionError):
        particle.natgrad_constants(condition_cp)  # not prepared

    particle.prepare(torch.zeros(2, particle.condition_dim))
    with pytest.raises(AssertionError):
        particle.natgrad_constants(condition_cp)  # two control points
