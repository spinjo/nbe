from functools import partial

import pytest
import torch

from beans.mlp import MLP
from beans.particle import LearnedParticle, ParticleState

GEN_KWARGS = dict(conc_mean=2, conc_std=5, rate_mean=1, rate_std=1, num_laggauss=32)
TINY_MLP = partial(MLP, hidden_channels=8, hidden_layers=2, activation="tanh")


def _particle(n_dist=5, mass=0.0, is_boson=True, seed=0, **kwargs):
    """A detbal-like particle with the direct-params (num_rho=0) net."""
    torch.manual_seed(seed)
    return LearnedParticle(
        num_rho=0,
        mass=mass,
        is_boson=is_boson,
        temperature=1.0,
        dofs=1,
        generator_kwargs=dict(n_dist=n_dist, **GEN_KWARGS),
        **kwargs,
    )


def _prepared(particle, Ns):
    """prepare() at the single control point and return per-sample (rho, y, mass_T, eta_equi)."""
    rho_cp = torch.zeros(1, particle.num_rho)
    particle.prepare(rho_cp)
    rho = rho_cp.expand(Ns, -1)
    y = torch.linspace(0.05, 6.0, Ns)
    return rho, y, *particle.natgrad_constants(rho)


def _theta(particle):
    return {n: p for n, p in particle.named_parameters() if p.requires_grad}


# --- per-sample forward: y^2*f, with eta trained via the correction channel ---


@pytest.mark.parametrize("mass", [0.0, 1.0])
@pytest.mark.parametrize("is_boson", [True, False])
def test_forward_matches_y2_get_f(is_boson, mass):
    """The pure per-sample forward returns y^2*f, matching the stateful y^2 * get_f(y) -- all four
    statistics/mass corners (no normalization divisor: f<=1 is automatic for fermions)."""
    particle = _particle(n_dist=8, mass=mass, is_boson=is_boson)
    rho, y, *consts = _prepared(particle, Ns=32)  # consts = (mass_T, eta_equi)

    out = torch.func.vmap(particle)(rho, y, *consts)
    ref = y**2 * particle.get_f(y.unsqueeze(0)).squeeze(0)
    assert out.shape == y.shape
    torch.testing.assert_close(out, ref)


def test_forward_is_pure_no_cache_leak():
    """forward reads no prepared state: garbage in particle._state / .mass leaves it unchanged
    (the per-sample constants arrive as explicit args, not via the prepared state)."""
    particle = _particle(n_dist=5)
    rho, y, *consts = _prepared(particle, Ns=8)
    before = torch.func.vmap(particle)(rho, y, *consts)

    na = particle.generator.generator.num_params
    particle._state = ParticleState(
        torch.randn(3, na), torch.rand(3, 1), torch.rand(3), torch.rand(3)
    )
    particle.mass = torch.rand(3)

    after = torch.func.vmap(particle)(rho, y, *consts)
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
    rho, y, *consts = _prepared(particle, Ns=12)
    theta = _theta(particle)
    assert list(theta) == ["net.generator_params"]

    def fn(th, *args_s):
        return torch.func.functional_call(particle, th, args_s)

    grads, _ = torch.func.vmap(torch.func.grad_and_value(fn), in_dims=(None, 0, 0, 0, 0))(
        theta, rho, y, *consts
    )
    J = grads["net.generator_params"]  # (Ns, 1 + Na)
    assert J[:, 0].abs().sum() > 0  # eta-correction channel is used
    assert J[:, 1:].abs().sum() > 0  # generator channels


def test_eta_channel_used_through_mlp():
    """y2f through a real MLP head (force_mlp): the eta-correction channel (final-layer row 0) carries
    gradient -- it scales y^2*f."""
    particle = _particle(n_dist=4, force_mlp=True, net=TINY_MLP)
    rho, y, *consts = _prepared(particle, Ns=8)
    theta = _theta(particle)

    def fn(th, *args_s):
        return torch.func.functional_call(particle, th, args_s)

    grads, _ = torch.func.vmap(torch.func.grad_and_value(fn), in_dims=(None, 0, 0, 0, 0))(
        theta, rho, y, *consts
    )
    last = f"net.mlp.{len(particle.net.mlp) - 1}"  # final Linear: row 0 feeds the eta channel
    assert grads[f"{last}.weight"][:, 0, :].abs().sum() > 0  # eta channel
    assert grads[f"{last}.weight"][:, 1:, :].abs().sum() > 0  # generator channels


def test_op_value_and_jac_on_real_particle(get_flat_funcs):
    """PerSampleJacobian over the real forward: values == fit_quantity (y^2*f), J == vmap(grad)."""
    from beans.natgrad import PerSampleJacobian

    particle = _particle(n_dist=5)
    rho, y, *consts = _prepared(particle, Ns=12)
    theta, flatten, unflatten = get_flat_funcs(particle)

    def fn(th, *args_s):
        return torch.func.functional_call(particle, th, args_s)

    op = PerSampleJacobian(fn, theta, (rho, y, *consts), flatten, unflatten)
    values, J = op.value_and_jac()
    torch.testing.assert_close(values, particle.fit_quantity(rho, y), rtol=0, atol=0)

    grads = torch.func.vmap(torch.func.grad(fn), in_dims=(None, 0, 0, 0, 0))(theta, rho, y, *consts)
    torch.testing.assert_close(J, grads["net.generator_params"], rtol=0, atol=0)


@pytest.mark.parametrize("mass", [0.0, 1.0])
@pytest.mark.parametrize("is_boson", [True, False])
def test_natgrad_steps_decrease_loss(is_boson, mass):
    """Real natgrad steps on the y^2*f objective reduce the fixed-grid loss, for every statistics/mass
    corner. eta is trained jointly (the eta channel is in theta); convergence quality is the e2e's job."""
    from beans.natgrad import GramEighSolver, NaturalGradientOptimizer

    particle = _particle(n_dist=6, mass=mass, is_boson=is_boson, seed=2)
    rho_cp = torch.zeros(1, particle.num_rho)
    Ns = 256
    y = torch.linspace(0.05, 6.0, Ns)
    rho = rho_cp.expand(Ns, -1)

    particle.prepare(rho_cp)
    target = particle.equilibrium_y2f(y)  # params-independent, computed once

    def loss():
        with torch.no_grad():
            particle.prepare(rho_cp)  # refresh _state to the live params (get_f reads the cache)
            pred = y**2 * particle.get_f(y.unsqueeze(0)).squeeze(0)
            return 0.5 * ((pred - target) ** 2).sum().item()

    def closure():
        particle.prepare(rho_cp)
        return [(rho, y, target, None)]

    opt = NaturalGradientOptimizer(
        [particle], solver=GramEighSolver(rcond=1e-12), lr=1.0, step_control="line_search"
    )
    loss0 = loss()
    for _ in range(12):
        opt.step(closure)
    assert loss() < 0.9 * loss0  # decreasing (mechanics); convergence quality is the e2e's job
    assert particle.get_eta_density().item() > 0  # eta stays physical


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
    rho_cp = torch.zeros(1, particle.num_rho)
    with pytest.raises(AssertionError):
        particle.natgrad_constants(rho_cp)  # not prepared

    particle.prepare(torch.zeros(2, particle.num_rho))
    with pytest.raises(AssertionError):
        particle.natgrad_constants(rho_cp)  # two control points
