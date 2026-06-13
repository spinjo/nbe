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
    """prepare() at the single control point and return per-sample (rho, y, *consts)."""
    rho_cp = torch.zeros(1, particle.num_rho)
    particle.prepare(rho_cp)
    rho = rho_cp.expand(Ns, -1)
    y = torch.linspace(0.05, 6.0, Ns)
    return rho, y, *particle.natgrad_constants(rho)


def _theta(particle):
    return {n: p for n, p in particle.named_parameters() if p.requires_grad}


# --- density-path per-sample contract ---


@pytest.mark.parametrize("mass", [0.0, 1.0])
@pytest.mark.parametrize("is_boson", [True, False])
def test_density_matches_particle_log_prob(is_boson, mass):
    """The pure density path agrees with the particle's own stateful exp(get_log_prob(y)) --
    all four statistics/mass corners (fermion goes through q/norm)."""
    particle = _particle(n_dist=8, mass=mass, is_boson=is_boson)
    rho, y, *_ = _prepared(particle, Ns=32)

    density = particle.density(rho, y)
    particle_density = particle.get_log_prob(y.unsqueeze(0)).exp().squeeze(0)
    assert density.shape == y.shape
    torch.testing.assert_close(density, particle_density)


def test_per_sample_grads_equal_j_alpha():
    """d forward/d generator_params == the closed-form mixture Jacobian J_alpha (identity VJP through
    _DirectParams' expand), evaluated at the same mass_T."""
    particle = _particle(n_dist=5)
    Ns = 12
    rho, y, mass_T, eta_bare = _prepared(particle, Ns)
    theta = _theta(particle)
    assert list(theta) == ["net.generator_params"]

    def fn(th, rho_s, y_s, m_s, e_s):
        return torch.func.functional_call(particle, th, (rho_s, y_s, m_s, e_s))

    grads, p_hat = torch.func.vmap(torch.func.grad_and_value(fn), in_dims=(None, 0, 0, 0, 0))(
        theta, rho, y, mass_T, eta_bare
    )
    J = grads["net.generator_params"]

    def prob_alpha(gen_params, y_s, m_s):  # the pure mixture density, sans the net
        return particle.generator.log_prob(gen_params, y_s, m_s).exp()

    params = particle.net.generator_params.detach()
    J_alpha, p_ref = torch.func.vmap(torch.func.grad_and_value(prob_alpha), in_dims=(None, 0, 0))(
        params, y, mass_T
    )
    torch.testing.assert_close(p_hat, p_ref, rtol=0, atol=0)
    torch.testing.assert_close(J, J_alpha, rtol=0, atol=0)


@pytest.mark.parametrize("mass", [0.0, 1.0])
@pytest.mark.parametrize("force_mlp", [False, True])
def test_per_sample_grads_match_jacrev(force_mlp, mass):
    """vmap(grad(forward)) == brute-force jacrev of the batched map (the chain rule J_alpha @ Jtheta)."""
    particle = _particle(
        n_dist=4, mass=mass, force_mlp=force_mlp, net=TINY_MLP if force_mlp else None
    )
    Ns = 9
    args = _prepared(particle, Ns)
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


def test_forward_is_pure_no_cache_leak():
    """forward reads no prepared state: garbage in particle._state / .mass leaves it unchanged
    (the per-sample eta_bare arrives as an explicit arg, not via the prepared state)."""
    particle = _particle(n_dist=5)
    rho, y, mass_T, eta_bare = _prepared(particle, Ns=8)
    before = torch.func.vmap(particle)(rho, y, mass_T, eta_bare)

    na = particle.generator.generator.num_params
    particle._state = ParticleState(
        torch.randn(3, na), torch.rand(3, 1), torch.rand(3), torch.rand(3)
    )
    particle.mass = torch.rand(3)

    after = torch.func.vmap(particle)(rho, y, mass_T, eta_bare)
    torch.testing.assert_close(after, before, rtol=0, atol=0)


def test_unfrozen_eta_split_and_zero_jacobian():
    """freeze_eta=False: forward uses params[1:]; the eta-correction channel is split off and not
    used by the density (dynamic eta is passed in), so its theta-directions get exactly zero J
    columns. The channel stays on the net for the future ODE mode (PLAN.md)."""
    particle = _particle(n_dist=4, force_mlp=True, freeze_eta=False, net=TINY_MLP)
    Ns = 8
    rho, y, mass_T, eta_bare = _prepared(particle, Ns)

    def prob_alpha(gen_params, y_s, m_s):
        return particle.generator.log_prob(gen_params, y_s, m_s).exp()

    params_full = particle.net(rho)  # (Ns, 1 + Na)
    ref = torch.func.vmap(prob_alpha)(params_full[:, 1:], y, mass_T)
    out = torch.func.vmap(particle)(rho, y, mass_T, eta_bare)
    torch.testing.assert_close(out, ref)

    theta = _theta(particle)

    def fn(th, *args_s):
        return torch.func.functional_call(particle, th, args_s)

    grads, _ = torch.func.vmap(torch.func.grad_and_value(fn), in_dims=(None, 0, 0, 0, 0))(
        theta, rho, y, mass_T, eta_bare
    )
    last = f"net.mlp.{len(particle.net.mlp) - 1}"  # final Linear: row 0 feeds only the eta channel
    assert (grads[f"{last}.weight"][:, 0, :] == 0).all()
    assert (grads[f"{last}.bias"][:, 0] == 0).all()
    assert grads[f"{last}.weight"][:, 1:, :].abs().sum() > 0


def test_op_value_and_jac_on_real_particle(get_flat_funcs):
    """Boson PerSampleJacobian (no shared divisor): values == density, J == J_alpha."""
    from beans.natgrad import PerSampleJacobian

    particle = _particle(n_dist=5)
    Ns = 12
    rho, y, mass_T, eta_bare = _prepared(particle, Ns)
    theta, flatten, unflatten = get_flat_funcs(particle)

    def fn(th, *args_s):
        return torch.func.functional_call(particle, th, args_s)

    op = PerSampleJacobian(fn, theta, (rho, y, mass_T, eta_bare), flatten, unflatten)
    values, J = op.value_and_jac()
    torch.testing.assert_close(values, particle.density(rho, y), rtol=0, atol=0)

    def prob_alpha(gen_params, y_s, m_s):
        return particle.generator.log_prob(gen_params, y_s, m_s).exp()

    J_alpha = torch.func.vmap(torch.func.grad(prob_alpha), in_dims=(None, 0, 0))(
        particle.net.generator_params.detach(), y, mass_T
    )
    torch.testing.assert_close(J, J_alpha, rtol=0, atol=0)


# --- fermion density operator (shared norm divisor: p = q/norm) ---


def _fermion_op(particle, args, get_flat_funcs):
    from beans.natgrad import PerSampleJacobian

    theta, flatten, unflatten = get_flat_funcs(particle)

    def fn(th, *args_s):
        return torch.func.functional_call(particle, th, args_s)

    shared = particle.natgrad_shared(args[0])
    assert shared is not None
    op = PerSampleJacobian(fn, theta, args, flatten, unflatten, shared=shared)
    return op, fn, shared, theta, flatten, unflatten


@pytest.mark.parametrize("mass", [0.0, 1.0])
def test_fermion_op_matches_jacrev_of_normalized_density(get_flat_funcs, mass):
    """The shared-divisor product rule in value_and_jac == jacrev straight through q(theta)/norm(theta);
    values == density."""
    particle = _particle(n_dist=4, mass=mass, is_boson=False)
    Ns = 10
    args = _prepared(particle, Ns)
    op, fn, shared, theta, *_ = _fermion_op(particle, args, get_flat_funcs)

    values, J = op.value_and_jac()
    torch.testing.assert_close(values, particle.density(args[0], args[1]))

    def P(th):  # reverse-AD through the whole composite -- no manual product rule
        return torch.func.vmap(lambda *a: fn(th, *a))(*args) / shared(th)

    jac = torch.func.jacrev(P)(theta)
    J_ref = torch.cat([jac[n].reshape(Ns, -1) for n in theta], dim=-1)
    torch.testing.assert_close(J, J_ref)


def test_fermion_adjoint_identity_and_matvec_consistency(get_flat_funcs):
    """<Jv, u> == <v, J^T u> through the shared divisor; matvec/rmatvec agree with the assembled J."""
    particle = _particle(n_dist=4, is_boson=False)
    Ns = 8
    args = _prepared(particle, Ns)
    op, _, _, theta, flatten, unflatten = _fermion_op(particle, args, get_flat_funcs)

    torch.manual_seed(1)
    Np = sum(p.numel() for p in theta.values())
    v, u = torch.randn(Np), torch.randn(Ns)
    Jv = op.matvec(unflatten(v))
    JTu = flatten(op.rmatvec(u))
    torch.testing.assert_close((Jv * u).sum(), (v * JTu).sum())

    J = op.assemble()
    torch.testing.assert_close(Jv, J @ v)
    torch.testing.assert_close(JTu, J.T @ u)


# --- dynamic eta (the kappa fix) ---


@pytest.mark.parametrize("mass", [0.0, 1.0])
def test_fermion_get_f_is_bounded(mass):
    """f = f_bare/(1+f_bare) <= 1 for any generator state (Pauli exclusion), at the dynamic eta."""
    particle = _particle(n_dist=8, mass=mass, is_boson=False, seed=3)
    particle.prepare(torch.zeros(1, 0))
    g = torch.linspace(1e-3, 12.0, 400)
    f = particle.get_f(g.unsqueeze(0)).squeeze(0)
    assert (f >= 0).all() and (f <= 1.0).all()


@pytest.mark.parametrize("mass", [0.0, 1.0])
@pytest.mark.parametrize("is_boson", [True, False])
def test_dynamic_eta_normalizes_f_to_eta_equi(is_boson, mass):
    """prepare() sets the amplitude so the reconstructed f normalizes to eta_equi: eta_phys =
    eta_bare*norm -> eta_equi (boson: norm==1 trivially). Iterating prepare() at fixed params
    reaches the implicit fixed point eta_bare = eta_equi/norm -- this is what drives kappa -> 1."""
    particle = _particle(n_dist=8, mass=mass, is_boson=is_boson, seed=1)
    rho0 = torch.zeros(1, 0)
    for _ in range(10):  # iterate the per-step rescale at fixed params
        particle.prepare(rho0)
    norm = 1.0 if is_boson else particle.norm
    eta_phys = particle.eta_density * norm
    torch.testing.assert_close(
        eta_phys, particle.equilibrium_partner.eta_density, rtol=1e-5, atol=0
    )


def test_fermion_natgrad_steps_decrease_loss():
    """A few real natgrad steps on a fermion reduce the density loss (mechanics, not convergence
    quality -- the fixed-grid toy stalls; the detbal e2e smoke covers convergence + kappa). The
    closure re-prepares each step, as the real detbal loop does, so the dynamic eta re-rescales."""
    from beans.natgrad import AssembledSVDSolver, NaturalGradientOptimizer

    particle = _particle(n_dist=5, is_boson=False)
    rho_cp = torch.zeros(1, particle.num_rho)
    particle.prepare(rho_cp)
    Ns = 64
    y = torch.linspace(0.05, 6.0, Ns)
    rho = rho_cp.expand(Ns, -1)
    target = particle.equilibrium_density(y.unsqueeze(0)).squeeze(0)

    def loss():
        with torch.no_grad():
            return 0.5 * ((particle.density(rho, y) - target) ** 2).sum().item()

    def closure():
        particle.prepare(rho_cp)  # re-rescale the dynamic eta
        return [(rho, y, target, None)]

    opt = NaturalGradientOptimizer(
        [particle],
        direction="gauss_newton",
        solver=AssembledSVDSolver(),
        lr=1.0,
        step_control="line_search",
    )
    loss0 = loss()
    for _ in range(8):
        opt.step(closure)
    assert (
        loss() < 0.9 * loss0
    )  # decreasing; the fixed-grid toy stalls well above 0 (see docstring)


def test_natgrad_constants_guards():
    """natgrad_constants needs a prepared cache at exactly one control point."""
    particle = _particle()
    rho_cp = torch.zeros(1, particle.num_rho)
    with pytest.raises(AssertionError):
        particle.natgrad_constants(rho_cp)  # not prepared

    particle.prepare(torch.zeros(2, particle.num_rho))
    with pytest.raises(AssertionError):
        particle.natgrad_constants(rho_cp)  # two control points
