import pytest
import torch

from beans.natgrad import FunctionSpaceJacobian
from beans.particle import LearnedParticle

GEN_KWARGS = dict(conc_mean=2, conc_std=5, rate_mean=1, rate_std=1, num_laggauss=32)


def _particle(n_dist=5, mass=0.0, is_boson=True, **kwargs):
    """A detbal-like massless boson with the direct-params (num_rho=0) head."""
    return LearnedParticle(
        num_rho=0,
        mass=mass,
        is_boson=is_boson,
        temperature=1.0,
        dofs=1,
        generator_kwargs=dict(n_dist=n_dist, **GEN_KWARGS),
        **kwargs,
    )


def test_head_prob_matches_functional_call():
    """prob(params, y) via functional_call (mass_T=0, per-sample generator.params) matches a hand-written substitution"""
    particle = _particle(n_dist=8)
    head = particle.density_head()
    Ns, Na = 16, particle.net.generator_params.shape[0]
    params = 0.3 * torch.randn(Ns, Na)
    y = torch.linspace(0.2, 4.0, Ns)

    p = head.prob(params, y)
    expected = torch.func.functional_call(
        particle.generator,
        {"generator.params": params, "mass_T": torch.zeros(())},
        (y,),
    ).exp()
    assert p.shape == (Ns,)
    torch.testing.assert_close(p, expected, rtol=0, atol=0)


def test_head_prob_matches_particle_density():
    """The head agrees with the particle's own stateful boson density exp(get_log_prob(y)) (mass_T gap ~1e-30)"""
    particle = _particle(n_dist=8)
    head = particle.density_head()
    particle.prepare(torch.zeros(1, 0))      # particle.params <- generator_params.expand(1, -1)

    Ns = 32
    y = torch.linspace(0.05, 6.0, Ns)
    params_per_sample = particle.net.generator_params.expand(Ns, -1)

    head_density = head.prob(params_per_sample, y)
    particle_density = particle.get_log_prob(y.unsqueeze(0)).exp().squeeze(0)
    torch.testing.assert_close(head_density, particle_density)


def test_prob_and_jac_alpha_shapes_and_dual_mode():
    """prob_and_jac_alpha returns (p_hat (Ns,), J_alpha (Ns, Na)); a scalar grad_and_value reproduces one row"""
    particle = _particle(n_dist=6)
    head = particle.density_head()
    Ns, Na = 12, particle.net.generator_params.shape[0]
    params = 0.3 * torch.randn(Ns, Na)
    y = torch.linspace(0.1, 5.0, Ns)

    p_hat, J_alpha = head.prob_and_jac_alpha(params, y)
    assert p_hat.shape == (Ns,)
    assert J_alpha.shape == (Ns, Na)
    assert torch.isfinite(J_alpha).all()
    torch.testing.assert_close(p_hat, head.prob(params, y))

    s = Ns // 2
    g_s, v_s = torch.func.grad_and_value(head.prob, argnums=0)(params[s], y[s])
    torch.testing.assert_close(g_s, J_alpha[s])
    torch.testing.assert_close(v_s, p_hat[s])


def test_density_head_guards_fermion_and_massive():
    """The head is pure only for the massless boson; the accessor rejects the fermion and massive cases."""
    with pytest.raises(AssertionError):
        _particle(is_boson=False).density_head()         # fermion: params-dependent norm, not pure
    with pytest.raises(AssertionError):
        _particle(mass=1.0).density_head()                # massive: mass_T != 0, transform active


def _build_op(particle, head, Ns, get_flat_funcs):
    """particle.net (_DirectParams aliasing the live generator_params) + real head -> FunctionSpaceJacobian over rho=(Ns, 0)"""
    model = particle.net
    rho = torch.empty(Ns, 0)
    y = torch.linspace(0.2, 4.0, Ns)
    params, flatten, unflatten = get_flat_funcs(model)
    p_hat, J_alpha = head.prob_and_jac_alpha(model(rho), y)
    op = FunctionSpaceJacobian(model, params, rho, J_alpha, flatten, unflatten)
    return op, J_alpha, model, rho, y, flatten


def test_real_head_assemble_equals_j_alpha(get_flat_funcs):
    """One (Na,) param (Np==Na -> identity network VJP) and rho=(Ns, 0): real head's assemble() == J_alpha exactly"""
    particle = _particle(n_dist=5)
    head = particle.density_head()
    Ns, Na = 12, particle.net.generator_params.shape[0]

    op, J_alpha, *_ = _build_op(particle, head, Ns, get_flat_funcs)
    J = op.assemble()
    assert J.shape == (Ns, Na)
    torch.testing.assert_close(J, J_alpha, rtol=0, atol=0)


def test_real_head_assemble_matches_jacrev(get_flat_funcs):
    """Factored assemble() == brute-force autograd Jacobian of F(theta)=head.prob(model(rho),y), through the real head"""
    particle = _particle(n_dist=4)
    head = particle.density_head()
    Ns = 9

    op, _, model, rho, y, flatten = _build_op(particle, head, Ns, get_flat_funcs)
    params = dict(model.named_parameters())

    def F(p):
        alpha = torch.func.functional_call(model, p, (rho,))     # (Ns, Na)
        return head.prob(alpha, y)                                  # (Ns,)

    jac = torch.func.jacrev(F)(params)
    ref = torch.stack([flatten({n: jac[n][s] for n in jac}) for s in range(Ns)])
    torch.testing.assert_close(op.assemble(), ref)
