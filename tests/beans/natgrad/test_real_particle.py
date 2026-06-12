from functools import partial

import pytest
import torch

from beans.mlp import MLP
from beans.particle import LearnedParticle

GEN_KWARGS = dict(conc_mean=2, conc_std=5, rate_mean=1, rate_std=1, num_laggauss=32)
TINY_MLP = partial(MLP, hidden_channels=8, hidden_layers=2, activation="tanh")


def _particle(n_dist=5, mass=0.0, is_boson=True, seed=0, **kwargs):
    """A detbal-like massless boson with the direct-params (num_rho=0) net."""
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


def test_density_matches_particle_log_prob():
    """The pure vmapped forward agrees with the particle's own stateful boson density exp(get_log_prob(y))."""
    particle = _particle(n_dist=8)
    rho, y, *_ = _prepared(particle, Ns=32)

    density = particle.density(rho, y)
    particle_density = particle.get_log_prob(y.unsqueeze(0)).exp().squeeze(0)
    assert density.shape == y.shape
    torch.testing.assert_close(density, particle_density)


def test_per_sample_grads_equal_j_alpha():
    """d forward/d generator_params == the closed-form mixture Jacobian J_alpha (identity VJP through
    _DirectParams' expand), evaluated at the same mass_T -- the migrated assemble()==J_alpha property."""
    particle = _particle(n_dist=5)
    Ns = 12
    rho, y, mass_T, eta_equi = _prepared(particle, Ns)
    theta = _theta(particle)
    assert list(theta) == ["net.generator_params"]

    def fn(th, rho_s, y_s, m_s, e_s):
        return torch.func.functional_call(particle, th, (rho_s, y_s, m_s, e_s))

    grads, p_hat = torch.func.vmap(torch.func.grad_and_value(fn), in_dims=(None, 0, 0, 0, 0))(
        theta, rho, y, mass_T, eta_equi
    )
    J = grads["net.generator_params"]

    def prob_alpha(gen_params, y_s, m_s):  # the old head's pure density, sans the net
        return particle.generator.log_prob_params(gen_params, y_s, m_s).exp()

    params = particle.net.generator_params.detach()
    J_alpha, p_ref = torch.func.vmap(torch.func.grad_and_value(prob_alpha), in_dims=(None, 0, 0))(
        params, y, mass_T
    )
    torch.testing.assert_close(p_hat, p_ref, rtol=0, atol=0)
    torch.testing.assert_close(J, J_alpha, rtol=0, atol=0)


@pytest.mark.parametrize("force_mlp", [False, True])
def test_per_sample_grads_match_jacrev(force_mlp):
    """vmap(grad(forward)) == brute-force jacrev of the batched map (the chain rule that was J_alpha @ Jtheta)."""
    particle = _particle(n_dist=4, force_mlp=force_mlp, net=TINY_MLP if force_mlp else None)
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
    """forward reads no cache/buffer state: garbage in the prepared buffers leaves it unchanged."""
    particle = _particle(n_dist=5)
    rho, y, mass_T, eta_equi = _prepared(particle, Ns=8)
    before = torch.func.vmap(particle)(rho, y, mass_T, eta_equi)

    gen = particle.generator
    gen.generator.params = torch.randn(3, gen.generator.num_params)
    gen.mass_T = torch.rand(3, 1)
    particle.eta_density = torch.rand(3)
    particle.mass = torch.rand(3)

    after = torch.func.vmap(particle)(rho, y, mass_T, eta_equi)
    torch.testing.assert_close(after, before, rtol=0, atol=0)


def test_unfrozen_eta_split_and_zero_jacobian():
    """freeze_eta=False: density uses params[1:]; the eta channel's θ-directions get exactly zero J columns."""
    particle = _particle(n_dist=4, force_mlp=True, freeze_eta=False, net=TINY_MLP)
    Ns = 8
    rho, y, mass_T, eta_equi = _prepared(particle, Ns)

    def prob_alpha(gen_params, y_s, m_s):
        return particle.generator.log_prob_params(gen_params, y_s, m_s).exp()

    params_full = particle.net(rho)  # (Ns, 1 + Na)
    ref = torch.func.vmap(prob_alpha)(params_full[:, 1:], y, mass_T)
    out = torch.func.vmap(particle)(rho, y, mass_T, eta_equi)
    torch.testing.assert_close(out, ref)

    theta = _theta(particle)

    def fn(th, *args_s):
        return torch.func.functional_call(particle, th, args_s)

    grads, _ = torch.func.vmap(torch.func.grad_and_value(fn), in_dims=(None, 0, 0, 0, 0))(
        theta, rho, y, mass_T, eta_equi
    )
    last = f"net.mlp.{len(particle.net.mlp) - 1}"  # final Linear: row 0 feeds only the eta channel
    assert (grads[f"{last}.weight"][:, 0, :] == 0).all()
    assert (grads[f"{last}.bias"][:, 0] == 0).all()
    assert grads[f"{last}.weight"][:, 1:, :].abs().sum() > 0


def test_op_value_and_jac_on_real_particle(get_flat_funcs):
    """PerSampleJacobian wired exactly as the optimizer does it: values == density, J == J_alpha."""
    from beans.natgrad import PerSampleJacobian

    particle = _particle(n_dist=5)
    Ns = 12
    rho, y, mass_T, eta_equi = _prepared(particle, Ns)
    theta, flatten, unflatten = get_flat_funcs(particle)

    def fn(th, *args_s):
        return torch.func.functional_call(particle, th, args_s)

    op = PerSampleJacobian(fn, theta, (rho, y, mass_T, eta_equi), flatten, unflatten)
    values, J = op.value_and_jac()
    torch.testing.assert_close(values, particle.density(rho, y), rtol=0, atol=0)

    def prob_alpha(gen_params, y_s, m_s):
        return particle.generator.log_prob_params(gen_params, y_s, m_s).exp()

    J_alpha = torch.func.vmap(torch.func.grad(prob_alpha), in_dims=(None, 0, 0))(
        particle.net.generator_params.detach(), y, mass_T
    )
    torch.testing.assert_close(J, J_alpha, rtol=0, atol=0)


def test_guards():
    """Parity scope: the natgrad contract rejects fermion and massive; fermion forward raises."""
    fermion = _particle(is_boson=False)
    rho_cp = torch.zeros(1, fermion.num_rho)
    fermion.prepare(rho_cp)
    with pytest.raises(AssertionError):
        fermion.natgrad_constants(rho_cp)
    with pytest.raises(NotImplementedError):
        fermion(rho_cp[0], torch.tensor(1.0), torch.tensor(0.0), torch.tensor(1.0))

    massive = _particle(mass=1.0)
    massive.prepare(rho_cp)
    with pytest.raises(AssertionError):
        massive.natgrad_constants(rho_cp)
