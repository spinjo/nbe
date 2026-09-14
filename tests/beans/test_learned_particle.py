import math

import torch

from ..conftest import direct_particle, mlp_particle


def test_prepare_reads_the_live_direct_params():
    """prepare reads the live net.generator_params, so an in-place mutation shows up in the next
    prepared state."""
    particle = direct_particle()
    condition = torch.zeros(1, 0)

    particle.prepare(condition)
    torch.testing.assert_close(  # corr=0 -> eta_bare = eta_equi*exp(0)
        particle.eta_density, particle.equilibrium_partner.eta_density, rtol=0, atol=0
    )
    torch.testing.assert_close(
        particle._state.gen_params, particle.net.generator_params.expand(1, -1), rtol=0, atol=0
    )
    # rate changes under the shift, unlike the shift-invariant softmax weights: witnesses it
    _, _, rate0 = particle.generator.mixture._unpack_params(particle._state.gen_params)
    rate0 = rate0.clone()

    with torch.no_grad():
        particle.net.generator_params.add_(0.5)
    particle.prepare(condition)
    torch.testing.assert_close(
        particle._state.gen_params, particle.net.generator_params.expand(1, -1), rtol=0, atol=0
    )
    _, _, rate1 = particle.generator.mixture._unpack_params(particle._state.gen_params)
    assert not torch.allclose(rate0, rate1)


def test_eta_log_shift_scales_fit_quantity_exactly():
    """A uniform logit shift is softmax-invariant on the mixture shape, so it scales fit_quantity by
    exactly exp(delta)."""
    for is_boson in (True, False):
        torch.manual_seed(2)
        p = direct_particle(mass=1.0, is_boson=is_boson)
        condition = torch.zeros(4, 0)
        p.set_logx(0.0)
        p.prepare(condition)
        y = torch.linspace(0.1, 8, 20).unsqueeze(0).expand(4, -1)
        # f_bare is eta_bare*mixture, pre-Pauli for fermions
        f_bare_old = p._f_bare(y)[0].detach().clone()

        delta = 0.4
        gp = p.net.generator_params
        gp.data.copy_(p.generator.mixture.shift_log_norm(gp.data, delta))
        p.prepare(condition)
        f_bare_new = p._f_bare(y)[0].detach()
        torch.testing.assert_close(f_bare_new, f_bare_old * math.exp(delta), rtol=1e-10, atol=1e-12)


def test_reinit_generator_params_is_seeded_and_reproducible():
    """A retry loop must be reproducible given a seed: the same sub_seed redraws identically, a
    different one lands in a genuinely different basin."""
    p = direct_particle()
    before = p.net.generator_params.detach().clone()

    p.reinit_generator_params(sub_seed=42)
    first = p.net.generator_params.detach().clone()
    assert not torch.allclose(first, before)  # actually redrawn

    p.reinit_generator_params(sub_seed=42)
    torch.testing.assert_close(first, p.net.generator_params.detach(), rtol=0, atol=0)

    p.reinit_generator_params(sub_seed=43)
    assert not torch.allclose(first, p.net.generator_params.detach())


def test_reinit_generator_params_zeroes_corr_and_keeps_parameter_identity():
    """Mirrors __init__'s own contract: corr == 0 right after a reinit, and the Parameter object
    (not just its value) is preserved in place, since a live optimizer holds a reference to it."""
    p = direct_particle()
    gp_before = p.net.generator_params

    p.reinit_generator_params(sub_seed=7)
    assert p.net.generator_params is gp_before  # same object, mutated in place

    corr = p._eta_log_corr(p.net.generator_params)
    torch.testing.assert_close(corr, torch.zeros(()), atol=1e-9, rtol=0)


def test_reinit_generator_params_redraws_an_mlp_head_in_place():
    """An MLP head redraws through the net's own layer reinit, in place, so the optimizer's captured
    Parameter identity survives."""
    particle = mlp_particle()
    live = particle.net.output_layer.weight
    before = live.detach().clone()
    particle.reinit_generator_params(sub_seed=1)
    assert live is particle.net.output_layer.weight
    assert not torch.equal(before, live)
    after = live.detach().clone()
    particle.reinit_generator_params(sub_seed=1)  # same sub-seed -> same draw
    assert torch.equal(after, live)
