import json
import math

import numpy as np
import pytest
import torch

from beans.mlp import MLP
from beans.particle import LearnedParticle, _DirectParams

from ..conftest import GEN_KWARGS, TINY_MLP, direct_particle


def test_zero_condition_dim_builds_direct_parameter():
    """condition_dim=0 -> _DirectParams wrapping one (3*n_dist,) nn.Parameter holding the
    Gamma-mixture logits, rates and concentrations. corr = log_norm(params) - log(n_dist) is derived
    from the logits and zeroed at init (so eta_bare = eta_equi), not a separate parameter."""
    n_dist = 8
    particle = direct_particle(n_dist=n_dist)

    assert isinstance(particle.net, _DirectParams)
    p = particle.net.generator_params
    assert isinstance(p, torch.nn.Parameter)
    assert p.shape == (3 * n_dist,)
    corr = particle._eta_log_corr(p)
    torch.testing.assert_close(corr, torch.zeros(()), atol=1e-9, rtol=0)  # zeroed at init
    assert "net.generator_params" in dict(particle.named_parameters())
    assert not torch.allclose(p, p[0])  # generator components not all identical


def test_prepare_reads_the_live_direct_params():
    """prepare runs through _DirectParams and reflects the current net.generator_params, so an
    in-place mutation is seen on the next prepare. The prepared state's gen_params is the full
    buffer (corr is derived, not a separate channel to strip), and with corr=0 the boson
    eta_density equals the partner's."""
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


def test_boson_sample_and_log_prob_smoke():
    """The direct-params massless-boson path is intact end to end: positive samples, finite
    log_prob."""
    particle = direct_particle()
    condition = torch.zeros(1, 0)
    nsamples = 256

    particle.prepare(condition)
    samples, log_probs = particle.sample(nsamples)
    assert samples.shape == (1, nsamples)
    assert (samples > 0).all()
    assert log_probs.shape == (1, nsamples)
    assert torch.isfinite(log_probs).all()


def test_force_mlp_builds_net_at_zero_condition_dim():
    """force_mlp at condition_dim=0: bias-only MLP head (in_channels=0), no direct param, live
    params read off the net weights. The eta-correction channel is on the net output, so eta is
    trained and no longer equals the partner's."""
    n_dist = 8
    particle = direct_particle(n_dist=n_dist, force_mlp=True, net=TINY_MLP)

    assert particle.force_mlp is True
    assert isinstance(particle.net, MLP)
    assert particle.net._in_channels == 0  # bias-only first layer
    assert not hasattr(particle, "generator_params")
    assert not hasattr(particle, "mlp_const")

    condition = torch.zeros(1, 0)
    particle.prepare(condition)
    assert particle.eta_density.item() > 0  # trained eta amplitude (eta_equi*exp(corr)), positive
    assert particle._state.gen_params.shape == (1, 3 * n_dist)

    # net weights are the live params; skip the empty (H, 0) first-layer weight and mutate the
    # first non-empty one
    _, _, rate0 = particle.generator.mixture._unpack_params(particle._state.gen_params)
    rate0 = rate0.clone()
    live_param = next(p for p in particle.net.parameters() if p.numel() > 0)
    with torch.no_grad():
        live_param.add_(0.5)
    particle.prepare(condition)
    _, _, rate1 = particle.generator.mixture._unpack_params(particle._state.gen_params)
    assert not torch.allclose(rate0, rate1)


def test_positive_condition_dim_still_builds_net():
    """condition_dim>0 keeps the net path working, consuming the raw condition directly."""
    n_dist = 8
    particle = LearnedParticle(
        net=TINY_MLP,
        condition_dim=1,
        mass=0.0,
        is_boson=True,
        temperature=1.0,
        dofs=1,
        generator_kwargs=dict(n_dist=n_dist, **GEN_KWARGS),
    )

    assert isinstance(particle.net, MLP)
    assert particle.net._in_channels == 1
    assert not hasattr(particle, "generator_params")

    condition = torch.zeros(1, 1)
    particle.prepare(condition)
    samples, log_probs = particle.sample(128)
    assert samples.shape == (1, 128)
    assert (samples > 0).all()
    assert torch.isfinite(log_probs).all()


def test_eta_log_shift_scales_fit_quantity_exactly():
    """A uniform logit shift of the direct params scales fit_quantity by exactly exp(delta) for
    both statistics: it is softmax-invariant on the mixture shape, so it factors out of f_bare
    exactly and lands entirely in corr."""
    for is_boson in (True, False):
        torch.manual_seed(2)
        p = direct_particle(mass=1.0, is_boson=is_boson)
        condition = torch.zeros(4, 0)
        p.set_logx(0.0)
        p.prepare(condition)
        y = torch.linspace(0.1, 8, 20).unsqueeze(0).expand(4, -1)
        f_bare_old = (
            p._get_f_bare(y)[0].detach().clone()
        )  # eta_bare*mixture, pre-Pauli for fermions

        delta = 0.4
        gp = p.net.generator_params
        gp.data.copy_(p.generator.mixture.shift_log_norm(gp.data, delta))
        p.prepare(condition)
        f_bare_new = p._get_f_bare(y)[0].detach()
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
    """An MLP head has no generator_params buffer, so the redraw goes through the net's own layer
    reinit -- the pretrain gate's bad-basin rescue (pretrain.reinit_on_retry) must work there too.
    In place, so the optimizer's captured Parameter identity survives."""
    particle = direct_particle(force_mlp=True, net=TINY_MLP)
    live = particle.net.output_layer.weight  # the (H, 0) first-layer weight has nothing to redraw
    before = live.detach().clone()
    particle.reinit_generator_params(sub_seed=1)
    assert live is particle.net.output_layer.weight
    assert not torch.equal(before, live)
    after = live.detach().clone()
    particle.reinit_generator_params(sub_seed=1)  # same sub-seed -> same draw
    assert torch.equal(after, live)


def test_get_f_components_sums_to_get_f_for_both_statistics():
    """The per-component split is exact: f_bare is linear in the mixture, and the fermion Pauli
    factor 1/(1+f_bare) is a shared scalar per y, so the components sum to get_f in both cases."""
    torch.manual_seed(0)
    y = torch.logspace(-2, 2, 64)
    for is_boson in (True, False):
        for mass in (0.0, 1.0):
            p = direct_particle(mass=mass, is_boson=is_boson)
            p.set_logx(0.0)
            p.prepare(torch.zeros(1, p.condition_dim))
            comps = p.get_f_components(y.unsqueeze(0))
            assert comps.shape == (1, len(y), 8)
            assert torch.allclose(comps.sum(-1), p.get_f(y.unsqueeze(0)), rtol=1e-12)


def test_export_mixture_arrays_are_self_consistent():
    """mixture.npz contract: g_components rows sum to g_learned, the components are weight-sorted,
    and meta round-trips as JSON."""
    torch.manual_seed(0)
    y = torch.logspace(-2, 2, 32)
    p = direct_particle(is_boson=False, mass=1.0)
    p.set_logx(0.0)
    p.prepare(torch.zeros(1, p.condition_dim))

    out = p.export_mixture(y, meta={"run_name": "unit"})
    assert out["g_components"].shape == (8, len(y))
    assert np.allclose(out["g_components"].sum(0), out["g_learned"], rtol=1e-12)
    assert np.all(np.diff(out["weights"]) <= 0)  # descending, as export_state orders it
    meta = json.loads(out["meta"])
    assert meta["run_name"] == "unit"
    assert meta["is_boson"] is False and meta["m_over_T"] == 1.0 and meta["n_dist"] == 8


def test_fit_quantity_matches_at_one_and_many_control_points():
    """fit_quantity works both at B = Ns and at the broadcast B = 1 the stepper also prepares."""
    torch.manual_seed(0)
    Ns = 8
    p = direct_particle(mass=2.0, n_dist=5)
    y = torch.linspace(0.2, 2.0, Ns)
    condition_s = torch.zeros(Ns, 0)

    p.prepare(condition_s)
    g = p.fit_quantity(condition_s, y)
    assert g.shape == (Ns,) and torch.isfinite(g).all()

    p.prepare(torch.zeros(1, 0))
    g1 = p.fit_quantity(condition_s, y)
    assert g1.shape == (Ns,) and torch.isfinite(g1).all()


@pytest.mark.parametrize(
    "mass,is_boson,dofs,temperature",
    [
        (0.0, True, 1, 1e0),  # massless boson, baseline T
        (1.0, False, 3, 1e0),  # massive fermion, multi-dim dofs
        (1.0, True, 1, 1e-2),  # massive boson, low T
        (0.0, False, 1, 1e2),  # massless fermion, high T
    ],
)
def test_density_shapes(mass, is_boson, dofs, temperature, batchsize=16, nsamples=100):
    """The four thermodynamic densities and the sampler agree on the control-point batch shape,
    across both statistics and a wide temperature range."""
    particle = LearnedParticle(
        net=TINY_MLP,
        condition_dim=1,
        mass=mass,
        temperature=temperature,
        is_boson=is_boson,
        dofs=dofs,
    )
    particle.prepare(torch.rand(batchsize, 1))

    for density in (
        particle.get_eta_density(),
        particle.get_pressure_density(),
        particle.get_energy_density(),
        particle.get_number_density(),
    ):
        assert density.shape == (batchsize,)

    y, log_prob_sampled = particle.sample(nsamples=nsamples)
    assert y.shape == (batchsize, nsamples)
    assert particle.get_f(y).shape == y.shape
    torch.testing.assert_close(particle.get_log_prob(y), log_prob_sampled)
