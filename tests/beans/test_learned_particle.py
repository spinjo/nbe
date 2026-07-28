import json
import math

import numpy as np
import torch

from beans.mlp import MLP
from beans.particle import LearnedParticle, _DirectParams

GEN_KWARGS = dict(conc_mean=2, conc_std=5, rate_mean=1, rate_std=1, num_quad=32)


def _mlp_net(in_channels, out_channels):
    """The production net factory (beans.mlp.MLP, records _in_channels)"""
    return MLP(
        in_channels=in_channels,
        out_channels=out_channels,
        hidden_channels=8,
        hidden_layers=2,
        activation="tanh",
    )


def _particle(n_dist=8, **kwargs):
    """A detbal-like massless boson; default is the direct-params (num_rho=0, force_mlp=False) head."""
    return LearnedParticle(
        num_rho=0,
        mass=0.0,
        is_boson=True,
        temperature=1.0,
        dofs=1,
        generator_kwargs=dict(n_dist=n_dist, **GEN_KWARGS),
        **kwargs,
    )


def test_num_rho0_builds_direct_parameter():
    """num_rho=0 -> _DirectParams wrapping one (3*n_dist,) nn.Parameter: the Gamma-mixture logits/rate/
    conc. corr = log_norm(params) - log(n_dist) is DERIVED from the logits (zeroed at init -> eta_bare
    = eta_equi), not a separate parameter."""
    torch.set_default_dtype(torch.float64)
    n_dist = 8
    particle = _particle(n_dist=n_dist)

    assert isinstance(particle.net, _DirectParams)
    p = particle.net.generator_params
    assert isinstance(p, torch.nn.Parameter)
    assert p.shape == (3 * n_dist,)
    _, corr = particle._split_params(p)
    torch.testing.assert_close(corr, torch.zeros(()), atol=1e-9, rtol=0)  # zeroed at init
    assert "net.generator_params" in dict(particle.named_parameters())
    assert not torch.allclose(p, p[0])  # generator components not all identical


def test_prepare_direct_params():
    """prepare runs through _DirectParams; with corr=0 the boson eta_density == partner's (norm == 1).
    The prepared state's gen_params IS the full generator_params buffer (corr is derived, not a
    separate channel to strip)."""
    torch.set_default_dtype(torch.float64)
    particle = _particle()
    rho = torch.zeros(1, 0)

    particle.prepare(rho)
    torch.testing.assert_close(  # corr=0 -> eta_bare = eta_equi*exp(0)
        particle.eta_density, particle.equilibrium_partner.eta_density, rtol=0, atol=0
    )
    assert isinstance(particle._state.gen_params, torch.Tensor)
    torch.testing.assert_close(
        particle._state.gen_params,
        particle.net.generator_params.expand(1, -1),
        rtol=0,
        atol=0,
    )


def test_prepare_reads_live_param():
    """prepare reflects the current net.generator_params, so an in-place mutation is seen on the next prepare"""
    torch.set_default_dtype(torch.float64)
    particle = _particle()
    rho = torch.zeros(1, 0)

    particle.prepare(rho)
    torch.testing.assert_close(
        particle._state.gen_params,
        particle.net.generator_params.expand(1, -1),
        rtol=0,
        atol=0,
    )
    # rate changes under the shift (unlike the shift-invariant softmax weights): witnesses the mutation
    _, _, rate0 = particle.generator.generator._unpack_params(particle._state.gen_params)
    rate0 = rate0.clone()

    with torch.no_grad():
        particle.net.generator_params.add_(0.5)
    particle.prepare(rho)
    torch.testing.assert_close(
        particle._state.gen_params,
        particle.net.generator_params.expand(1, -1),
        rtol=0,
        atol=0,
    )
    _, _, rate1 = particle.generator.generator._unpack_params(particle._state.gen_params)
    assert not torch.allclose(rate0, rate1)


def test_boson_sample_and_log_prob_smoke():
    """The direct-params massless-boson path is end-to-end intact: positive samples, finite log_prob."""
    torch.set_default_dtype(torch.float64)
    particle = _particle()
    rho = torch.zeros(1, 0)
    nsamples = 256

    particle.prepare(rho)
    samples, log_probs = particle.sample(nsamples)
    assert samples.shape == (1, nsamples)
    assert (samples > 0).all()
    assert log_probs.shape == (1, nsamples)
    assert torch.isfinite(log_probs).all()


def test_force_mlp_builds_net_at_num_rho0():
    """force_mlp at num_rho=0: bias-only MLP head (in_channels=0), no direct param, live params from
    net weights. The eta-correction channel is on the net output, so eta is trained (not == partner)."""
    torch.set_default_dtype(torch.float64)
    n_dist = 8
    particle = _particle(n_dist=n_dist, force_mlp=True, net=_mlp_net)

    assert particle.force_mlp is True
    assert isinstance(particle.net, MLP)
    assert particle.net._in_channels == 0  # bias-only first layer
    assert not hasattr(particle, "generator_params")
    assert not hasattr(particle, "mlp_const")

    rho = torch.zeros(1, 0)
    particle.prepare(rho)
    assert particle.eta_density.item() > 0  # trained eta amplitude (eta_equi*exp(corr)), positive
    assert particle._state.gen_params.shape == (1, 3 * n_dist)

    # net weights are the live params; skip the (H, 0) numel=0 first-layer weight, mutate first non-empty param
    _, _, rate0 = particle.generator.generator._unpack_params(particle._state.gen_params)
    rate0 = rate0.clone()
    live_param = next(p for p in particle.net.parameters() if p.numel() > 0)
    with torch.no_grad():
        live_param.add_(0.5)
    particle.prepare(rho)
    _, _, rate1 = particle.generator.generator._unpack_params(particle._state.gen_params)
    assert not torch.allclose(rate0, rate1)


def test_num_rho_positive_still_builds_net():
    """num_rho>0 keeps the net path working; net consumes raw rho directly (no embed_x)."""
    torch.set_default_dtype(torch.float64)
    n_dist = 8
    particle = LearnedParticle(
        net=_mlp_net,
        num_rho=1,
        mass=0.0,
        is_boson=True,
        temperature=1.0,
        dofs=1,
        generator_kwargs=dict(n_dist=n_dist, **GEN_KWARGS),
    )

    assert isinstance(particle.net, MLP)
    assert particle.net._in_channels == 1
    assert not hasattr(particle, "generator_params")

    rho = torch.zeros(1, 1)
    particle.prepare(rho)
    samples, log_probs = particle.sample(128)
    assert samples.shape == (1, 128)
    assert (samples > 0).all()
    assert torch.isfinite(log_probs).all()


def test_energy_shift():
    """apply_energy_shift(b) applies the exp(-b*E) energy reweight as an EXACT mixture reparametrization
    (folded into generator_params, not a separate buffer factor): b>0 lowers the mean energy per
    particle, and every observable sees it consistently -- forward (fit_quantity) == y^2*get_f both
    before and after, and the closed-form energy density stays valid on the reweighted params."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)

    p = LearnedParticle(
        num_rho=0,
        mass=1.0,
        is_boson=True,
        temperature=1.0,
        dofs=1,
        generator_kwargs=dict(n_dist=8, **GEN_KWARGS),
    )
    rho = torch.zeros(4, 0)
    p.set_logx(0.0)
    p.prepare(rho)

    with torch.no_grad():
        n0 = float(p.get_number_density().mean())
        e0 = float(p.get_energy_density().mean())
    y = torch.linspace(0.1, 8, 20).unsqueeze(0).expand(4, -1)

    def assert_forward_matches_get_f():  # forward (fit_quantity) == y^2 * get_f
        fq = p.fit_quantity(rho, y)[0]
        gf = (y**2 * p.get_f(y))[0]
        assert torch.allclose(fq, gf, rtol=1e-10, atol=1e-12)

    assert_forward_matches_get_f()

    # a positive reweight downweights high energy -> mean energy per particle drops; consistency holds
    p.apply_energy_shift(0.3)
    p.prepare(rho)  # refresh the cached state from the reparametrized params
    with torch.no_grad():
        ebar = float(p.get_energy_density().mean()) / float(p.get_number_density().mean())
    assert ebar < e0 / n0
    assert_forward_matches_get_f()


def test_energy_shift_boson_exact_identity():
    """apply_energy_shift(b) on a boson multiplies fit_quantity pointwise by exactly exp(-b*z),
    z=(E-m)/T: corr = log_norm(params) - log(n_dist) and the reweight's own normalization shift move
    by the identical amount and cancel exactly (see LearnedParticle.energy_reweight_response)."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(1)
    p = LearnedParticle(
        num_rho=0,
        mass=1.0,
        is_boson=True,
        temperature=1.0,
        dofs=1,
        generator_kwargs=dict(n_dist=8, **GEN_KWARGS),
    )
    rho = torch.zeros(4, 0)
    p.set_logx(0.0)
    p.prepare(rho)
    y = torch.linspace(0.1, 8, 20).unsqueeze(0).expand(4, -1)
    g_old = p.fit_quantity(rho, y)[0].detach().clone()
    E = p.get_energy(y)[0]
    z = (E - float(p.mass.reshape(-1)[0])) / p.temperature

    b = 0.3
    p.apply_energy_shift(b)
    p.prepare(rho)
    g_new = p.fit_quantity(rho, y)[0].detach()
    torch.testing.assert_close(g_new, g_old * torch.exp(-b * z), rtol=1e-10, atol=1e-12)


def test_eta_log_shift_scales_fit_quantity_exactly():
    """apply_eta_log_shift(delta) scales fit_quantity by exactly exp(delta), for both boson and
    fermion -- corr is a uniform logit shift (softmax-invariant on the mixture shape), so it factors
    out of f_bare exactly regardless of which parametrization carries it."""
    torch.set_default_dtype(torch.float64)
    for is_boson in (True, False):
        torch.manual_seed(2)
        p = LearnedParticle(
            num_rho=0,
            mass=1.0,
            is_boson=is_boson,
            temperature=1.0,
            dofs=1,
            generator_kwargs=dict(n_dist=8, **GEN_KWARGS),
        )
        rho = torch.zeros(4, 0)
        p.set_logx(0.0)
        p.prepare(rho)
        y = torch.linspace(0.1, 8, 20).unsqueeze(0).expand(4, -1)
        f_bare_old = (
            p._get_f_bare(y)[0].detach().clone()
        )  # eta_bare*mixture, pre-Pauli for fermions

        delta = 0.4
        p.apply_eta_log_shift(delta)
        p.prepare(rho)
        f_bare_new = p._get_f_bare(y)[0].detach()
        torch.testing.assert_close(f_bare_new, f_bare_old * math.exp(delta), rtol=1e-10, atol=1e-12)


def test_migrate_legacy_generator_params_round_trip():
    """Old direct-params format: a leading channel c (eta correction) + the (3*n_dist,) mixture
    buffer. Migrating reproduces the SAME normalized mixture (log_softmax is invariant to the uniform
    logit shift) and moves corr by exactly c -- an exact round-trip of the old two-part
    eta_bare = eta_equi*exp(c)*mixture(new_params) into the new single-buffer parametrization."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(3)
    p = LearnedParticle(
        num_rho=0,
        mass=1.0,
        is_boson=True,
        temperature=1.0,
        dofs=1,
        generator_kwargs=dict(n_dist=8, **GEN_KWARGS),
    )
    new_params = p.net.generator_params.detach().clone()  # corr == 0 at init
    c = 0.73
    old = torch.cat([torch.tensor([c]), new_params])

    migrated = LearnedParticle.migrate_legacy_generator_params(old)
    assert migrated.shape == new_params.shape

    inner = p.generator.generator
    lw_new, conc_new, rate_new = inner._unpack_params(new_params)
    lw_mig, conc_mig, rate_mig = inner._unpack_params(migrated)
    torch.testing.assert_close(lw_mig, lw_new, rtol=0, atol=1e-12)  # softmax-invariant shift
    torch.testing.assert_close(conc_mig, conc_new, rtol=0, atol=1e-12)
    torch.testing.assert_close(rate_mig, rate_new, rtol=0, atol=1e-12)

    corr_new = float(p.generator.log_norm(new_params)) - math.log(inner.n_dist)
    corr_mig = float(p.generator.log_norm(migrated)) - math.log(inner.n_dist)
    assert abs(corr_new) < 1e-9  # fresh init -> corr 0
    assert abs(corr_mig - c) < 1e-9  # migration reproduces the old eta_bare exactly


def test_reinit_generator_params_same_seed_is_deterministic():
    """Same sub_seed -> the exact same redraw (a retry loop must be reproducible given a seed)."""
    torch.set_default_dtype(torch.float64)
    p = _particle()
    before = p.net.generator_params.detach().clone()

    p.reinit_generator_params(sub_seed=42)
    first = p.net.generator_params.detach().clone()
    assert not torch.allclose(first, before)  # actually redrawn

    p.reinit_generator_params(sub_seed=42)
    second = p.net.generator_params.detach().clone()
    torch.testing.assert_close(
        first, second, rtol=0, atol=0
    )  # deterministic given the same sub_seed


def test_reinit_generator_params_different_seeds_differ():
    """Different sub_seeds -> genuinely different basins, not the same redraw twice."""
    torch.set_default_dtype(torch.float64)
    p = _particle()

    p.reinit_generator_params(sub_seed=1)
    first = p.net.generator_params.detach().clone()
    p.reinit_generator_params(sub_seed=2)
    second = p.net.generator_params.detach().clone()
    assert not torch.allclose(first, second)


def test_reinit_generator_params_zeroes_corr_and_keeps_parameter_identity():
    """Mirrors __init__'s own contract: corr == 0 right after a reinit, and the Parameter OBJECT (not
    just its value) is preserved in-place, since a live optimizer holds a reference to it."""
    torch.set_default_dtype(torch.float64)
    p = _particle()
    gp_before = p.net.generator_params

    p.reinit_generator_params(sub_seed=7)
    assert p.net.generator_params is gp_before  # same object, mutated in place

    _, corr = p._split_params(p.net.generator_params)
    torch.testing.assert_close(corr, torch.zeros(()), atol=1e-9, rtol=0)


def test_reinit_generator_params_redraws_an_mlp_head_in_place():
    """An MLP head has no generator_params buffer, so the redraw goes through the net's own layer
    reinit -- the pretrain gate's bad-basin rescue (pretrain.reinit_on_retry) must work there too.
    In place, so the optimizer's captured Parameter identity survives."""
    torch.set_default_dtype(torch.float64)
    particle = _particle(force_mlp=True, net=_mlp_net)
    live = particle.net.output_layer.weight  # the (H, 0) first-layer weight has nothing to redraw
    before = live.detach().clone()
    particle.reinit_generator_params(sub_seed=1)
    assert live is particle.net.output_layer.weight
    assert not torch.equal(before, live)
    after = live.detach().clone()
    particle.reinit_generator_params(sub_seed=1)  # same sub-seed -> same draw
    assert torch.equal(after, live)


def test_apply_eta_log_shift_on_an_mlp_head_shifts_corr_at_every_rho():
    """The uniform-logit shift has a head-agnostic form: the output bias' logit channels. It must
    move log_norm by exactly delta at EVERY control point, which is what warm_start_eta needs on a
    rho-conditional head."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    particle = LearnedParticle(
        net=_mlp_net,
        num_rho=1,
        mass=0.0,
        is_boson=True,
        temperature=1.0,
        dofs=1,
        generator_kwargs=dict(n_dist=8, **GEN_KWARGS),
    )
    rho = torch.linspace(-1.0, 1.0, 4).unsqueeze(-1)
    particle.prepare(rho)
    n_before = particle.get_number_density().detach().clone()
    delta = 0.37
    particle.apply_eta_log_shift(delta)
    particle.prepare(rho)
    ratio = particle.get_number_density().detach() / n_before
    assert torch.allclose(ratio, torch.full_like(ratio, math.exp(delta)), rtol=1e-10)


def _stat_particle(is_boson, mass, n_dist=8):
    """_particle with the statistics/mass it hardcodes made explicit."""
    return LearnedParticle(
        num_rho=0,
        mass=mass,
        mass0=1.0,
        is_boson=is_boson,
        temperature=1.0,
        dofs=1,
        generator_kwargs=dict(n_dist=n_dist, **GEN_KWARGS),
    )


def test_get_f_components_sums_to_get_f_for_both_statistics():
    """The per-component split is exact: f_bare is linear in the mixture, and the fermion Pauli factor
    1/(1+f_bare) is a shared scalar per y, so the components sum to get_f in both cases."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    y = torch.logspace(-2, 2, 64)
    for is_boson in (True, False):
        for mass in (0.0, 1.0):
            p = _stat_particle(is_boson, mass)
            p.set_logx(0.0)
            p.prepare(torch.zeros(1, p.num_rho))
            comps = p.get_f_components(y.unsqueeze(0))
            assert comps.shape == (1, len(y), 8)
            assert torch.allclose(comps.sum(-1), p.get_f(y.unsqueeze(0)), rtol=1e-12)


def test_export_mixture_arrays_are_self_consistent():
    """mixture.npz contract: g_components rows sum to g_learned, the components are weight-sorted, and
    meta round-trips as JSON."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    y = torch.logspace(-2, 2, 32)
    p = _stat_particle(is_boson=False, mass=1.0)
    p.set_logx(0.0)
    p.prepare(torch.zeros(1, p.num_rho))

    out = p.export_mixture(y, meta={"run_name": "unit"})
    assert out["g_components"].shape == (8, len(y))
    assert np.allclose(out["g_components"].sum(0), out["g_learned"], rtol=1e-12)
    assert np.all(np.diff(out["weights"]) <= 0)  # descending, as export_state orders it
    meta = json.loads(out["meta"])
    assert meta["run_name"] == "unit"
    assert meta["is_boson"] is False and meta["m_over_T"] == 1.0 and meta["n_dist"] == 8
