import torch

from beans.mlp import MLP
from beans.particle import LearnedParticle, _DirectParams

GEN_KWARGS = dict(conc_mean=2, conc_std=5, rate_mean=1, rate_std=1, num_laggauss=32)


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
    """num_rho=0 -> _DirectParams wrapping one (3*n_dist + 1,) nn.Parameter: a leading eta-correction
    channel (init 0 -> eta_bare = eta_equi) plus the 3*n_dist generator params."""
    torch.set_default_dtype(torch.float64)
    n_dist = 8
    particle = _particle(n_dist=n_dist)

    assert isinstance(particle.net, _DirectParams)
    p = particle.net.generator_params
    assert isinstance(p, torch.nn.Parameter)
    assert p.shape == (3 * n_dist + 1,)
    assert p[0] == 0.0  # eta-correction channel init 0
    assert "net.generator_params" in dict(particle.named_parameters())
    assert not torch.allclose(p[1:], p[1])  # generator components not all identical


def test_prepare_direct_params():
    """prepare runs through _DirectParams; with corr=0 the boson eta_density == partner's (norm == 1).
    The prepared state holds the eta-stripped generator params."""
    torch.set_default_dtype(torch.float64)
    particle = _particle()
    rho = torch.zeros(1, 0)

    particle.prepare(rho)
    torch.testing.assert_close(  # corr=0 -> eta_bare = eta_equi*exp(0)
        particle.eta_density, particle.equilibrium_partner.eta_density, rtol=0, atol=0
    )
    assert isinstance(particle._state.gen_params, torch.Tensor)
    torch.testing.assert_close(  # gen params = the param sans the leading eta channel
        particle._state.gen_params,
        particle.net.generator_params[1:].expand(1, -1),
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
        particle.net.generator_params[1:].expand(1, -1),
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
        particle.net.generator_params[1:].expand(1, -1),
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
