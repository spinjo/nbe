"""GammaMixture: exact moments, the tail log_prob, sampling and the truncated draw."""

import math

import pytest
import torch

from beans.generator import (
    GammaMixture,
    sample_truncated_mixture,
)

GEN_KWARGS = dict(conc_mean=2, conc_std=5, rate_mean=1, rate_std=1)


def _gamma(n_dist, **kw):
    return GammaMixture(n_dist=n_dist, **GEN_KWARGS, **kw)


@pytest.mark.parametrize("n_dist, power", [(1, 2), (100, 9)])
def test_general_moment_is_exact_on_polynomials(n_dist, power):
    """The Laguerre general_moment reproduces the analytic power_moment on y^power."""
    torch.manual_seed(0)
    gm = GammaMixture(n_dist=n_dist, num_quad=16, conc_mean=2, conc_std=1, rate_mean=1, rate_std=1)
    params = torch.randn(16, gm.num_params)
    exact = gm.power_moment(params, power)
    quad = gm.general_moment(params, lambda y: y**power, use_hermgauss=False)
    torch.testing.assert_close(exact, quad, atol=1e-3, rtol=1e-5)


def test_log_prob_is_exact_in_a_tail_where_every_component_underflows():
    """Against scipy's gamma logpdf: log_prob keeps its digits e^-2500 deep, prob is its exp (an
    exact 0 below the smallest double), and both gradients stay finite there."""
    scipy_stats = pytest.importorskip("scipy.stats")
    scipy_special = pytest.importorskip("scipy.special")
    torch.manual_seed(0)
    gm = _gamma(6)
    params = torch.randn(1, gm.num_params, dtype=torch.float64, requires_grad=True)
    z = torch.tensor([[0.5, 30.0, 300.0, 1000.0, 3000.0]], dtype=torch.float64)
    lw, conc, rate = (t.detach().numpy()[0] for t in gm.unpack(params))
    ref = [
        scipy_special.logsumexp(lw + scipy_stats.gamma.logpdf(zi, conc, scale=1 / rate))
        for zi in z[0].tolist()
    ]
    lp, prob = gm.log_prob(params, z), gm.prob(params, z)
    torch.testing.assert_close(lp[0], torch.tensor(ref), rtol=1e-12, atol=1e-10)
    torch.testing.assert_close(prob, lp.exp(), rtol=1e-12, atol=0)
    assert float(lp[0, -1]) < -745  # every component, and the density itself, underflows here
    for out in (lp, prob):
        (grad,) = torch.autograd.grad(out.sum(), params)
        assert torch.isfinite(grad).all()


def test_sample_matches_analytic_mean_at_high_nsamples():
    """The sampler's mean converges to the analytic first moment."""
    torch.manual_seed(3)
    gm = GammaMixture(n_dist=6, conc_mean=2, conc_std=1, rate_mean=1, rate_std=1)
    params = torch.randn(4, gm.num_params)
    mc = gm.sample(*gm.unpack(params), 200_000).mean(dim=-1)
    torch.testing.assert_close(mc, gm.power_moment(params, 1.0), rtol=2e-2, atol=1e-3)


def test_truncated_mixture_is_an_unbiased_draw_of_its_window():
    """Draws stay in [z_lo, z_hi] and mean(h/q) is the window integral of h: a bulk window, one
    e^-400 deep in both components' tails (the upper-tail branch), and a one-sided one."""
    torch.manual_seed(0)
    log_w = torch.tensor([[0.3, 0.7]]).log().expand(3, 2)
    conc = torch.tensor([[2.0, 5.5]]).expand(3, 2)
    rate = torch.tensor([[1.0, 2.0]]).expand(3, 2)
    z_lo = torch.tensor([[0.5], [400.0], [3.0]])
    z_hi = torch.tensor([[1.5], [400.5], [math.inf]])
    z, log_q = sample_truncated_mixture(log_w, conc, rate, z_lo, z_hi, 200000)
    assert torch.all((z >= z_lo) & (z <= z_hi))
    h = (z.cos() + 2) * torch.where(z_hi.isinf(), (-z).exp(), 1.0)
    got = (h / log_q.exp()).mean(-1)
    want = [math.sin(b) - math.sin(a) + 2 * (b - a) for a, b in ((0.5, 1.5), (400.0, 400.5))]
    want.append(math.exp(-3) * ((math.cos(3) - math.sin(3)) / 2 + 2))
    torch.testing.assert_close(got, torch.tensor(want), rtol=1e-2, atol=0)
