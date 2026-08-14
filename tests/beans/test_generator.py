import pytest
import torch

from beans.generator import GammaMixture


@pytest.mark.parametrize("n_dist,num_quad", [(1, 1), (100, 64)])
@pytest.mark.parametrize("conc_mean,conc_std,rate_mean,rate_std", [[2, 1, 1, 1]])
def test_shapes(
    n_dist, conc_mean, conc_std, rate_mean, rate_std, num_quad, batchsize=16, nsamples=100
):
    """Shapes of the basic generator functions."""
    torch.set_default_dtype(torch.float64)

    generator = GammaMixture(
        n_dist=n_dist,
        conc_mean=conc_mean,
        conc_std=conc_std,
        rate_mean=rate_mean,
        rate_std=rate_std,
        num_quad=num_quad,
    )

    params = torch.randn(batchsize, generator.num_params)

    y = generator.sample(params, nsamples)
    assert y.shape == (batchsize, nsamples)

    log_prob = generator.log_prob(params, y)
    assert log_prob.shape == (batchsize, nsamples)

    assert generator.power_moment(params, 0.123).shape == (batchsize,)
    assert generator.power_moment(params, 42).shape == (batchsize,)

    def g_func(y):
        return generator.log_prob(params, y) ** 3

    moment = generator.general_moment(params, g_func)
    assert moment.shape == (batchsize,)


@pytest.mark.parametrize("n_dist", [1, 100])
@pytest.mark.parametrize("conc_mean,conc_std,rate_mean,rate_std", [[2, 1, 1, 1]])
@pytest.mark.parametrize("num_quad", [16, 186])  # 16 = borderline vs tolerance, 186 = high-quality
@pytest.mark.parametrize("power", [1, 2, 5, 9])
def test_moments_agreement(
    n_dist,
    conc_mean,
    conc_std,
    rate_mean,
    rate_std,
    num_quad,
    power,
    batchsize=16,
    nsamples=100,
):
    """Analytic power_moment matches the laggauss general_moment."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)  # num_quad=16 is borderline vs the 1e-3 tolerance

    generator = GammaMixture(
        n_dist=n_dist,
        conc_mean=conc_mean,
        conc_std=conc_std,
        rate_mean=rate_mean,
        rate_std=rate_std,
        num_quad=num_quad,
    )

    params = torch.randn(batchsize, generator.num_params)

    def g_func(y):
        return y**power

    moment_analytical = generator.power_moment(params, power)
    moment_laggauss = generator.general_moment(params, g_func)
    torch.testing.assert_close(moment_analytical, moment_laggauss, atol=1e-3, rtol=1e-5)


def test_general_moment_extra_dims(batchsize=5, N=7, n_dist=8, num_quad=32):
    """extra_dims=1: column j of the (B,N) moment equals the plain (B,) moment restricted to column j."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    generator = GammaMixture(
        n_dist=n_dist, conc_mean=2, conc_std=1, rate_mean=1, rate_std=1, num_quad=num_quad
    )
    params = torch.randn(batchsize, generator.num_params)
    ext = torch.rand(batchsize, N, 1) + 0.5  # external arg-grid, distinct per (B, N)

    full = generator.general_moment(params, lambda z: ext * z**2, extra_dims=1)
    assert full.shape == (batchsize, N)
    assert torch.isfinite(full).all()

    for j in range(N):
        col = generator.general_moment(params, lambda z, j=j: ext[:, j, :] * z**2, extra_dims=0)
        assert col.shape == (batchsize,)
        torch.testing.assert_close(full[:, j], col, atol=1e-13, rtol=1e-13)


def test_rate_floor_bounds_broad_components():
    """rate_floor>0 clamps the rate (mean=conc/rate), forbidding the far-tail components that blow up
    moments; default rate_floor=0 leaves the rate free down to the overflow guard."""
    torch.set_default_dtype(torch.float64)
    n_dist, rate_mean = 4, 2.0
    params = torch.zeros(1, 3 * n_dist)
    params[..., 1::3] = -50.0  # rate channel: exp(-50*rate_std) -> ~0 without a floor

    floored = GammaMixture(n_dist=n_dist, rate_mean=rate_mean, rate_floor=0.1)
    _, _, rate = floored._unpack_params(params)
    assert (rate >= 0.1 * rate_mean - 1e-12).all()

    free = GammaMixture(n_dist=n_dist, rate_mean=rate_mean)  # default floor 0
    _, _, rate0 = free._unpack_params(params)
    assert rate0.min() < 1e-10


def test_sample_matches_analytic_mean_at_high_nsamples():
    """End-to-end: the sampler is an unbiased/consistent estimator of the analytic first moment."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(3)
    generator = GammaMixture(n_dist=6, conc_mean=2, conc_std=1, rate_mean=1, rate_std=1)
    params = torch.randn(4, generator.num_params)
    y = generator.sample(params, 200_000)
    mc = y.mean(dim=-1)
    analytic = generator.power_moment(params, 1.0)
    torch.testing.assert_close(mc, analytic, rtol=2e-2, atol=1e-3)
