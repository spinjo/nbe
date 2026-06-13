import pytest
import torch

from beans.generator import GammaMixture


@pytest.mark.parametrize("n_dist", [1, 100])
@pytest.mark.parametrize("conc_mean,conc_std,rate_mean,rate_std", [[2, 1, 1, 1]])
@pytest.mark.parametrize("num_laggauss", [1, 16, 64, 186])
def test_shapes(
    n_dist, conc_mean, conc_std, rate_mean, rate_std, num_laggauss, batchsize=16, nsamples=100
):
    """Call basic functions and check that shapes match"""
    torch.set_default_dtype(torch.float64)

    generator = GammaMixture(
        n_dist=n_dist,
        conc_mean=conc_mean,
        conc_std=conc_std,
        rate_mean=rate_mean,
        rate_std=rate_std,
        num_laggauss=num_laggauss,
    )

    params = torch.randn(batchsize, generator.num_params)

    y = generator.sample(params, nsamples)
    log_prob_original = generator.log_prob(params, y)
    assert y.shape == (batchsize, nsamples)

    log_prob = generator.log_prob(params, y)
    assert log_prob.shape == (batchsize, nsamples)
    torch.testing.assert_close(log_prob, log_prob_original)

    moment = generator.power_moment(params, 0.123)
    moment = generator.power_moment(params, 42)
    assert moment.shape == (batchsize,)

    def g_func(y):
        return generator.log_prob(params, y) ** 3

    moment = generator.general_moment(params, g_func)
    assert moment.shape == (batchsize,)


@pytest.mark.parametrize("n_dist", [1, 100])
@pytest.mark.parametrize("conc_mean,conc_std,rate_mean,rate_std", [[2, 1, 1, 1]])
@pytest.mark.parametrize("num_laggauss", [16, 64, 186])
@pytest.mark.parametrize("power", range(1, 10))
def test_moments_agreement(
    n_dist,
    conc_mean,
    conc_std,
    rate_mean,
    rate_std,
    num_laggauss,
    power,
    batchsize=16,
    nsamples=100,
):
    """Call basic functions and check that shapes match"""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(
        0
    )  # deterministic params: num_laggauss=16 is borderline vs the 1e-3 tolerance

    generator = GammaMixture(
        n_dist=n_dist,
        conc_mean=conc_mean,
        conc_std=conc_std,
        rate_mean=rate_mean,
        rate_std=rate_std,
        num_laggauss=num_laggauss,
    )

    params = torch.randn(batchsize, generator.num_params)

    def g_func(y):
        return y**power

    moment_analytical = generator.power_moment(params, power)
    moment_laggauss = generator.general_moment(params, g_func)
    torch.testing.assert_close(moment_analytical, moment_laggauss, atol=1e-3, rtol=1e-5)
