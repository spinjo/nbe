import math

import torch

from beans.xsampler import Deterministic, LogNormal


def test_deterministic():
    """Samples are exactly x0 for any requested shape."""
    device = torch.device("cpu")
    x0 = 3.14
    dist = Deterministic(x0, device=device)

    samples = dist.sample((10,))
    assert samples.shape == (10,)
    torch.testing.assert_close(samples, torch.full_like(samples, x0))

    samples = dist.sample((3, 4))
    assert samples.shape == (3, 4)
    torch.testing.assert_close(samples, torch.full_like(samples, x0))


def test_lognormal():
    """Samples are positive with correct shape; log-statistics match x0 and s; near-zero s is deterministic."""
    torch.manual_seed(42)
    device = torch.device("cpu")

    x0, s = 2.5, 1.0
    dist = LogNormal(x0, s, device=device)

    samples = dist.sample((10000,))
    assert samples.shape == (10000,)
    assert (samples > 0).all()

    # mean and std of log(Y): E[log Y] = log(x0), Std[log Y] = s * log(10)
    log_samples = samples.log()
    torch.testing.assert_close(log_samples.mean(), torch.tensor(math.log(x0)), atol=0.05, rtol=0)
    torch.testing.assert_close(log_samples.std(), torch.tensor(s * math.log(10)), atol=0.05, rtol=0)

    # near-zero width: all samples collapse to x0
    dist_narrow = LogNormal(x0, s=1e-10, device=device)
    samples_narrow = dist_narrow.sample((100,))
    torch.testing.assert_close(
        samples_narrow, torch.full_like(samples_narrow, x0), atol=1e-5, rtol=0
    )
