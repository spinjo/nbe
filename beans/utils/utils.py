import math

import torch


def monte_carlo_estimate(integrand: torch.Tensor):
    nsamples = integrand.shape[-1]
    integral = integrand.mean(dim=-1, keepdim=True)
    std = integrand.std(dim=-1, keepdim=True) / math.sqrt(nsamples)
    return integral, std
