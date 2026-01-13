import math

import torch
from torch import nn


def monte_carlo_estimate(integrand):
    nsamples = integrand.shape[-1]
    integral = integrand.mean(dim=-1)
    std = integrand.std(dim=-1) / math.sqrt(nsamples)
    return integral, std


class HeteroscedasticLoss(nn.MSELoss):
    def forward(self, input, input_std, target=None, eps=None):
        if target is None:
            target = torch.zeros_like(input)

        eps = torch.finfo(input.dtype).eps if eps is None else eps
        input_std = input_std.clamp(min=eps)

        # - log prob_normal(input-target, input_std)
        loss = ((input - target) ** 2) / (2 * input_std**2) + input_std.log()
        return loss.mean()
