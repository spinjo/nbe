import math

import torch
from torch import nn


def monte_carlo_estimate(integrand: torch.Tensor):
    nsamples = integrand.shape[-1]
    integral = integrand.mean(dim=-1, keepdim=True)
    std = integrand.std(dim=-1, keepdim=True) / math.sqrt(nsamples)
    return integral, std


class HeteroscedasticLossWithScoreFunction(nn.MSELoss):
    """Boltzmann equation loss term
    - Option to use heteroscedastic loss or MSE (heteroscedastic recommended)
    - Add score loss term if score is given (for correct gradients when sampling from learned distribution)
    """

    def __init__(self, heteroscedastic: bool = True, score_baseline: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.heteroscedastic = heteroscedastic
        self.score_baseline = score_baseline

    def forward(
        self,
        input: torch.Tensor,
        input_std: torch.Tensor | None = None,
        target: torch.Tensor | None = None,
        score: torch.Tensor | None = None,
        integrand: torch.Tensor | None = None,
        eps: float | None = None,
    ):
        if target is None:
            target = torch.zeros_like(input)
        dev = input - target

        eps = torch.finfo(input.dtype).eps if eps is None else eps

        if self.heteroscedastic:
            # - log prob_normal(input-target, input_std)
            input_std = input_std.clamp(min=eps)
            loss_naive = dev**2 / (2 * input_std**2) + input_std.log()
        else:
            loss_naive = dev**2

        if score is not None:
            # extra loss term from score function in learned importance sampling
            assert score is not None

            if self.heteroscedastic:
                pre1 = dev / input_std**2 * integrand
                pre2_a = (input_std**2 - dev**2) / (2 * input_std**4)
                pre2_b = 1 / score.shape[-1] * (integrand - dev) ** 2
                smart_zero = input_std**2 if self.score_baseline else 0  # trick to reduce variance
                pre = pre1 + pre2_a * (pre2_b - smart_zero)
            else:
                pre = 2 * dev * integrand

            loss_score = torch.mean(pre.detach() * score, dim=-1)
        else:
            loss_score = 0

        loss_full = loss_naive + loss_score
        return loss_full.mean(), loss_naive.mean()


class MDMMMSELoss(nn.MSELoss):
    """Boundary condition loss term
    - Option to use MDMM instead of simple MSE loss
    """

    def __init__(
        self, mdmm: bool = True, num_lambdas: int = 1, scale: float = 1.0, damping: float = 1.0
    ):
        super().__init__()
        self.mdmm = mdmm
        self.damping = float(damping)
        self.scale = float(scale)

        # seperate MDMM learnable lambda for each penalty
        if not mdmm:
            num_lambdas = 0
        # NOTE: have to add self.lambdas manually to the optimizer, with negative lr
        self.lambdas = nn.Parameter(torch.zeros(num_lambdas))

    def forward(self, penalties: list[torch.Tensor]):
        mse_sum = 0.0
        for penalty in penalties:
            target = torch.zeros_like(penalty)
            mse = super().forward(penalty, target)
            mse_sum += self.scale * mse

        if not self.mdmm:
            return mse_sum, mse_sum

        penalty_sum = 0.0
        for i, penalty in enumerate(penalties):
            infeas = penalty.mean()
            penalty_sum += self.scale * (self.lambdas[i] * infeas + 0.5 * self.damping * infeas**2)
        return penalty_sum, mse_sum
