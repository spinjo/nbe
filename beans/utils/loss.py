import math

import torch
from torch import nn


class HeteroscedasticLossWithScoreFunction(nn.Module):
    """Boltzmann equation loss term
    - Option to use heteroscedastic loss or MSE (heteroscedastic recommended)
    - Add score loss term if score is given (for correct gradients when sampling from learned distribution)
    """

    def __init__(self, dtype, heteroscedastic: bool = True, advantage_norm: bool = False):
        super().__init__()
        self.heteroscedastic = heteroscedastic
        self.advantage_norm = advantage_norm
        self.loss_min = math.log(torch.finfo(dtype).eps) if heteroscedastic else 0.0

    def forward(
        self,
        delta: torch.Tensor,
        score_inner: torch.Tensor | None = None,
        score_outer: torch.Tensor | None = None,
        eps: float | None = 1e-10,
        no_reduce: bool = False,
    ):
        assert torch.isfinite(delta).all()
        eps = torch.finfo(delta.dtype).eps if eps is None else eps

        N = delta.shape[-1]
        Delta = delta.mean(dim=-1, keepdim=True)

        if self.heteroscedastic:
            std = delta.std(dim=-1, keepdim=True) / math.sqrt(N)
            std = std.clamp(min=eps)

            # - log prob_normal(Delta|0, std)
            # add constant loss_min to make the loss non-negative
            loss_simple = Delta**2 / (2 * std**2) + std.log() - self.loss_min
        else:
            loss_simple = Delta**2
        assert torch.isfinite(loss_simple).all()

        if score_inner is not None:
            # extra loss term from score function in learned importance sampling (inner sampling)

            if self.heteroscedastic:
                advantage = (
                    Delta * delta / std**2
                    + 1 / N * (std**2 - Delta**2) / (2 * std**4) * (delta - Delta) ** 2
                )
            else:
                advantage = 2 * Delta * delta

            # subtract constant baseline to minimize variance
            advantage = advantage - advantage.mean(dim=-1, keepdim=True)
            if self.advantage_norm:
                advantage = advantage / advantage.std(dim=-1, keepdim=True).clamp(min=eps)
            loss_score_inner = torch.mean(advantage.detach() * score_inner, dim=-1, keepdim=True)
        else:
            loss_score_inner = 0

        if score_outer is not None:
            # extra loss term from score function in learned importance sampling (outer sampling)
            advantage = loss_simple
            B = advantage.shape[0]
            if B > 1:
                # leave-one-out baseline to avoid bias
                batch_sum = advantage.detach().sum(dim=0, keepdim=True)
                baseline_outer = (batch_sum - advantage.detach()) / (B - 1)
                advantage = advantage - baseline_outer
                if self.advantage_norm:
                    advantage = advantage / advantage.std(dim=0, keepdim=True).clamp(min=eps)
            loss_score_outer = advantage.detach() * score_outer
        else:
            loss_score_outer = 0

        loss_full = loss_simple + loss_score_inner + loss_score_outer
        assert torch.isfinite(loss_full).all()
        if not no_reduce:
            loss_full = loss_full.mean()
            loss_simple = loss_simple.mean()
            loss_score_inner = (
                loss_score_inner.mean()
                if isinstance(loss_score_inner, torch.Tensor)
                else loss_score_inner
            )
            loss_score_outer = (
                loss_score_outer.mean()
                if isinstance(loss_score_outer, torch.Tensor)
                else loss_score_outer
            )

        diagnostics = {
            "loss_simple": loss_simple,
            "loss_score_inner": loss_score_inner,
            "loss_score_outer": loss_score_outer,
            "Delta": Delta,
            "std": std if self.heteroscedastic else None,
        }
        return loss_full, diagnostics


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
