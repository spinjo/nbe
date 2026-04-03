import math

import torch
from torch import nn


class StudentTLossWithScoreFunction(nn.Module):
    """Boltzmann equation loss term
    - StudentT distribution to model the Boltzmann violation (gaussian for nu->infty and Cauchy for nu->1)
    - Add score loss term if score is given (for correct gradients when sampling from learned distribution)
    """

    def __init__(self, loss_type, nu: float = 50, nu_factor: float | None = None):
        super().__init__()
        assert loss_type in ["student-t", "gaussian"], f"loss_type={loss_type} not supported"
        self.loss_type = loss_type
        self.nu = nu
        self.nu_max = nu * nu_factor if nu_factor is not None else None
        self.loss_min = math.log(torch.finfo(torch.float64).eps) if loss_type == "gaussian" else 0.0

    def forward(
        self,
        delta: torch.Tensor,
        score_inner: torch.Tensor | None = None,
        score_outer: torch.Tensor | None = None,
        eps: float | None = 1e-10,
        no_reduce: bool = False,
    ):
        eps = torch.finfo(delta.dtype).eps if eps is None else eps
        assert torch.isfinite(delta).all()

        N = delta.shape[-1]
        Delta = delta.mean(dim=-1, keepdim=True)
        std = delta.std(dim=-1, keepdim=True) / math.sqrt(N)
        std = std.clamp(min=eps)

        # loss_simple = - log prob_StudentT(Delta/std|nu)
        t_sq = (Delta / std) ** 2
        if self.loss_type == "student-t":
            loss_simple = (self.nu + 1) / 2 * torch.log1p(t_sq / self.nu)
            if self.nu_max is not None:
                slope = (self.nu + 1) / (2 * (self.nu + self.nu_max))
                offset = (self.nu + 1) / 2 * math.log1p(self.nu_max / self.nu)
                loss_large = slope * (t_sq - self.nu_max) + offset
                loss_simple = torch.where(t_sq < self.nu_max, loss_simple, loss_large)
        else:
            loss_simple = t_sq / 2 + std.log()

        loss_simple -= self.loss_min

        if score_inner is not None:
            # extra loss term from score function in learned importance sampling (inner sampling)

            if self.loss_type == "student-t":
                w = (self.nu + 1) / (self.nu + t_sq)
                if self.nu_max is not None:
                    w = w.clamp(min=(self.nu + 1) / (self.nu + self.nu_max))
                advantage = w * (
                    Delta * delta / std**2 - Delta**2 / (2 * N * std**4) * (delta - Delta) ** 2
                )
            else:
                advantage = (
                    Delta * delta / std**2
                    + (std**2 - Delta**2) / (2 * N * std**4) * (delta - Delta) ** 2
                )

            # subtract constant baseline to minimize variance
            advantage = advantage - advantage.mean(dim=-1, keepdim=True)

            loss_score_inner = torch.mean(advantage.detach() * score_inner, dim=-1, keepdim=True)
        else:
            loss_score_inner = 0

        if score_outer is not None:
            # extra loss term from score function in learned importance sampling (outer sampling)
            advantage = loss_simple

            # leave-one-out baseline to avoid bias
            B = advantage.shape[0]
            if B > 1:
                # leave-one-out baseline to avoid bias
                batch_sum = advantage.detach().sum(dim=0, keepdim=True)
                baseline_outer = (batch_sum - advantage.detach()) / (B - 1)
                advantage = advantage - baseline_outer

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
            "std": std,
            "t_sq": t_sq,
        }
        return loss_full, diagnostics


class BoundaryLoss(nn.MSELoss):
    """Boundary condition loss term
    - Option to use MDMM instead of simple MSE loss
    """

    def __init__(
        self, mdmm: bool = True, num_lambdas: int = 1, std: float = 1e-2, damping: float = 1.0
    ):
        super().__init__()
        self.mdmm = mdmm
        self.damping = float(damping)
        self.scale = 1 / (2.0 * std**2)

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
