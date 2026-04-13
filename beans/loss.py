import math

import torch
from torch import nn


class REINFORCEStudentTLoss(nn.Module):
    """Boltzmann equation loss term
    - StudentT distribution to model the Boltzmann violation (gaussian for nu->infty and Cauchy for nu->1)
    - Add score loss term if score is given (for correct gradients when sampling from learned distribution)
    """

    def __init__(self, nu: float = 50):
        super().__init__()
        self.nu = nu
        self.loss_min = math.log(torch.finfo(torch.float64).eps)

    def forward(
        self,
        delta: torch.Tensor,
        logprob_inner: torch.Tensor | None = None,
        logprob_outer: torch.Tensor | None = None,
        eps: float | None = None,
        no_reduce: bool = False,
    ):
        eps = torch.finfo(delta.dtype).eps if eps is None else eps
        assert torch.isfinite(delta).all()
        if logprob_inner is not None:
            assert torch.isfinite(logprob_inner).all()
        if logprob_outer is not None:
            assert torch.isfinite(logprob_outer).all()

        N = delta.shape[-1]
        Delta = delta.mean(dim=-1, keepdim=True)
        std = delta.std(dim=-1, keepdim=True) / math.sqrt(N)
        std = std.clamp(min=eps)

        # loss_nll = - log prob_StudentT(Delta|mu=0,std=std,nu)
        t_sq = (Delta / std) ** 2
        loss_nll = (self.nu + 1) / 2 * torch.log1p(t_sq / self.nu) + torch.log(std) - self.loss_min

        if logprob_inner is not None:
            # extra loss term from score function in learned importance sampling (inner sampling)
            term1 = (self.nu + 1) / (self.nu + t_sq) * Delta * delta / std**2
            term2 = (
                self.nu
                * (std**2 - Delta**2)
                / (2 * N * std**4)
                / (self.nu + t_sq)
                * (delta - Delta) ** 2
            )
            reinforce_weight = term1 + term2

            # subtract constant baseline to minimize variance
            reinforce_weight = reinforce_weight - reinforce_weight.mean(dim=-1, keepdim=True)

            reinforce_inner = torch.mean(
                reinforce_weight.detach() * logprob_inner, dim=-1, keepdim=True
            )
        else:
            reinforce_inner = 0

        if logprob_outer is not None:
            # extra loss term from score function in learned importance sampling (outer sampling)
            reinforce_weight = loss_nll

            # subtract constant baseline to minimize variance
            batch_dims = tuple(range(reinforce_weight.ndim - 1))
            reinforce_weight = reinforce_weight - reinforce_weight.mean(
                dim=batch_dims, keepdim=True
            )

            reinforce_outer = reinforce_weight.detach() * logprob_outer
        else:
            reinforce_outer = 0

        loss_full = loss_nll + reinforce_inner + reinforce_outer
        assert torch.isfinite(loss_full).all()
        if not no_reduce:
            loss_full = loss_full.mean()
            loss_nll = loss_nll.mean()
            reinforce_inner = (
                reinforce_inner.mean()
                if isinstance(reinforce_inner, torch.Tensor)
                else reinforce_inner
            )
            reinforce_outer = (
                reinforce_outer.mean()
                if isinstance(reinforce_outer, torch.Tensor)
                else reinforce_outer
            )

        diagnostics = {
            "loss_nll": loss_nll,
            "loss_reinforce_inner": reinforce_inner,
            "loss_reinforce_outer": reinforce_outer,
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
