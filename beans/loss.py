import math

import torch
from torch import nn


class REINFORCEStudentTLoss(nn.Module):
    """Boltzmann equation loss term
    - StudentT distribution to model the Boltzmann violation (gaussian for nu->infty and Cauchy for nu->1)
    - Add score loss term if score is given (for correct gradients when sampling from learned distribution)
    """

    def __init__(self, nu: float = 50, clamp: float | None = None, detach_std: bool = False):
        super().__init__()
        self.nu = nu
        self.clamp = clamp
        self.detach_std = detach_std

        self.loss_min = math.log(torch.finfo(torch.get_default_dtype()).eps)

        self.eps = torch.finfo(torch.get_default_dtype()).eps
        self.tiny = torch.finfo(torch.get_default_dtype()).tiny ** 0.2

    def forward(
        self,
        delta: torch.Tensor,
        logprob_inner: torch.Tensor | None = None,
        logprob_outer: torch.Tensor | None = None,
        no_reduce: bool = False,
    ):
        if self.clamp is not None:
            med = delta.median(dim=-1, keepdim=True).values
            mad = (delta - med).abs().mean(dim=-1, keepdim=True)
            delta = delta.clamp(min=med - self.clamp * mad, max=med + self.clamp * mad)

        N = delta.shape[-1]
        Delta = delta.mean(dim=-1, keepdim=True)
        var = delta.var(dim=-1, keepdim=True, correction=1)
        std = (var.clamp(min=self.tiny) / N).sqrt().clamp(min=self.eps)
        if self.detach_std:
            std = std.detach()

        # loss_nll = - log prob_StudentT(Delta|mu=0,std=std,nu)
        t_sq = (Delta / std) ** 2
        loss_nll = (self.nu + 1) / 2 * torch.log1p(t_sq / self.nu) + torch.log(std) - self.loss_min

        if logprob_inner is not None:
            # extra loss term from score function in learned importance sampling (inner sampling)
            term1 = (self.nu + 1) / (self.nu + t_sq) * Delta * delta / std**2
            term2 = (
                self.nu
                * (std**2 - Delta**2)
                / (2 * N * std**2 * (self.nu * std**2 + Delta**2))
                * (delta - Delta) ** 2
            )
            reinforce_weight = term1 + term2

            # subtract leave-one-out baseline over inner samples to minimize variance
            sum_w = reinforce_weight.sum(dim=-1, keepdim=True)
            baseline_loo = (sum_w - reinforce_weight) / (N - 1)
            reinforce_weight = reinforce_weight - baseline_loo

            reinforce_inner = torch.mean(
                reinforce_weight.detach() * logprob_inner, dim=-1, keepdim=True
            )
        else:
            reinforce_inner = torch.zeros_like(loss_nll)

        if logprob_outer is not None:
            # extra loss term from score function in learned importance sampling (outer sampling)
            reinforce_weight = loss_nll

            N_y1 = reinforce_weight.shape[-2]
            if N_y1 == 1:
                # fall back to batch-averaged baseline (single outer sample per (x, particle))
                reinforce_weight = reinforce_weight - reinforce_weight.mean(dim=0, keepdim=True)
            else:
                # leave-one-out baseline along the nsamples_y1 axis
                sum_w = reinforce_weight.sum(dim=-2, keepdim=True)
                baseline_loo = (sum_w - reinforce_weight) / (N_y1 - 1)
                reinforce_weight = reinforce_weight - baseline_loo

            reinforce_outer = reinforce_weight.detach() * logprob_outer
        else:
            reinforce_outer = torch.zeros_like(loss_nll)

        ncrit = estimate_ncrit(loss_nll)["ncrit"]
        loss_full = loss_nll + reinforce_inner + reinforce_outer
        if not no_reduce:
            loss_full = loss_full.mean()
            loss_nll = loss_nll.mean()
            reinforce_inner = reinforce_inner.mean()
            reinforce_outer = reinforce_outer.mean()

        # assert torch.isfinite(delta).all()
        # if logprob_inner is not None:
        #    assert torch.isfinite(logprob_inner).all()
        # if logprob_outer is not None:
        #    assert torch.isfinite(logprob_outer).all()
        # assert torch.isfinite(loss_full).all()

        diagnostics = {
            "loss_nll": loss_nll,
            "loss_reinforce_inner": reinforce_inner,
            "loss_reinforce_outer": reinforce_outer,
            "Delta": Delta,
            "std": std,
            "t_sq": t_sq,
            "ncrit": ncrit,
        }
        return loss_full, diagnostics


def estimate_ncrit(loss_nll: torch.Tensor):
    """Critical N_y1 above which the LOO baseline beats the batch baseline
    for the outer REINFORCE term, at fixed total outer-sample budget."""
    L = loss_nll.squeeze(-1)
    N_y1 = L.shape[-1]
    if N_y1 == 1:
        nan = torch.full((), float("nan"), device=L.device, dtype=L.dtype)
        return {
            "sigma2": nan,
            "omega2": nan,
            "ncrit": nan,
        }

    sigma2 = L.var(dim=-1, correction=1).mean(dim=0)

    group_means = L.mean(dim=-1)
    omega2_raw = group_means.var(dim=0, correction=1)
    omega2 = (omega2_raw - sigma2 / N_y1).clamp(min=0.0)

    eps = torch.finfo(L.dtype).eps
    ncrit = 1.0 + sigma2 / omega2.clamp(min=eps)

    return {"sigma2": sigma2, "omega2": omega2, "ncrit": ncrit}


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
