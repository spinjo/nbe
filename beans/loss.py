import math

import torch
from torch import nn


class REINFORCEStudentTLoss(nn.Module):
    def __init__(self, nu: float = 50, detach_std: bool = False):
        super().__init__()
        self.nu = nu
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
            # REINFORCE score correction for learned importance sampling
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
            raise NotImplementedError(
                "logprob_outer (outer REINFORCE) was tied to the dropped nsamples_y1 axis; "
                "restore it with the phi4/neff migration -- REWRITE decision 7"
            )
        reinforce_outer = torch.zeros_like(loss_nll)

        loss_full = loss_nll + reinforce_inner + reinforce_outer
        if not no_reduce:
            loss_full = loss_full.mean()
            loss_nll = loss_nll.mean()
            reinforce_inner = reinforce_inner.mean()
            reinforce_outer = reinforce_outer.mean()

        diagnostics = {
            "loss_nll": loss_nll,
            "loss_reinforce_inner": reinforce_inner,
            "loss_reinforce_outer": reinforce_outer,
            "Delta": Delta,
            "std": std,
            "t_sq": t_sq,
        }
        return loss_full, diagnostics
