import math

import pytest
import torch

from beans.loss import REINFORCEStudentTLoss


@pytest.fixture(autouse=True)
def _fp64():
    torch.set_default_dtype(torch.float64)


def _studentt_nll(delta, nu):
    """Independent recomputation of the per-(x, particle) StudentT NLL the loss reports."""
    N = delta.shape[-1]
    Delta = delta.mean(dim=-1, keepdim=True)
    std = (delta.var(dim=-1, keepdim=True, correction=1) / N).sqrt()
    t_sq = (Delta / std) ** 2
    loss_min = math.log(torch.finfo(torch.get_default_dtype()).eps)
    return (nu + 1) / 2 * torch.log1p(t_sq / nu) + torch.log(std) - loss_min


def test_nll_only_matches_formula():
    """logprob_inner=logprob_outer=None -> loss is the mean StudentT NLL; reinforce terms vanish"""
    loss_fn = REINFORCEStudentTLoss(nu=50)
    delta = torch.tensor([[0.3, -0.1, 0.2, 0.05, -0.2, 0.11]])  # (1, N)

    loss, diag = loss_fn(delta)

    torch.testing.assert_close(loss, _studentt_nll(delta, nu=50).mean())
    torch.testing.assert_close(diag["loss_nll"], _studentt_nll(delta, nu=50).mean())
    assert diag["loss_reinforce_inner"] == 0.0
    assert diag["loss_reinforce_outer"] == 0.0
    assert set(diag) == {
        "loss_nll",
        "loss_reinforce_inner",
        "loss_reinforce_outer",
        "Delta",
        "std",
        "t_sq",
    }


def test_inner_reinforce_finite():
    """The inner-REINFORCE score term (LOO over the last/nsamples axis) stays finite and is added in."""
    loss_fn = REINFORCEStudentTLoss(nu=50)
    delta = torch.tensor([[0.3, -0.1, 0.2, 0.05, -0.2, 0.11]])
    logprob_inner = torch.tensor([[-1.0, -0.5, -2.0, -1.5, -0.3, -0.8]])

    loss, diag = loss_fn(delta, logprob_inner=logprob_inner)
    assert torch.isfinite(loss)
    assert torch.isfinite(diag["loss_reinforce_inner"])
    # the inner term is generally nonzero, so the full loss differs from the bare NLL
    assert not torch.allclose(loss, diag["loss_nll"])


def test_logprob_outer_raises():
    """The outer-REINFORCE path is deferred behind a clear error (tied to the dropped axis)."""
    loss_fn = REINFORCEStudentTLoss(nu=50)
    delta = torch.tensor([[0.3, -0.1, 0.2, 0.05]])
    with pytest.raises(NotImplementedError, match="nsamples_y1"):
        loss_fn(delta, logprob_outer=torch.zeros_like(delta))


def test_canonical_3d_shape():
    """Works on the canonical (batchsize, num_particles, nsamples) shape; no_reduce keeps (B, np, 1)."""
    loss_fn = REINFORCEStudentTLoss(nu=100)
    delta = torch.randn(4, 2, 32)
    logprob_inner = torch.randn(4, 2, 32)

    loss, diag = loss_fn(delta, logprob_inner=logprob_inner)
    assert loss.ndim == 0 and torch.isfinite(loss)

    loss_nr, _ = loss_fn(delta, logprob_inner=logprob_inner, no_reduce=True)
    assert loss_nr.shape == (4, 2, 1)
    assert torch.isfinite(loss_nr).all()
