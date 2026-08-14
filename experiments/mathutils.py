"""Small generic numerics shared by the evaluation and plotting paths."""

import torch


def trapezoidal_weights(x):
    """Trapezoidal quadrature weights for a (possibly non-uniform) grid `x`, same shape as `x`."""
    dx = torch.zeros_like(x)
    dx[..., 1:-1] = (x[..., 2:] - x[..., :-2]) / 2
    dx[..., 0] = (x[..., 1] - x[..., 0]) / 2
    dx[..., -1] = (x[..., -1] - x[..., -2]) / 2
    return dx


def least_squares_linear_fit(x, y, w):
    """(slope, intercept, weighted rmse) of the w-weighted least-squares line through (x, y).

    Batched over leading axes; the fit runs along the last one. A degenerate design (zero total
    weight, or every x identical) yields nan rather than raising.
    """
    W = w.sum(dim=-1)
    Sx = (w * x).sum(dim=-1)
    Sy = (w * y).sum(dim=-1)
    Sxx = (w * x**2).sum(dim=-1)
    Sxy = (w * x * y).sum(dim=-1)
    nan = torch.full_like(W, float("nan"))
    det = W * Sxx - Sx**2
    slope = torch.where(det != 0, (W * Sxy - Sx * Sy) / torch.where(det != 0, det, 1.0), nan)
    intercept = torch.where(W != 0, (Sy - slope * Sx) / torch.where(W != 0, W, 1.0), nan)

    yhat = slope.unsqueeze(-1) * x + intercept.unsqueeze(-1)
    mse = torch.sum(w * (y - yhat) ** 2, dim=-1)
    wrmse = torch.where(W != 0, (mse / torch.where(W != 0, W, 1.0)).sqrt(), nan)
    return slope, intercept, wrmse
