import torch


def least_squares_linear_fit(x, y):
    # closed-form solution for linear fit, using log-weights in x-space
    diff = x.diff(dim=-1) / 2
    w = 1 / torch.cat([diff, diff[..., [-1]]], dim=-1)
    W = w.sum(dim=-1)
    Sx = (w * x).sum(dim=-1)
    Sy = (w * y).sum(dim=-1)
    Sxx = (w * x**2).sum(dim=-1)
    Sxy = (w * x * y).sum(dim=-1)
    slope = (W * Sxy - Sx * Sy) / (W * Sxx - Sx**2)
    intercept = (Sy - slope * Sx) / W

    yhat = slope.unsqueeze(-1) * x + intercept.unsqueeze(-1)
    wrmse = torch.sqrt(torch.sum(w * (y - yhat) ** 2, dim=-1) / W)
    return slope, intercept, wrmse
