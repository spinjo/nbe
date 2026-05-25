import torch


def trapezoidal_weights(x):
    dx = torch.zeros_like(x)
    dx[..., 1:-1] = (x[..., 2:] - x[..., :-2]) / 2
    dx[..., 0] = (x[..., 1] - x[..., 0]) / 2
    dx[..., -1] = (x[..., -1] - x[..., -2]) / 2
    return dx


def least_squares_linear_fit(x, y, w):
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


def fit_temperature_chem_potential(particle, zmin=1e-5, zmax=10, steps=500):
    """Per-x weighted linear fit of Phi = (E - mu) / T from the learned distribution.

    Assumes the particle cache is already filled. Returns (temperature_fit,
    chem_potential_fit, wrmse), each with the same leading shape as the cached x.
    The default `steps` is modest because the fit is batched over every cached x
    (unlike the single-point fixed-x fit); 500 matches 1/T to ~1e-4 in tests.
    """
    mass = particle.get_mass()
    T = particle.temperature
    m_over_T = mass / T
    zmax_per_x = (2 * zmax * m_over_T + zmax**2).sqrt()
    t_frac = torch.linspace(0, 1, steps, device=mass.device, dtype=mass.dtype)
    z = zmin + (zmax_per_x.unsqueeze(-1) - zmin) * t_frac
    y = z * T
    energy = particle.get_energy(y)
    f_learned = particle.get_f(y)
    Phi_learned = torch.log((1 + particle.sign * f_learned) / f_learned)
    w = f_learned * trapezoidal_weights(energy)
    slope, intercept, wrmse = least_squares_linear_fit(energy, Phi_learned, w)
    temperature_fit = 1 / slope
    chem_potential_fit = intercept * T
    return temperature_fit, chem_potential_fit, wrmse
