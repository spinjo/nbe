"""Plot data for the setpoints and the x-dependence walk; the plotter never reads the config."""

import math

import torch

from beans.generator import pad_like

Z_DECADES = (-2.0, 2.0)  # log10(y/T) window the validation grid spans


def validation_grid(n=1000):
    """Deterministic log-spaced z = y/T grid over the validation window."""
    return torch.logspace(*Z_DECADES, n)


def trapezoidal_weights(x):
    """Trapezoidal quadrature weights for a possibly non-uniform grid x, same shape as x."""
    padded = torch.cat([x[..., :1], x, x[..., -1:]], dim=-1)
    return (padded[..., 2:] - padded[..., :-2]) / 2


def least_squares_linear_fit(x, y, w):
    """(slope, intercept, weighted rmse) of the w-weighted least-squares line through (x, y)."""
    W = w.sum(dim=-1)
    Sx = (w * x).sum(dim=-1)
    Sy = (w * y).sum(dim=-1)
    Sxx = (w * x**2).sum(dim=-1)
    Sxy = (w * x * y).sum(dim=-1)
    slope = (W * Sxy - Sx * Sy) / (W * Sxx - Sx**2)
    intercept = (Sy - slope * Sx) / W
    yhat = slope.unsqueeze(-1) * x + intercept.unsqueeze(-1)
    wrmse = (torch.sum(w * (y - yhat) ** 2, dim=-1) / W).sqrt()
    return slope, intercept, wrmse


def record_feature(feats, name, value, std=None):
    """Append one x-point; with a std the feature is plotted with errorbars."""
    f = feats.setdefault(name, {"mean": []})
    f["mean"].append(value)
    if std is not None:
        f.setdefault("std", []).append(std)


def _se_of_mean(std):
    return float(std.square().sum().sqrt() / std.numel())


def _abs_std(bd):
    # folded normal: near a zero crossing the signed std exceeds E|net|, which a log axis can't show
    m, s = bd.net, bd.net_std.clamp(min=torch.finfo(bd.net_std.dtype).tiny)
    z = m / s
    e_abs = s * math.sqrt(2 / math.pi) * torch.exp(-0.5 * z**2) + m * torch.erf(z / math.sqrt(2))
    var = (s**2 + m**2 - e_abs**2).clamp(min=0.0)
    return _se_of_mean(var.sqrt())


def _record_rates(feats, bd, suffix=""):
    record_feature(feats, f"gain_over_h{suffix}", bd.gain.mean().item(), _se_of_mean(bd.gain_std))
    record_feature(feats, f"loss_over_h{suffix}", bd.loss.mean().item(), _se_of_mean(bd.loss_std))
    record_feature(feats, f"coll_over_h{suffix}", bd.net.abs().mean().item(), _abs_std(bd))


def process_labels(bath, table):
    """Display label per bath.process_keys() entry, from a table keyed by process repr or class."""
    return {
        key: table.get(repr(proc)) or table.get(type(proc).__name__) or key
        for proc, key in zip(bath.process_list, bath.process_keys(), strict=True)
    }


def collision_breakdown_features(feats, breakdown, hubble, *, per_process=None, labels=None):
    """Record gain/loss/|net| rates, plus per-process copies named like coll_over_h[label]."""
    _record_rates(feats, breakdown)
    record_feature(feats, "hubble", hubble)
    for key, bd in (per_process or {}).items():
        _record_rates(feats, bd, f"[{(labels or {}).get(key, key)}]")


def phi_fit(f_learned, energy, temperature, sign):
    """Fit Phi = log((1 + sign*f)/f) = (E - mu)/T to a line weighted by f*dE."""
    Phi = torch.log((1 + sign * f_learned) / f_learned)
    w = f_learned * trapezoidal_weights(energy)
    slope, intercept, wrmse = least_squares_linear_fit(energy, Phi, w)
    Phi_fit = slope * energy + intercept
    return {
        "energy_rel": (energy / temperature).detach().cpu(),
        "Phi_learned": Phi.detach().cpu(),
        "Phi_fit": Phi_fit.detach().cpu(),
        "temperature": (1 / slope).item(),
        "chem_potential": (-intercept / slope).item(),
        "wrmse": wrmse.item(),
    }


def learned_vals(particle, y):
    """Host copies of the learned f, y^2 f and sampling density on a momentum grid (B=1)."""
    yb = y.unsqueeze(0)
    f_learned = particle.get_f(yb).squeeze(0)
    return {
        "f_learned": f_learned.detach().cpu(),
        "y2f_learned": (y**2 * f_learned).detach().cpu(),
        "prob_learned": particle.get_log_prob(yb).exp().squeeze(0).detach().cpu(),
    }


def equilibrium_eta(particle):
    """The eta normalizing equilibrium_density: the partner's, except for the massless boson, whose
    truncated k-series sits low and which takes the analytic dofs*T^2/24."""
    eta = (particle.equilibrium_partner or particle).eta_density
    if not particle.is_boson or particle._mass != 0:
        return eta
    return eta.new_full(eta.shape, particle.dofs * particle.temperature**2 / 24)


def equilibrium_density(particle, y):
    """Exact closed-form equilibrium sampling density at T0; the Bose k-series is too inaccurate at
    small y/T."""
    energy = particle.get_energy(y)
    eta = pad_like(equilibrium_eta(particle), y)
    return particle.dofs * y**2 / (4 * math.pi**2 * energy * eta) * particle._equilibrium_f(y)


def setpoint_vals(particle, z):
    """Learned-vs-equilibrium distribution + Phi fit at the particle's current x; B=1, z = y/T."""
    T = particle.temperature
    y = z * T
    vals = learned_vals(particle, y)
    f_true = particle._equilibrium_f(y)
    host = {
        "z": z,
        "f_true": f_true,
        "prob_true": equilibrium_density(particle, y),
        "y2f_true": y**2 * f_true,
    }
    mixture = {"n_dist": 0}  # EquilibriumParticle has no gamma mixture
    if particle.generator is not None:
        weights, conc, rate = particle.mixture_params()
        host |= {"weights": weights.squeeze(0), "conc": conc.squeeze(0), "rate": rate.squeeze(0)}
        mixture = {"n_dist": int(weights.shape[-1])}
    f_learned = vals["f_learned"].to(y.device)
    return {
        **vals,
        **{k: v.detach().cpu() for k, v in host.items()},
        **mixture,
        "phi_fit": phi_fit(f_learned, particle.get_energy(y), T, particle.sign),
    }


def xdependence_point(particle, y_grid, n_start=None, e_start=None):
    """Scalar moments and the Phi-fit (T, mu) at the particle's current x (B=1)."""
    T = particle.temperature
    n = particle.get_number_density().mean().item()
    n_eq = particle.equilibrium_partner.get_number_density().mean().item()
    e = particle.get_energy_density().mean().item()
    f = particle.get_f(y_grid.unsqueeze(0)).squeeze(0)
    fit = phi_fit(f, particle.get_energy(y_grid), T, particle.sign)
    return {
        "n": n,
        "n_eq": n_eq,
        "n_over_n_eq": n / n_eq,
        "n_over_n_start": n / n_start if n_start else float("nan"),
        "e_over_e_start": e / e_start if e_start else float("nan"),
        "eta_density": particle.get_eta_density().mean().item(),
        "energy_density": e,
        "pressure_density": particle.get_pressure_density().mean().item(),
        "m_over_T": particle.get_mass().mean().item() / T,
        "temperature": fit["temperature"],
        "chem_potential": fit["chem_potential"],
    }
