"""Per-setpoint and x-dependence plot data, shared by the marching experiments.

Every scalar the plotter needs is carried in the returned vals dict, so the plotter never reads the
config: cfg.particle0 is wrong for phi4_n's per-species temperatures."""

import math

import torch


def trapezoidal_weights(x):
    """Trapezoidal quadrature weights for a possibly non-uniform grid x, same shape as x."""
    dx = torch.zeros_like(x)
    dx[..., 1:-1] = (x[..., 2:] - x[..., :-2]) / 2
    dx[..., 0] = (x[..., 1] - x[..., 0]) / 2
    dx[..., -1] = (x[..., -1] - x[..., -2]) / 2
    return dx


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
    # append one x-point; std=None -> a deterministic line, a std -> errorbars
    f = feats.setdefault(name, {"mean": []})
    f["mean"].append(value)
    if std is not None:
        f.setdefault("std", []).append(std)


def _se_of_mean(std):
    # error bar on the plotted mean over the Ns outer samples: the per-sample MC errors add in
    # quadrature and divide by Ns
    return float(std.reshape(-1).square().sum().sqrt() / std.numel())


def _abs_std(bd):
    # std of |C/H| from the signed per-sample mean/std by the folded normal Var|X| = Var X
    # + (E X)^2 - (E|X|)^2; substituting E|X| ~ |E X| cancels the correction identically
    m, s = bd.net, bd.net_std.clamp(min=torch.finfo(bd.net_std.dtype).tiny)
    z = m / s
    e_abs = s * math.sqrt(2 / math.pi) * torch.exp(-0.5 * z**2) + m * torch.erf(z / math.sqrt(2))
    var = (s**2 + m**2 - e_abs**2).clamp(min=0.0)
    return _se_of_mean(var.sqrt())


def process_labels(bath, *, by_repr=None, by_class=None):
    """Display label per bath.process_keys() entry, for collision_breakdown_features' labels.

    The breakdown is keyed by process_keys() (class-qualified), so a table keyed by bare repr or by
    class name has to be joined through process_list rather than looked up directly."""
    out = {}
    for proc, key in zip(bath.process_list, bath.process_keys(), strict=True):
        label = (by_repr or {}).get(repr(proc)) or (by_class or {}).get(type(proc).__name__)
        out[key] = label or key
    return out


def collision_breakdown_features(feats, breakdown, hubble, *, per_process=None, labels=None):
    """Record the combined gain/loss/net rate features at Hubble rate hubble.

    per_process (process_key -> CollisionBreakdown) additionally records per-process copies under
    bracketed names like coll_over_h[2<->3], which the xdependence plotter matches by prefix;
    labels maps process keys to display strings (see process_labels)."""
    record_feature(
        feats, "gain_over_h", breakdown.gain.mean().item(), _se_of_mean(breakdown.gain_std)
    )
    record_feature(
        feats, "loss_over_h", breakdown.loss.mean().item(), _se_of_mean(breakdown.loss_std)
    )
    # |net| paired with the std of |net| (not of the signed net): near the freeze-out zero crossing
    # the signed std exceeds E[|net|], and mean-std would go negative on a log axis
    record_feature(feats, "coll_over_h", breakdown.net.abs().mean().item(), _abs_std(breakdown))
    record_feature(feats, "hubble", hubble)
    for key, bd in (per_process or {}).items():
        label = (labels or {}).get(key, key)
        record_feature(
            feats, f"gain_over_h[{label}]", bd.gain.mean().item(), _se_of_mean(bd.gain_std)
        )
        record_feature(
            feats, f"loss_over_h[{label}]", bd.loss.mean().item(), _se_of_mean(bd.loss_std)
        )
        record_feature(feats, f"coll_over_h[{label}]", bd.net.abs().mean().item(), _abs_std(bd))


def phi_fit(f_learned, energy, temperature, sign):
    """Fit Phi(E) = (E - mu)/T to a line weighted by f*dE; returns the arrays and (T, mu, wrmse).

    f = 1/(exp((E - mu)/T) - sign), so Phi = log((1 + sign*f)/f) = (E - mu)/T: slope = 1/T and
    intercept = -mu/T. Same sign convention as particle.chem_pot."""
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
    """Learned f, y^2 f and sampling density on a momentum grid at the particle's current x (B=1).

    Returns (f, vals): the plot arrays are on the host, f stays on the device for the callers that
    go on to fit Phi(E) to it."""
    yb = y.unsqueeze(0)
    f_learned = particle.get_f(yb).squeeze(0)
    return f_learned, {
        "f_learned": f_learned.detach().cpu(),
        "y2f_learned": (y**2 * f_learned).detach().cpu(),
        "prob_learned": particle.get_log_prob(yb).exp().squeeze(0).detach().cpu(),
    }


def setpoint_vals(particle, z):
    """Learned-vs-equilibrium distribution + Phi fits at the particle's current x; B=1, z = y/T."""
    T = particle.temperature
    y = z * T
    f_learned, vals = learned_vals(particle, y)
    f_true = particle._equilibrium_f(y)
    mixture = {"n_dist": 0}  # the trainable EquilibriumParticle carries no gamma mixture
    if particle.generator is not None:
        weights, conc, rate = particle.mixture_params()
        mixture = {
            "weights": weights.squeeze(0).detach().cpu(),
            "conc": conc.squeeze(0).detach().cpu(),
            "rate": rate.squeeze(0).detach().cpu(),
            "n_dist": int(weights.shape[-1]),
        }
    return {
        **vals,
        "z": z.detach().cpu(),
        "f_true": f_true.detach().cpu(),
        "prob_true": particle.equilibrium_density(y).detach().cpu(),
        "y2f_true": (y**2 * f_true).detach().cpu(),
        **mixture,
        "phi_fit": phi_fit(f_learned, particle.get_energy(y), T, particle.sign),
    }


def xdependence_point(particle, y_grid, n_start=None, e_start=None):
    """Scalar moments and (T, mu) from a Phi fit at the particle's current x (B=1).

    The caller adds the |C/H| features; n_start/e_start are the boundary abundance/energy density
    at x0. Whether n(x)/n(x0) and e(x)/e(x0) are conservation meters is the caller's physics: they
    are for an elastic 2<->2 collision at fixed mass, and are not for neff, best's 2<->3, or a
    species whose comoving mass grows."""
    T = particle.temperature
    n = particle.get_number_density().mean().item()
    n_eq = particle.equilibrium_partner.get_number_density().mean().item()
    e = particle.get_energy_density().mean().item()
    fit = phi_fit(
        particle.get_f(y_grid.unsqueeze(0)).squeeze(0),
        particle.get_energy(y_grid),
        T,
        particle.sign,
    )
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
