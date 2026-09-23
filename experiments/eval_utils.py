"""Plot data for the setpoints and the x-dependence walk; the plotter never reads the config."""

import math

import torch

from beans.generator import pad_like


def validation_grid(n=1000):
    """Deterministic log-spaced z = y/T grid over [1e-2, 1e2]."""
    return torch.logspace(-2.0, 2.0, n)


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


def collision_breakdown_features(feats, breakdown, hubble, per_process, labels=None):
    """Record gain/loss/|net| rates, plus per-process copies named like coll_over_h[label] when
    there is more than one process."""
    _record_rates(feats, breakdown)
    record_feature(feats, "hubble", hubble)
    if len(per_process) > 1:
        for key, bd in per_process.items():
            _record_rates(feats, bd, f"[{(labels or {}).get(key, key)}]")


def phi_fit(f, energy, temperature, sign):
    """Fit Phi = log((1 + sign*f)/f) = (E - mu)/T to a line, least squares weighted by f*dE."""
    Phi = torch.log((1 + sign * f) / f)
    padded = torch.cat([energy[:1], energy, energy[-1:]])
    w = f * ((padded[2:] - padded[:-2]) / 2)  # trapezoidal dE
    W, Sx, Sy = w.sum(), (w * energy).sum(), (w * Phi).sum()
    Sxx, Sxy = (w * energy**2).sum(), (w * energy * Phi).sum()
    slope = (W * Sxy - Sx * Sy) / (W * Sxx - Sx**2)
    intercept = (Sy - slope * Sx) / W
    Phi_fit = slope * energy + intercept
    return {
        "energy_rel": (energy / temperature).detach().cpu(),
        "Phi_learned": Phi.detach().cpu(),
        "Phi_fit": Phi_fit.detach().cpu(),
        "temperature": (1 / slope).item(),
        "chem_potential": (-intercept / slope).item(),
        "wrmse": (torch.sum(w * (Phi - Phi_fit) ** 2) / W).sqrt().item(),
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
    f_true = particle._equilibrium_f(y)
    out = {
        "z": z,
        "f_true": f_true,
        "prob_true": equilibrium_density(particle, y),
        "y2f_true": y**2 * f_true,
    }
    if particle.generator is not None:  # EquilibriumParticle has no gamma mixture
        weights, conc, rate = particle.mixture_params()
        out |= {"weights": weights.squeeze(0), "conc": conc.squeeze(0), "rate": rate.squeeze(0)}
    learned = learned_vals(particle, y)
    fit = phi_fit(learned["f_learned"].to(y.device), particle.get_energy(y), T, particle.sign)
    out = {k: v.detach().cpu() for k, v in out.items()} | learned
    out["n_dist"] = int(out["weights"].shape[-1]) if "weights" in out else 0
    out["phi_fit"] = fit
    return out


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
