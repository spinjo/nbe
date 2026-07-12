"""Per-setpoint and x-dependence plot data for the phi4 freeze-out experiments.

Every scalar the plotter needs is carried in the returned vals dict, so the plotter stays physics-free
(it must never read cfg.particle0, which is wrong for phi4_n's per-species temperatures)."""

import math

import torch

from experiments.utils import least_squares_linear_fit, trapezoidal_weights


def restore_fn(cfg, trajectory):
    # nearest snapshot (default; param-space interpolation is unreliable, see trajectory.py) or interpolated
    interp = getattr(cfg.evaluation, "interpolate", False)
    return trajectory.restore_interpolated if interp else trajectory.restore_nearest


def setpoint_logxs(cfg, trajectory):
    # logx's for the per-setpoint plots: all committed, an explicit list (in x), or a default handful
    logxs = trajectory.logxs
    if not logxs:
        return []
    ev = cfg.evaluation
    if getattr(ev, "setpoints_from_training", False):
        sel = list(logxs)
    elif getattr(ev, "setpoints", None):
        sel = sorted(math.log(float(s)) for s in ev.setpoints)
    else:
        idx = torch.linspace(0, len(logxs) - 1, min(5, len(logxs))).round().long().tolist()
        sel = [logxs[i] for i in dict.fromkeys(idx)]
    if len(sel) > 12:  # cap pages over a long adaptive march
        idx = torch.linspace(0, len(sel) - 1, 12).round().long().tolist()
        sel = [sel[i] for i in dict.fromkeys(idx)]
    return sel


def record_feature(feats, name, value, std=None):
    # append one x-point; std=None -> a deterministic line, a std -> errorbars
    f = feats.setdefault(name, {"mean": []})
    f["mean"].append(value)
    if std is not None:
        f.setdefault("std", []).append(std)


def collision_breakdown_features(feats, breakdown):
    record_feature(
        feats, "gain_over_h", breakdown.gain.mean().item(), breakdown.gain_std.mean().item()
    )
    record_feature(
        feats, "loss_over_h", breakdown.loss.mean().item(), breakdown.loss_std.mean().item()
    )
    record_feature(
        feats, "coll_over_h", breakdown.net.abs().mean().item(), breakdown.net_std.mean().item()
    )
    record_feature(feats, "hubble", breakdown.hubble.mean().item())


def phi_fit(f_learned, energy, temperature, sign, *, form):
    """Fit Phi(E) = (E + mu)/T to a line, weighted by f*dE; returns fit arrays + recovered (T, mu, wrmse).

    `log` keeps the whole grid; `linear` masks the high-E tail (z < 10) where f underflows."""
    if form == "log":
        Phi = torch.log((1 + sign * f_learned) / f_learned)
        mask = torch.ones_like(energy, dtype=torch.bool)
    else:
        Phi = -torch.log(f_learned / (1 + sign * f_learned))
        mask = (energy / temperature) < 10
    E, Phi_m = energy[mask], Phi[mask]
    w = f_learned[mask] * trapezoidal_weights(E)
    slope, intercept, wrmse = least_squares_linear_fit(E, Phi_m, w)
    Phi_fit = slope * E + intercept
    return {
        "energy_rel": (E / temperature).detach().cpu(),
        "Phi_learned": Phi_m.detach().cpu(),
        "Phi_fit": Phi_fit.detach().cpu(),
        "temperature": (1 / slope).item(),
        "chem_potential": (intercept / slope).item(),  # mu = intercept*T, T = 1/slope
        "wrmse": wrmse.item(),
    }


def setpoint_vals(particle, z, *, exact_eta=True):
    """Learned-vs-equilibrium distribution + Phi fits at the particle's current x; expects B=1, z = y/T."""
    T = particle.temperature
    y = z * T
    yb = y.unsqueeze(0)
    f_learned = particle.get_f(yb).squeeze(0)
    prob_learned = particle.get_log_prob(yb).exp().squeeze(0)
    f_true = particle._equilibrium_f(y)
    prob_true = particle.equilibrium_density(y, exact_eta=exact_eta)
    energy = particle.get_energy(y)
    # gamma-mixture components (LearnedParticle only); the trainable EquilibriumParticle has no mixture,
    # so it reports empty component arrays (n_dist=0 -> the mixture plot page is skipped for it).
    gen = getattr(particle, "generator", None)
    if gen is not None:
        log_w, conc, rate = gen.generator._unpack_params(particle._state.gen_params)
        weights, conc, rate = log_w.exp().squeeze(0), conc.squeeze(0), rate.squeeze(0)
        n_dist = int(log_w.shape[-1])
    else:
        weights = conc = rate = z.new_zeros(0)
        n_dist = 0
    sign = particle.sign
    return {
        "z": z.detach().cpu(),
        "f_learned": f_learned.detach().cpu(),
        "f_true": f_true.detach().cpu(),
        "prob_learned": prob_learned.detach().cpu(),
        "prob_true": prob_true.detach().cpu(),
        "y2f_learned": (y**2 * f_learned).detach().cpu(),
        "y2f_true": (y**2 * f_true).detach().cpu(),
        "weights": weights.detach().cpu(),
        "conc": conc.detach().cpu(),
        "rate": rate.detach().cpu(),
        "n_dist": n_dist,
        "temperature": T,
        "mass": particle.get_mass().mean().item(),
        "m_over_T": particle.get_mass().mean().item() / T,
        "is_boson": bool(particle.is_boson),
        "linear_fit": phi_fit(f_learned, energy, T, sign, form="linear"),
        "log_fit": phi_fit(f_learned, energy, T, sign, form="log"),
    }


def xdependence_point(particle, y_grid, n_start=None):
    """Scalar moments + (T, mu) from a log Phi fit at the particle's current x (B=1); caller adds |C/H|.

    n_start = the boundary abundance n(x0). The elastic 2<->2 collision conserves n exactly, so
    n(x)/n(x0) is the pure solver-error meter (== 1 when the solve is good) -- the honest accuracy
    test, distinct from the relic n/n_eq (which rises as the mass suppresses n_eq)."""
    T = particle.temperature
    n = particle.get_number_density().mean().item()
    n_eq = particle.equilibrium_partner.get_number_density().mean().item()
    fit = phi_fit(
        particle.get_f(y_grid.unsqueeze(0)).squeeze(0),
        particle.get_energy(y_grid),
        T,
        particle.sign,
        form="log",
    )
    return {
        "n": n,
        "n_eq": n_eq,
        "n_over_n_eq": n / n_eq,
        "n_over_n_start": n / n_start if n_start else float("nan"),
        "eta_density": particle.get_eta_density().mean().item(),
        "energy_density": particle.get_energy_density().mean().item(),
        "pressure_density": particle.get_pressure_density().mean().item(),
        "m_over_T": particle.get_mass().mean().item() / T,
        "temperature": fit["temperature"],
        "chem_potential": fit["chem_potential"],
    }
