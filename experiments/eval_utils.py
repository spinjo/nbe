"""Per-setpoint and x-dependence plot data, shared by the marching experiments (phi4/phi4_n/best/neff).

Every scalar the plotter needs is carried in the returned vals dict, so the plotter stays physics-free
(it must never read cfg.particle0, which is wrong for phi4_n's per-species temperatures)."""

import math

import torch

from experiments.mathutils import least_squares_linear_fit, trapezoidal_weights


def setpoint_logxs(cfg, trajectory):
    # logx's for the per-setpoint plots: all committed, an explicit list (in x), or a default handful
    logxs = trajectory.logxs
    if not logxs:
        return []
    ev = cfg.evaluation
    if ev.setpoints_from_training:
        sel = list(logxs)
    elif ev.setpoints:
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


def _se_of_mean(std):
    # error bar on the PLOTTED value, which is a mean over the Ns outer samples: the per-sample MC
    # errors add in quadrature and divide by Ns, so this is ~sqrt(Ns) below their mean
    return float(std.reshape(-1).square().sum().sqrt() / std.numel())


def _abs_std(bd):
    # std of |C/H| from the signed per-sample mean/std, folded normal: Var|X| = Var X + (E X)^2
    # - (E|X|)^2 with E|X| = s*sqrt(2/pi)*exp(-m^2/2s^2) + m*erf(m/(s*sqrt2)). Substituting
    # E|X| ~ |E X| instead cancels the correction identically and leaves std(X).
    m, s = bd.net, bd.net_std.clamp(min=torch.finfo(bd.net_std.dtype).tiny)
    z = m / s
    e_abs = s * math.sqrt(2 / math.pi) * torch.exp(-0.5 * z**2) + m * torch.erf(z / math.sqrt(2))
    var = (s**2 + m**2 - e_abs**2).clamp(min=0.0)
    return _se_of_mean(var.sqrt())


def process_labels(bath, *, by_repr=None, by_class=None):
    """Display label per `bath.process_keys()` entry, for collision_breakdown_features' `labels`.

    The breakdown is keyed by process_keys() (class-qualified), so a table keyed by bare repr or by
    class name has to be joined through process_list rather than looked up directly."""
    out = {}
    for proc, key in zip(bath.process_list, bath.process_keys(), strict=True):
        label = (by_repr or {}).get(repr(proc)) or (by_class or {}).get(type(proc).__name__)
        out[key] = label or key
    return out


def collision_breakdown_features(feats, breakdown, *, per_process=None, labels=None):
    """Record the combined gain/loss/net rate features; `per_process` (dict process_key ->
    CollisionBreakdown, from Bath.get_collision_breakdown(by_process=True)) additionally records
    per-process copies under bracketed names like "coll_over_h[2<->3]" -- the xdependence plotter
    matches them by prefix. `labels` maps process keys to display strings (see process_labels)."""
    record_feature(
        feats, "gain_over_h", breakdown.gain.mean().item(), _se_of_mean(breakdown.gain_std)
    )
    record_feature(
        feats, "loss_over_h", breakdown.loss.mean().item(), _se_of_mean(breakdown.loss_std)
    )
    # |net| paired with the std of |net| (not of the signed net): near the freeze-out zero crossing
    # the signed std exceeds E[|net|], and mean-std would go negative on a log axis
    record_feature(feats, "coll_over_h", breakdown.net.abs().mean().item(), _abs_std(breakdown))
    record_feature(feats, "hubble", breakdown.hubble.mean().item())
    for key, bd in (per_process or {}).items():
        label = (labels or {}).get(key, key)
        record_feature(
            feats, f"gain_over_h[{label}]", bd.gain.mean().item(), _se_of_mean(bd.gain_std)
        )
        record_feature(
            feats, f"loss_over_h[{label}]", bd.loss.mean().item(), _se_of_mean(bd.loss_std)
        )
        record_feature(feats, f"coll_over_h[{label}]", bd.net.abs().mean().item(), _abs_std(bd))


def phi_fit(f_learned, energy, temperature, sign, *, form):
    """Fit Phi(E) = (E - mu)/T to a line, weighted by f*dE; returns fit arrays + recovered (T, mu, wrmse).

    f = 1/(exp((E - mu)/T) - sign), so Phi = log((1 + sign*f)/f) = (E - mu)/T: slope = 1/T and
    intercept = -mu/T, hence mu = -intercept*T. Same sign convention as particle.chem_pot.

    The two forms differ ONLY in the fit range (Phi itself is the same expression either way):
    `log` keeps the whole grid, `linear` drops the E/T >= 10 tail where f underflows. The names are
    the downstream plot's axis scale, not two numerical routes."""
    Phi = torch.log((1 + sign * f_learned) / f_learned)
    if form == "log":
        mask = torch.ones_like(energy, dtype=torch.bool)
    else:
        mask = (energy / temperature) < 10  # E/T, not z: E != y for a massive species
    E, Phi_m = energy[mask], Phi[mask]
    w = f_learned[mask] * trapezoidal_weights(E)
    slope, intercept, wrmse = least_squares_linear_fit(E, Phi_m, w)
    Phi_fit = slope * E + intercept
    return {
        "energy_rel": (E / temperature).detach().cpu(),
        "Phi_learned": Phi_m.detach().cpu(),
        "Phi_fit": Phi_fit.detach().cpu(),
        "temperature": (1 / slope).item(),
        "chem_potential": (-intercept / slope).item(),  # mu = -intercept*T, T = 1/slope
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
    gen = particle.generator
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


def xdependence_point(particle, y_grid, n_start=None, e_start=None):
    """Scalar moments + (T, mu) from a log Phi fit at the particle's current x (B=1); caller adds |C/H|.

    n_start/e_start = the boundary abundance/energy density at x0. Whether n(x)/n(x0) and e(x)/e(x0)
    are conservation meters is the CALLER's physics, not this function's: for an elastic 2<->2
    collision at fixed mass both are conserved exactly and the ratios are pure solver-error meters;
    for neff (neutrino heating), best's 2<->3, or any massive species whose comoving mass grows they
    are not. Distinct in any case from the relic n/n_eq, which rises as the mass suppresses n_eq."""
    T = particle.temperature
    n = particle.get_number_density().mean().item()
    n_eq = particle.equilibrium_partner.get_number_density().mean().item()
    e = particle.get_energy_density().mean().item()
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
        "e_over_e_start": e / e_start if e_start else float("nan"),
        "eta_density": particle.get_eta_density().mean().item(),
        "energy_density": e,
        "pressure_density": particle.get_pressure_density().mean().item(),
        "m_over_T": particle.get_mass().mean().item() / T,
        "temperature": fit["temperature"],
        "chem_potential": fit["chem_potential"],
    }
