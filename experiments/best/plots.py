"""BEST Fig 3 / Fig 4 reproduction plots. Mirrors the phi4_1 experiment's outputs so the two are
directly comparable:
  - pretraining.pdf : sigmoid-IC pretrain loss + natgrad diagnostics (same layout as phi4).
  - stepping.pdf    : per-ODE-step + per-Picard-iteration march diagnostics vs physical time t (phi4's
                      stepping.pdf, with the freeze-out clock x replaced by t and the relic panel by E).
  - reproduce.pdf   : the paper's Fig 3 -- a single page with two panels, f(p) vs |p| snapshots (with
                      the post-hoc Bose-Einstein endpoint fit) and N/N0, E/E0 vs t.

The Bose-Einstein fit is a DIAGNOSTIC overlay only; beans never trains toward it (see
BEST_BENCHMARK_PLAN.md sec. 6). For the number-changing Fig 4 (best_2to3) the snapshot panel plots
p^2 f(p) and the BE fit is pinned to mu=0 (chemical equilibrium), matching the paper."""

import math

import matplotlib.pyplot as plt
import torch
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import Normalize
from scipy.optimize import brentq, fsolve

from beans.bessel import bessel_z2k2, bessel_zk1
from experiments.plots import plot_training_metric

_N_DIST = 100  # Bose k-series terms (matches beans.particle.EquilibriumParticle default)


def _be_moments(T, mu, mass=1.0):
    """(number_density, energy_density) of a single-dof boson gas at (T, mu, mass) via the exact Bose
    k-series (mirrors beans.particle.EquilibriumParticle._get_equi_moments's boson branch); mu is
    allowed up to mass (BEST's Fig 3 endpoint has mu~0.63 for mass=1, a legitimate fixed-N boson
    equilibrium that EquilibriumParticle's constructor forbids -- see the mu<=0 assert there)."""
    T = torch.as_tensor(T, dtype=torch.float64)
    mu = torch.as_tensor(mu, dtype=torch.float64)
    mass = torch.as_tensor(mass, dtype=torch.float64)
    k = torch.arange(1, _N_DIST + 1, dtype=torch.float64)
    mass_T = mass / T
    mu_T = mu / T
    arg = k * mass_T
    common = torch.exp(k * mu_T) / (2 * math.pi**2)
    zk1 = bessel_zk1(arg)
    z2k2 = bessel_z2k2(arg)
    eta_density = (T**2 * common / (2 * k**2) * zk1).sum()
    number_density = (T**3 * common / k**3 * z2k2).sum()
    pressure_density = (T**4 * common / k**4 * z2k2).sum()
    energy_density = 3 * pressure_density + 2 * mass**2 * eta_density
    return number_density.item(), energy_density.item()


def fit_be_two_param(n_target, e_target, mass=1.0):
    """Solve (T, mu) so a boson-gas BE reproduces the conserved (n_target, e_target) -- Fig 3's
    endpoint fit. Returns (T, mu) or None if every start fails. fsolve is sensitive to the initial
    guess (a poor T0 lands in a no-convergence pocket), so try a few relativistic-ish starts."""
    mu_max = 0.999 * mass

    def resid(x):
        T, mu = max(x[0], 1e-3), min(max(x[1], -10 * mass), mu_max)
        n, e = _be_moments(T, mu, mass)
        return [n / n_target - 1.0, e / e_target - 1.0]

    en = float(e_target / n_target)
    for T0 in (max(en / 3.0, 0.3), max(en - mass, 0.1), 1.0, 3.0):
        for mu0 in (0.0, -1.0, 0.5):
            sol, _, ier, _ = fsolve(resid, x0=[T0, mu0], full_output=True)
            if ier == 1:
                return float(sol[0]), float(min(max(sol[1], -10 * mass), mu_max))
    return None


def fit_be_temperature(e_target, mass=1.0, bracket=(1e-2, 1e2)):
    """Solve T at mu=0 so a boson-gas BE reproduces the conserved e_target -- Fig 4's endpoint fit
    (mu=0 is forced by chemical equilibrium of phi phi <-> phi phi phi)."""

    def resid(T):
        _, e = _be_moments(T, 0.0, mass)
        return e - e_target

    try:
        return brentq(resid, *bracket)
    except ValueError:
        return None


def setpoint_vals(particle, y):
    """Learned f(y), y^2*f(y) at the particle's current t (B=1 grid)."""
    yb = y.unsqueeze(0)
    f_learned = particle.get_f(yb).squeeze(0)
    return {
        "y": y.detach().cpu(),
        "f": f_learned.detach().cpu(),
        "y2f": (y**2 * f_learned).detach().cpu(),
    }


def plotter(cfg, plot_path, plot_dict):
    if cfg.train and plot_dict.get("train_loss"):
        _plot_pretraining(plot_path, plot_dict)
    if plot_dict.get("march_steps"):
        _plot_stepping(cfg, plot_path, plot_dict)
    if cfg.evaluation.get("plot_reproduce", True) and plot_dict.get("setpoints"):
        _plot_reproduce(cfg, plot_path, plot_dict)
    if plot_dict.get("collision_data"):
        _plot_collision(plot_path, plot_dict)


# --- pretraining: sigmoid-IC fit + natgrad diagnostics (same layout as phi4) ------------------------


def _plot_pretraining(plot_path, plot_dict):
    with PdfPages(f"{plot_path}/pretraining.pdf") as file:
        plot_training_metric(
            file=file,
            metrics=[plot_dict["train_loss"], plot_dict["val_loss"]],
            metric_label="Pretrain loss (L2 to sigmoid IC)",
            labels=["train", "val"],
            rightmetric=plot_dict["train_lr"],
            rightlabel="Learning rate",
            logy=True,
        )
        for key, vals in plot_dict.get("train_metrics", {}).items():
            if len(vals):
                plot_training_metric(file=file, metrics=[vals], metric_label=key, labels=[key])


# --- stepping: per-ODE-step diagnostics vs physical time t (phi4's stepping.pdf, t-axis) -----------

# STEP-WISE: one scalar per committed t-step. Conservation meters first (N/N0, E/E0 from 1 is the
# solver+integrator error -- the elastic 2->2 target conserves both exactly), then march cost, then
# solver internals. (key, ylabel, log-y, hline).
_STEP_SUMMARY = [
    ("n_over_n0", r"$N / N_0$ (number conservation)", False, 1.0),
    ("e_over_e0", r"$E / E_0$ (energy conservation)", False, 1.0),
    ("dt", r"committed $\Delta t$", True, None),
    ("iters", "Picard iterations", False, None),
    ("retries", "step retries", False, None),
    ("mse", "final normalized solve loss (1 = noise/tol scale)", True, 1.0),
    ("cfl", "Fisher-Rao step length", True, None),  # guard reference drawn from cfg below
    ("err2", "embedded error (PI signal)", True, None),
    ("snr", "median drift SNR", True, None),
]

# ITERATION-WISE: one line per committed t-step (x-axis = Picard iteration), colored by t.
_STEP_ITER_METRICS = [
    ("mse", "normalized solve loss (1 = noise/tol scale)", True, 1.0),
    ("dn_iter", r"$|\Delta n / n|$ per iter", True, None),
    ("grad_norm", "natgrad step length", True, None),
    ("step_scale", "line-search step scale", False, None),
    ("sigma_max", r"$\sigma_\mathrm{max}$", True, None),
    ("sigma_min", r"$\sigma_\mathrm{min}$", True, None),
    ("rank", "solver rank", False, None),
]


def _plot_stepping(cfg, plot_path, plot_dict):
    with PdfPages(f"{plot_path}/stepping.pdf") as file:
        _plot_step_summary(cfg, file, plot_dict)
        _plot_step_iterations(file, plot_dict)


def _plot_step_summary(cfg, file, plot_dict):
    # one page per metric, one point per committed t-step (x-axis = physical time t)
    steps = plot_dict.get("march_steps") or []
    if not steps:
        return
    guard = cfg.evolution.get("cfl_guard", None)
    for key, label, logy, hline in _STEP_SUMMARY:
        pts = [(s["t"], s[key]) for s in steps if s.get(key) is not None]
        if logy:
            pts = [(t, v) for t, v in pts if v > 0]  # drop exact-zero (noop) points on a log axis
        if not pts:
            continue
        fig, ax = plt.subplots()
        if logy:
            ax.set_yscale("log")
        ax.plot([t for t, _ in pts], [v for _, v in pts], "-o", ms=3, color="C0")
        ref = guard if key == "cfl" else hline  # the cfl page marks the active guard ceiling
        if ref is not None:
            ax.axhline(float(ref), color="k", ls="--", lw=0.5)
        ax.set_xlabel(r"$t$ (physical time)")
        ax.set_ylabel(label)
        fig.savefig(file, format="pdf", bbox_inches="tight")
        plt.close()


def _plot_step_iterations(file, plot_dict):
    # one page per metric, one line per committed t-step (x-axis = Picard iteration), colored by t
    steps = [
        (s["t"], h)
        for s, h in zip(plot_dict["march_steps"], plot_dict["march_history"], strict=True)
        if h
    ]
    if not steps:
        return
    ts = [t for t, _ in steps]
    norm = Normalize(vmin=min(ts), vmax=max(ts)) if max(ts) > min(ts) else None
    cmap = plt.get_cmap("viridis")

    def color(t):
        return cmap(norm(t)) if norm else cmap(0.5)

    for key, label, logy, hline in _STEP_ITER_METRICS:
        series = [(t, [(e["iter"], e[key]) for e in h if e.get(key) is not None]) for t, h in steps]
        series = [(t, pts) for t, pts in series if pts]
        if not series:
            continue
        fig, ax = plt.subplots()
        if logy:
            ax.set_yscale("log")
        for t, pts in series:
            ax.plot([i for i, _ in pts], [v for _, v in pts], "-o", ms=3, color=color(t))
        if hline is not None:
            ax.axhline(hline, color="k", ls="--", lw=0.5)
        ax.set_xlabel("Picard iteration")
        ax.set_ylabel(label)
        if norm:
            sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
            sm.set_array([])
            fig.colorbar(sm, ax=ax, label=r"$t$ (physical time)")
        fig.savefig(file, format="pdf", bbox_inches="tight")
        plt.close()


# --- reproduce: the paper's Fig 3 (two panels on one page) -----------------------------------------


def _plot_reproduce(cfg, plot_path, plot_dict):
    # four pages: (1) f(p) occupation number + BE fit; (2) the MC sampling density p^2 f(p) (linear-y)
    # + BE fit; (3) p^2 f(p) log-y (BEST Fig 4 bottom-left style); (4) N/N0, E/E0 vs t. f(p) is what the
    # paper plots; p^2 f(p) shows where the run actually carries statistical weight (the collision draws
    # momenta ~ p^2 f), so a mismatch out in the |p| >~ 10 tail of p^2 f is physically irrelevant. Fig 4
    # (2<->3, number-changing) pins the BE fit to mu=0. best_2to2 and best_2to3 share this exact layout.
    number_changing = "2to3" in str(cfg.get("exp_type", ""))
    setpoints = plot_dict["setpoints"]
    ts = sorted(setpoints)
    steps = plot_dict.get("march_steps") or []
    # the physically-conserved (N, E) fixing the BE endpoint are the boundary values at t=0; any drift
    # away from them along the march is solver/integrator error, not a change in the target attractor.
    n_end, e_end = plot_dict["n_start"], plot_dict["e_start"]

    # BE endpoint overlay (fit to the conserved boundary (N,E)); shared by both distribution panels.
    y_grid = setpoints[ts[-1]]["y"] if ts else None
    mass = float(cfg.model.mass)
    f_be, be_label = None, None
    if y_grid is not None:
        E = torch.sqrt(y_grid**2 + mass**2)
        if number_changing:
            fit_T = fit_be_temperature(e_end, mass=mass)
            if fit_T is not None:
                f_be = 1.0 / (torch.exp(E / fit_T) - 1.0).clamp(min=1e-300)
                be_label = rf"BE($T$={fit_T:.2f}, $\mu$=0)"
        else:
            fit = fit_be_two_param(n_end, e_end, mass=mass)
            if fit is not None:
                T, mu = fit
                f_be = 1.0 / (torch.exp((E - mu) / T) - 1.0).clamp(min=1e-300)
                be_label = rf"BE($T$={T:.2f}, $\mu$={mu:.2f})"

    cmap = plt.get_cmap("viridis")

    def _distribution_page(file, *, use_y2f, ylabel, logy):
        # one page: the relaxing distribution snapshots (colored by t) + the BE endpoint overlay.
        fig, ax = plt.subplots(figsize=(6, 4.5))
        for i, t in enumerate(ts):
            vals = setpoints[t]
            curve = vals["y2f"] if use_y2f else vals["f"]
            ax.plot(vals["y"], curve, color=cmap(i / max(len(ts) - 1, 1)), label=f"t = {t:.2g}")
        if f_be is not None:
            ax.plot(y_grid, y_grid**2 * f_be if use_y2f else f_be, "k--", lw=1, label=be_label)
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel(r"$|p|$")
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(file, format="pdf", bbox_inches="tight")
        plt.close(fig)

    with PdfPages(f"{plot_path}/reproduce.pdf") as file:
        # page 1: f(p), the occupation number the paper plots (log-y).
        _distribution_page(file, use_y2f=False, ylabel=r"$f(p)$", logy=True)
        # page 2: p^2 f(p), the MC sampling density -- where the run actually carries statistical weight.
        _distribution_page(file, use_y2f=True, ylabel=r"$p^2 f(p)$  (MC sampling density)", logy=False)
        # page 3: p^2 f(p) on a log-y axis -- BEST Fig 4's bottom-left panel style; resolves the
        # low-|p| Bose pile-up and the tail decades that the linear page compresses.
        _distribution_page(file, use_y2f=True, ylabel=r"$p^2 f(p)$", logy=True)

        fig, ax_c = plt.subplots(figsize=(6, 4.5))
        if steps:
            t = [s["t"] for s in steps]
            ax_c.plot(t, [s["n_over_n0"] for s in steps], "-o", ms=2, label=r"$N / N_0$")
            ax_c.plot(t, [s["e_over_e0"] for s in steps], "-o", ms=2, label=r"$E / E_0$")
        ax_c.axhline(1.0, color="k", lw=0.5, ls="--")
        ax_c.set_xlabel(r"$t$ (physical time)")
        ax_c.set_ylabel("conserved quantity / initial value")
        ax_c.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(file, format="pdf", bbox_inches="tight")
        plt.close(fig)


# --- collision: BEST Fig 2 |C[f](p)| MC benchmark at t=0, swept over nsamples_collision, vs the ------
# --- paper's Sec IV semi-analytical solid-line overlay + ratio panel --------------------------------


def _plot_collision(plot_path, plot_dict):
    # BEST Fig 2 (right/massive panel) style, page 1: |C[f](p)| vs |p| (log-log), one point series per
    # MC budget (evaluation.nsamples_collision) plus the semi-analytical solid line (red); below it the
    # linear MC/analytical ratio (paper's "Vegas/Analytical" panel, hline at 1) and a log-scale
    # |ratio-1| panel to resolve precision past what the linear panel's fixed window can show. Falls
    # back to the top panel alone if no analytic curve is present (e.g. a stale cached collision_data
    # dict). Page 2: the signed net rate on a linear y-axis, for physical scale/direction intuition that
    # the log-|C| panel above hides.
    data = plot_dict["collision_data"]
    analytic = data.get("analytic")
    ns_sorted = sorted(k for k in data if k != "analytic")
    cmap = plt.get_cmap("viridis")

    with PdfPages(f"{plot_path}/collision.pdf") as file:
        if analytic is not None:
            fig, (ax, ax_ratio, ax_logratio) = plt.subplots(
                3, 1, figsize=(6, 7.5), sharex=True,
                height_ratios=[3, 1, 1], gridspec_kw={"hspace": 0.08},
            )
        else:
            fig, ax = plt.subplots(figsize=(6, 4.5))
            ax_ratio = ax_logratio = None

        for i, ns in enumerate(ns_sorted):
            d = data[ns]
            color = cmap(i / max(len(ns_sorted) - 1, 1))
            ax.errorbar(
                d["y"], d["net"].abs(), yerr=d["net_std"], fmt="o", ms=1.5, lw=0.5,
                color=color, alpha=0.8, label=f"nsamples={ns}",
            )
            if ax_ratio is not None:
                ratio = d["net"] / analytic["net"]
                ratio_err = d["net_std"] / analytic["net"].abs()
                ax_ratio.errorbar(
                    d["y"], ratio, yerr=ratio_err, fmt="o", ms=1.5, lw=0.5, color=color, alpha=0.8
                )
                ax_logratio.errorbar(
                    d["y"], (ratio - 1.0).abs(), yerr=ratio_err, fmt="o", ms=1.5, lw=0.5,
                    color=color, alpha=0.8,
                )

        if analytic is not None:
            ax.plot(analytic["y"], analytic["net"].abs(), "r-", lw=1, label="semi-analytical")
            ax_ratio.axhline(1.0, color="k", lw=0.5, ls="--")
            ax_ratio.set_ylim(0.5, 1.5)  # matches besthep's own compare_rates.py Vegas/Analytical
            # panel range; near C[f]'s zero crossings the ratio scatters widely (both MC and analytic
            # pass through ~0 there, matching the paper's own Fig 2 caption).
            ax_ratio.set_ylabel("MC / analytical")
            ax_logratio.set_yscale("log")
            ax_logratio.set_xlabel(r"$|p|$")
            ax_logratio.set_ylabel("|MC / analytical - 1|")
        else:
            ax.set_xlabel(r"$|p|$")

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylabel(r"$|C[f](p)|$")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(file, format="pdf", bbox_inches="tight")
        plt.close(fig)

        # page 2: signed net rate, linear y-axis -- shows the actual physical scale and gain/loss
        # direction that the log-|C| panel above (by construction) discards.
        fig2, ax2 = plt.subplots(figsize=(6, 4.5))
        for i, ns in enumerate(ns_sorted):
            d = data[ns]
            color = cmap(i / max(len(ns_sorted) - 1, 1))
            ax2.errorbar(
                d["y"], d["net"], yerr=d["net_std"], fmt="o", ms=1.5, lw=0.5,
                color=color, alpha=0.8, label=f"nsamples={ns}",
            )
        if analytic is not None:
            ax2.plot(analytic["y"], analytic["net"], "r-", lw=1, label="semi-analytical")
        ax2.axhline(0.0, color="k", lw=0.5, ls="--")
        ax2.set_xscale("log")
        ax2.set_xlabel(r"$|p|$")
        ax2.set_ylabel(r"$C[f](p)$")
        ax2.legend(frameon=False, fontsize=8)
        fig2.tight_layout()
        fig2.savefig(file, format="pdf", bbox_inches="tight")
        plt.close(fig2)
