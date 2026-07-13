"""BEST Fig 3 / Fig 4 reproduction plots. Mirrors the phi4_1 experiment's outputs so the two are
directly comparable:
  - pretraining.pdf  : sigmoid-IC pretrain loss + natgrad diagnostics (same layout as phi4).
  - stepping.pdf     : per-ODE-step + per-Picard-iteration march diagnostics vs physical time t (phi4's
                       stepping.pdf, with the freeze-out clock x replaced by t and the relic panel by E).
  - results.pdf      : the paper's Fig 3/4 -- distribution snapshots (with the post-hoc Bose-Einstein
                       endpoint fit) + N/N0, E/E0 vs t, in two blocks: the paper's [0, 2e4] window
                       first, then the same pages over the full configured t range.
  - distribution.pdf / density.pdf : phi4's three-panel learned-vs-reference pages per snapshot t;
                       the reference is the BE endpoint (the t->inf target, NOT a same-t truth).
  - xdependence.pdf  : phi4's feature-vs-clock pages on a linear t axis (fitted (T, mu) approach to
                       the BE endpoint, conservation meters, collision rates incl. per-process sizes).

The Bose-Einstein fit is a DIAGNOSTIC overlay only; beans never trains toward it (see
BEST_BENCHMARK_PLAN.md sec. 6). For the number-changing Fig 4 (best_2to3) the snapshot panel plots
p^2 f(p) and the BE fit is pinned to mu=0 (chemical equilibrium), matching the paper."""

import math

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.backends.backend_pdf import PdfPages
from scipy.optimize import brentq, fsolve

from beans.bessel import bessel_z2k2, bessel_zk1
from experiments.distribution_plots import plot_three_panel
from experiments.plots import plot_training_metric
from experiments.stepping_plots import plot_stepping
from experiments.xdependence_plots import plot_xdependence

# the paper's Fig 3/4 window; block 1 of results.pdf always ends here even when the march runs on
PAPER_T_MAX = 2.0e4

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
    """Learned f(y), y^2*f(y) and the MC sampling density at the particle's current t (B=1 grid)."""
    yb = y.unsqueeze(0)
    f_learned = particle.get_f(yb).squeeze(0)
    prob_learned = particle.get_log_prob(yb).exp().squeeze(0)
    return {
        "y": y.detach().cpu(),
        "f": f_learned.detach().cpu(),
        "y2f": (y**2 * f_learned).detach().cpu(),
        "prob": prob_learned.detach().cpu(),
    }


def plotter(cfg, plot_path, plot_dict):
    if cfg.train and plot_dict.get("train_loss"):
        _plot_pretraining(plot_path, plot_dict)
    if plot_dict.get("march_steps"):
        _plot_stepping(cfg, plot_path, plot_dict)
    if cfg.evaluation.get("plot_results", True) and plot_dict.get("setpoints"):
        f_be, be_label = _be_endpoint(cfg, plot_dict)
        _plot_results(cfg, plot_path, plot_dict, f_be, be_label)
        _plot_distributions(plot_path, plot_dict, f_be, be_label)
    if plot_dict.get("eval_t"):
        _plot_xdependence(cfg, plot_path, plot_dict)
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


# --- stepping: per-ODE-step diagnostics vs physical time t (shared with phi4/phi4_n via
# experiments/stepping_plots.py) ----------------------------------------------------------------


def _plot_stepping(cfg, plot_path, plot_dict):
    number_changing = "2to3" in str(cfg.get("exp_type", ""))  # n is NOT conserved for 2->3
    with PdfPages(f"{plot_path}/stepping.pdf") as file:
        plot_stepping(
            file,
            [plot_dict.get("march_steps") or []],
            clock_label=r"$t$ (physical time)",
            log_clock=False,
            cfg=cfg,
            march_history=plot_dict.get("march_history"),
            monitor_history=plot_dict.get("monitor_history"),
            n_conserved=not number_changing,
            e_conserved=True,  # energy conserved in both 2to2 and 2to3
        )


# --- results: the paper's Fig 3/4 pages, paper window first, then the full range -------------------


def block_targets(t_max):
    """(block-1, block-2) snapshot times: the paper's Fig 3/4 t's within [0, min(2e4, t_max)], and
    5 evenly spaced over the full [0, t_max] when the march runs past the paper window."""
    block1 = [t for t in (0.0, 5e3, 1e4, 1.5e4, 2e4) if t <= min(t_max, PAPER_T_MAX) + 1e-9]
    block2 = [i * t_max / 4 for i in range(5)] if t_max > PAPER_T_MAX + 1e-9 else []
    return block1, block2


def _nearest_keys(available, targets):
    # map each target t to the closest recorded setpoint key (dedup, order preserved)
    out = []
    for tgt in targets:
        key = min(available, key=lambda t: abs(t - tgt))
        if key not in out:
            out.append(key)
    return out


def _be_endpoint(cfg, plot_dict):
    """(f_be, label) on the shared snapshot grid: the BE distribution fixed by the conserved
    boundary (N, E) at t=0 -- any drift away from them along the march is solver/integrator error,
    not a change in the target attractor. Fig 4 (2<->3, number-changing) pins mu=0 (chemical
    equilibrium). Returns (None, None) when the fit fails or there are no setpoints."""
    number_changing = "2to3" in str(cfg.get("exp_type", ""))
    setpoints = plot_dict["setpoints"]
    ts = sorted(setpoints)
    if not ts:
        return None, None
    y_grid = setpoints[ts[-1]]["y"]
    mass = float(cfg.model.mass)
    n_end, e_end = plot_dict["n_start"], plot_dict["e_start"]
    E = torch.sqrt(y_grid**2 + mass**2)
    if number_changing:
        fit_T = fit_be_temperature(e_end, mass=mass)
        if fit_T is None:
            return None, None
        return 1.0 / (torch.exp(E / fit_T) - 1.0).clamp(
            min=1e-300
        ), rf"BE($T$={fit_T:.2f}, $\mu$=0)"
    fit = fit_be_two_param(n_end, e_end, mass=mass)
    if fit is None:
        return None, None
    T, mu = fit
    f_be = 1.0 / (torch.exp((E - mu) / T) - 1.0).clamp(min=1e-300)
    return f_be, rf"BE($T$={T:.2f}, $\mu$={mu:.2f})"


def _plot_results(cfg, plot_path, plot_dict, f_be, be_label):
    # 4 pages/block: f(p)+BE fit, p^2 f(p) linear/log, N/N0-E/E0 vs t. Block 1 = paper's [0,2e4]
    # window, block 2 = full configured range. p^2 f(p) (not f(p)) is where the MC actually carries
    # weight; best_2to2/best_2to3 share this layout.
    number_changing = "2to3" in str(cfg.get("exp_type", ""))
    setpoints = plot_dict["setpoints"]
    if not setpoints:
        return
    steps = plot_dict.get("march_steps") or []
    t_max = float(cfg.evolution.t_max)
    targets1, targets2 = block_targets(t_max)
    cmap = plt.get_cmap("viridis")

    def _distribution_page(file, ts, *, use_y2f, ylabel, logy, note=None):
        # one page: the relaxing distribution snapshots (colored by t) + the BE endpoint overlay.
        fig, ax = plt.subplots(figsize=(6, 4.5))
        for i, t in enumerate(ts):
            vals = setpoints[t]
            curve = vals["y2f"] if use_y2f else vals["f"]
            ax.plot(vals["y"], curve, color=cmap(i / max(len(ts) - 1, 1)), label=f"t = {t:.2g}")
        if f_be is not None:
            y_grid = setpoints[ts[-1]]["y"]
            ax.plot(y_grid, y_grid**2 * f_be if use_y2f else f_be, "k--", lw=1, label=be_label)
        if logy:
            ax.set_yscale("log")
        if note:
            ax.text(0.05, 0.05, note, transform=ax.transAxes, ha="left", va="bottom", fontsize=7)
        ax.set_xlabel(r"$|p|$")
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(file, format="pdf", bbox_inches="tight")
        plt.close(fig)

    def _conservation_page(file, t_cut):
        sel = [s for s in steps if t_cut is None or s["t"] <= t_cut + 1e-9]
        fig, ax_c = plt.subplots(figsize=(6, 4.5))
        if sel:
            t = [s["t"] for s in sel]
            n_lab = rf"$N / N_0$ (final {sel[-1]['n_over_n0']:.4f})"
            if number_changing:
                n_lab += " [not conserved by 2<->3: physics + error]"
            ax_c.plot(t, [s["n_over_n0"] for s in sel], "-o", ms=2, label=n_lab)
            ax_c.plot(
                t,
                [s["e_over_e0"] for s in sel],
                "-o",
                ms=2,
                label=rf"$E / E_0$ (final {sel[-1]['e_over_e0']:.4f})",
            )
        ax_c.axhline(1.0, color="k", lw=0.5, ls="--")
        ax_c.set_xlabel(r"$t$ (physical time)")
        ax_c.set_ylabel("conserved quantity / initial value")
        ax_c.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(file, format="pdf", bbox_inches="tight")
        plt.close(fig)

    def _block(file, targets, *, t_cut, note):
        ts = _nearest_keys(sorted(setpoints), targets)
        # page 1: f(p), the occupation number the paper plots (log-y).
        _distribution_page(file, ts, use_y2f=False, ylabel=r"$f(p)$", logy=True, note=note)
        # page 2: p^2 f(p), the MC sampling density -- where the run carries statistical weight.
        _distribution_page(
            file, ts, use_y2f=True, ylabel=r"$p^2 f(p)$  (MC sampling density)", logy=False
        )
        # page 3: p^2 f(p) on a log-y axis -- BEST Fig 4's bottom-left panel style; resolves the
        # low-|p| Bose pile-up and the tail decades that the linear page compresses.
        _distribution_page(file, ts, use_y2f=True, ylabel=r"$p^2 f(p)$", logy=True)
        # page 4: the conserved-quantity meters over the block's window.
        _conservation_page(file, t_cut)

    with PdfPages(f"{plot_path}/results.pdf") as file:
        _block(file, targets1, t_cut=min(t_max, PAPER_T_MAX), note=None)
        if targets2:
            # block 2 (full range); for 2to3 annotate the exact theory endpoint on the f(p) page
            note = "exact theory endpoint: T=2.74663, n/n0=0.900272" if number_changing else None
            _block(file, targets2, t_cut=None, note=note)


# --- distribution/density: phi4's three-panel pages vs the BE endpoint -----------------------------

_FD_LABELS = (
    r"$f(p)$",
    r"$|f_\mathrm{NN} - f_\mathrm{BE}|$",
    r"$|f_\mathrm{NN}/f_\mathrm{BE}-1|$",
)
_PD_LABELS = (
    r"$p(|p|)$ (sampling density)",
    r"$|p_\mathrm{NN} - p_\mathrm{BE}|$",
    r"$|p_\mathrm{NN}/p_\mathrm{BE}-1|$",
)


def _plot_distributions(plot_path, plot_dict, f_be, be_label):
    # The reference is the BE ENDPOINT (constant across pages), not a same-t truth: at early t the
    # deviation panels measure distance-from-equilibrium (physics); by the last setpoint they measure
    # endpoint accuracy.
    if f_be is None:
        return
    setpoints = plot_dict["setpoints"]
    true_label = be_label + r" ($t\to\infty$ target)"
    f_be = np.asarray(f_be)
    sp_f, sp_p = {}, {}
    for t, vals in setpoints.items():
        y = np.asarray(vals["y"])
        prob_be = y**2 * f_be
        prob_be = prob_be / np.trapezoid(prob_be, y)  # BE endpoint as a normalized sampling density
        sp_f[t] = {"y": y, "learned": np.asarray(vals["f"]), "true": f_be}
        sp_p[t] = {"y": y, "learned": np.asarray(vals["prob"]), "true": prob_be}
    with PdfPages(f"{plot_path}/distribution.pdf") as file:
        plot_three_panel(
            file,
            sp_f,
            learned_key="learned",
            true_key="true",
            labels=_FD_LABELS,
            grid_key="y",
            xlabel=r"$|p|$",
            clock_name="t",
            true_label=true_label,
        )
    with PdfPages(f"{plot_path}/density.pdf") as file:
        plot_three_panel(
            file,
            sp_p,
            learned_key="learned",
            true_key="true",
            labels=_PD_LABELS,
            grid_key="y",
            xlabel=r"$|p|$",
            clock_name="t",
            true_label=true_label,
            fix_ylim=True,
        )


# --- xdependence: feature-vs-t pages (phi4 style, linear clock; H=0 so rates are absolute) ----------

# raw process reprs (beans/bath.py CollisionTerm.__repr__) -> display labels
PROC_LABELS = {
    "00<->00": "2<->2",
    "00<->000": "2<->3 (C2 side)",
    "000<->00": "3<->2 (C3 side)",
}
_XDEP_ORDER = [
    "temperature",
    "chem_potential",
    "n_over_n_start",
    "e_over_e_start",
    "coll_over_h",
    "gain_over_h",
    "loss_over_h",
    "n",
    "energy_density",
    "pressure_density",
    "eta_density",
]


def _plot_xdependence(cfg, plot_path, plot_dict):
    t = plot_dict.get("eval_t")
    xd = plot_dict.get("xdependence")
    if not t or not xd:
        return
    xd = {k: v for k, v in xd.items() if k != "hubble"}  # H=0 box: the recorded H==1 placeholder
    number_changing = "2to3" in str(cfg.get("exp_type", ""))
    labels = {
        "coll_over_h": r"$\langle |C| \rangle$ (net rate)",
        "gain_over_h": r"$\langle \Gamma_+ \rangle$ (gain rate)",
        "loss_over_h": r"$\langle \Gamma_- \rangle$ (loss rate)",
        "temperature": r"$T_\mathrm{fit}$ ($\Phi$ fit; BE endpoint as $t\to\infty$)",
        "chem_potential": r"$\mu_\mathrm{fit}$ ($\Phi$ fit; BE endpoint as $t\to\infty$)",
        "n_over_n_start": (
            r"$N/N_0$ (not conserved by 2<->3: physics + error)"
            if number_changing
            else r"$N/N_0$ (conserved: deviation = solver error)"
        ),
        "e_over_e_start": r"$E/E_0$ (conserved: deviation = solver error)",
    }
    with PdfPages(f"{plot_path}/xdependence.pdf") as file:
        plot_xdependence(
            file,
            t,
            [xd],
            clock_label=r"$t$ (physical time)",
            log_clock=False,
            feature_order=_XDEP_ORDER,
            labels=labels,
        )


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
                3,
                1,
                figsize=(6, 7.5),
                sharex=True,
                height_ratios=[3, 1, 1],
                gridspec_kw={"hspace": 0.08},
            )
        else:
            fig, ax = plt.subplots(figsize=(6, 4.5))
            ax_ratio = ax_logratio = None

        for i, ns in enumerate(ns_sorted):
            d = data[ns]
            color = cmap(i / max(len(ns_sorted) - 1, 1))
            ax.errorbar(
                d["y"],
                d["net"].abs(),
                yerr=d["net_std"],
                fmt="o",
                ms=1.5,
                lw=0.5,
                color=color,
                alpha=0.8,
                label=f"nsamples={ns}",
            )
            if ax_ratio is not None:
                ratio = d["net"] / analytic["net"]
                ratio_err = d["net_std"] / analytic["net"].abs()
                ax_ratio.errorbar(
                    d["y"], ratio, yerr=ratio_err, fmt="o", ms=1.5, lw=0.5, color=color, alpha=0.8
                )
                ax_logratio.errorbar(
                    d["y"],
                    (ratio - 1.0).abs(),
                    yerr=ratio_err,
                    fmt="o",
                    ms=1.5,
                    lw=0.5,
                    color=color,
                    alpha=0.8,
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
                d["y"],
                d["net"],
                yerr=d["net_std"],
                fmt="o",
                ms=1.5,
                lw=0.5,
                color=color,
                alpha=0.8,
                label=f"nsamples={ns}",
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
