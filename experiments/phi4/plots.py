"""phi4 freeze-out plots. x = exp(logx) is the freeze-out clock; z = y/T_0."""

import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LogNorm

from experiments.plots import plot_training_metric

_YREF = [1e0, 1e-2, 1e-4, 1e-6]  # grid lines on the log error panels
_FEATURE_LABELS = {
    "gain_over_h": r"$\langle \Gamma_+ / H \rangle$ (gain)",
    "loss_over_h": r"$\langle \Gamma_- / H \rangle$ (loss)",
    "coll_over_h": r"$\langle |C / H| \rangle$ (net)",
    "n": r"$n$ (learned)",
    "n_eq": r"$n_\mathrm{eq}$",
    "n_over_n_eq": r"$n / n_\mathrm{eq}$ (relic)",
    "n_over_n_start": r"$n / n(x_0)$ (conservation)",
    "eta_density": r"$\eta$ density",
    "energy_density": r"energy density",
    "pressure_density": r"pressure density",
    "m_over_T": r"$m_\mathrm{eff} / T$",
    "temperature": r"$T_\mathrm{fit}$",
    "chem_potential": r"$\mu_\mathrm{fit}$",
    "hubble": r"$H$ (Hubble)",
}
_LOGY_FEATURES = {
    "gain_over_h",
    "loss_over_h",
    "coll_over_h",
    "n",
    "n_eq",
    "eta_density",
    "energy_density",
    "pressure_density",
    "hubble",
}


def plotter(cfg, plot_path, plot_dict):
    if cfg.train and plot_dict.get("train_loss"):
        _plot_pretraining(plot_path, plot_dict)
    if any(plot_dict.get("march_history") or []) or plot_dict.get("march_steps"):
        _plot_stepping(cfg, plot_path, plot_dict)
    if plot_dict.get("setpoints"):
        _plot_setpoints(plot_path, plot_dict)
    if plot_dict.get("eval_x"):
        _plot_xdependence(plot_path, plot_dict)
        if plot_dict.get("multi"):
            _plot_thermalization(plot_path, plot_dict)


def _plot_pretraining(plot_path, plot_dict):
    with PdfPages(f"{plot_path}/pretraining.pdf") as file:
        plot_training_metric(
            file=file,
            metrics=[plot_dict["train_loss"], plot_dict["val_loss"]],
            metric_label="Pretrain loss",
            labels=["train", "val"],
            rightmetric=plot_dict["train_lr"],
            rightlabel="Learning rate",
            logy=True,
        )
        for key, vals in plot_dict.get("train_metrics", {}).items():
            if len(vals):
                plot_training_metric(file=file, metrics=[vals], metric_label=key, labels=[key])


# --- stepping: per-ODE-step diagnostics ------------------------------------------------------------

# STEP-WISE: one scalar per committed x-step vs the freeze-out clock x. (key, ylabel, log-y, hline).
# These show how the solve behaves along the march -- where it stiffens (iters/retries up, dlogx down)
# and where the step gets large (cfl); mse/err2 are the exit accuracy, cfl the Fisher-Rao step length.
_STEP_SUMMARY = [
    # accuracy meter first (n/n(x0) from 1 is pure solver error), then the freeze-out relic, then
    # march cost, then solver internals.
    ("n_over_n0", r"$n / n(x_0)$ (conservation)", False, 1.0),
    ("n_over_neq", r"$n / n_\mathrm{eq}$ (relic)", False, 1.0),
    ("dlogx", r"committed $\Delta \log x$", True, None),
    ("iters", "Picard iterations", False, None),
    ("retries", "step retries", False, None),
    ("mse", "final normalized solve loss (1 = noise/tol scale)", True, 1.0),
    ("cfl", "Fisher-Rao step length", True, None),  # guard reference drawn from cfg below
    ("err2", "CN embedded error (PI signal)", True, None),
    ("snr", "median drift SNR", True, None),
]

# ITERATION-WISE: one line per committed x-step (x-axis = Picard iteration), colored by x. The
# normalized solve loss is the headline (1 = residual at the noise/tol scale).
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
        _plot_totals_summary(file, plot_dict)
        _plot_step_iterations(file, plot_dict)


# aggregate (summed-over-species) conservation: only the sum holds under species-changing processes
# (model.processes=all); the per-species n/n0 in _STEP_SUMMARY is the tighter meter for self/elastic
_TOTALS_SUMMARY = [
    ("n_total_over_n0", r"$\sum_i n_i / \sum_i n_i(x_0)$ (total number)", 1.0),
    ("e_total_over_e0", r"$\sum_i \rho_i / \sum_i \rho_i(x_0)$ (total energy)", 1.0),
]


def _plot_totals_summary(file, plot_dict):
    totals = plot_dict.get("march_totals") or []
    if not totals:
        return
    for key, label, hline in _TOTALS_SUMMARY:
        pts = [(s["x"], s[key]) for s in totals if s.get(key) is not None]
        if not pts:
            continue
        fig, ax = plt.subplots()
        ax.set_xscale("log")
        ax.plot([x for x, _ in pts], [v for _, v in pts], "-o", ms=3, color="C0")
        if hline is not None:
            ax.axhline(float(hline), color="k", ls="--", lw=0.5)
        ax.set_xlabel(r"$x$ (freeze-out clock)")
        ax.set_ylabel(label)
        fig.savefig(file, format="pdf", bbox_inches="tight")
        plt.close()


def _plot_step_summary(cfg, file, plot_dict):
    # one page per metric, one point per committed x-step (x-axis = x, the freeze-out clock).
    # phi4_n: march_steps is a list of per-species step lists -- one colored line per species.
    steps = plot_dict.get("march_steps") or []
    multi = plot_dict.get("multi", False)
    species = steps if multi else [steps]
    if not any(species):
        return
    guard = cfg.evolution.get("cfl_guard", None)
    cmap = plt.get_cmap("tab10")
    for key, label, logy, hline in _STEP_SUMMARY:
        series = []
        for ip, s_steps in enumerate(species):
            pts = [(s["x"], s[key]) for s in s_steps if s.get(key) is not None]
            if logy:
                pts = [
                    (x, v) for x, v in pts if v > 0
                ]  # drop the exact-zero (noop) points on a log axis
            if pts:
                series.append((ip, pts))
        if not series:
            continue
        fig, ax = plt.subplots()
        ax.set_xscale("log")
        if logy:
            ax.set_yscale("log")
        for ip, pts in series:
            color = cmap(ip) if multi else "C0"
            lab = rf"$p_{ip}$" if multi else None
            ax.plot([x for x, _ in pts], [v for _, v in pts], "-o", ms=3, color=color, label=lab)
        ref = guard if key == "cfl" else hline  # the cfl page marks the active guard ceiling
        if ref is not None:
            ax.axhline(float(ref), color="k", ls="--", lw=0.5)
        ax.set_xlabel(r"$x$ (freeze-out clock)")
        ax.set_ylabel(label)
        if multi:
            ax.legend(frameon=False, fontsize=7)
        fig.savefig(file, format="pdf", bbox_inches="tight")
        plt.close()


def _plot_step_iterations(file, plot_dict):
    # one page per metric, one line per committed x-step (x-axis = Picard iteration), colored by x
    steps = [
        (math.exp(lx), h)
        for lx, h in zip(plot_dict["march_logx"], plot_dict["march_history"], strict=True)
        if h
    ]
    if not steps:
        return
    xs = [x for x, _ in steps]
    norm = LogNorm(vmin=min(xs), vmax=max(xs)) if max(xs) > min(xs) > 0 else None
    cmap = plt.get_cmap("viridis")

    def color(x):
        return cmap(norm(x)) if norm else cmap(0.5)

    for key, label, logy, hline in _STEP_ITER_METRICS:
        series = [(x, [(e["iter"], e[key]) for e in h if e.get(key) is not None]) for x, h in steps]
        series = [(x, pts) for x, pts in series if pts]
        if not series:
            continue
        fig, ax = plt.subplots()
        if logy:
            ax.set_yscale("log")
        for x, pts in series:
            ax.plot([i for i, _ in pts], [v for _, v in pts], "-o", ms=3, color=color(x))
        if hline is not None:
            ax.axhline(hline, color="k", ls="--", lw=0.5)
        ax.set_xlabel("Picard iteration")
        ax.set_ylabel(label)
        if norm:
            sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
            sm.set_array([])
            fig.colorbar(sm, ax=ax, label=r"$x$ (freeze-out clock)")
        fig.savefig(file, format="pdf", bbox_inches="tight")
        plt.close()


# --- setpoint distributions ------------------------------------------------------------------------


def _iter_setpoints(plot_dict):
    # yields (x, ip, vals); ip is None for the single-species case
    sp = plot_dict["setpoints"]
    if plot_dict.get("multi"):
        for x, per_species in sorted(sp.items()):
            for ip, vals in sorted(per_species.items()):
                yield x, ip, vals
    else:
        for x, vals in sorted(sp.items()):
            yield x, None, vals


def _label(x, ip):
    return f"x = {x:.2e}" if ip is None else f"x = {x:.2e}, $p_{ip}$"


def _plot_setpoints(plot_path, plot_dict):
    multi = plot_dict.get("multi", False)
    _plot_three_panel(plot_path, plot_dict, "distribution", "f_learned", "f_true", _F_LABELS)
    _plot_three_panel(plot_path, plot_dict, "density", "prob_learned", "prob_true", _P_LABELS)
    if multi:
        _plot_phi(plot_path, plot_dict, form="log", filename="phi_fit")
    else:
        _plot_mixture(plot_path, plot_dict)
        _plot_phi(plot_path, plot_dict, form="linear", filename="phi_check_linear")
        _plot_phi(plot_path, plot_dict, form="log", filename="phi_check_log")


_F_LABELS = (
    r"$f(y)$",
    r"$|f_\mathrm{NN} - f_\mathrm{equi}|$",
    r"$|f_\mathrm{NN}/f_\mathrm{equi}-1|$",
)
_P_LABELS = (
    r"$p(y)$",
    r"$|p_\mathrm{NN} - p_\mathrm{equi}|$",
    r"$|p_\mathrm{NN}/p_\mathrm{equi}-1|$",
)


def _plot_three_panel(plot_path, plot_dict, name, learned_key, true_key, labels):
    # learned vs true (top), |diff| and |ratio-1| on log axes (bottom two)
    ylabel, diff_label, ratio_label = labels
    fix_ylim = name == "density"  # p(y) is O(1); f(y) spans decades
    with PdfPages(f"{plot_path}/{name}.pdf") as file:
        for x, ip, vals in _iter_setpoints(plot_dict):
            z = np.asarray(vals["z"])
            learned, true = np.asarray(vals[learned_key]), np.asarray(vals[true_key])
            fig, axs = plt.subplots(
                3,
                1,
                figsize=(5, 5),
                sharex=True,
                gridspec_kw={"height_ratios": [3, 1, 1], "hspace": 0.0},
            )
            ax1, ax2, ax3 = axs
            ax1.plot(z, learned, "r-", label="learned")
            ax1.plot(z, true, "k--", label="true")
            ax1.set_ylabel(ylabel)
            if fix_ylim:
                ax1.set_ylim(-0.05, float(true.max()) * 1.1)
            ax1.legend(frameon=False, loc=3)
            ax1.text(0.95, 0.95, _label(x, ip), transform=ax1.transAxes, ha="right", va="top")

            with np.errstate(divide="ignore", invalid="ignore"):
                diff = np.abs(learned - true)
                ratio = np.abs(learned / true - 1)
            for ax, vy, lab in [(ax2, diff, diff_label), (ax3, ratio, ratio_label)]:
                ax.set_yscale("log")
                ax.plot(z, vy, "r-")
                ax.set_ylabel(lab)
                ax.set_yticks(_YREF)
                for yv in _YREF:
                    ax.axhline(yv, color="k", ls="--", lw=0.5)
                ax.set_ylim(1e-7, 1e1)
            ax3.set_xscale("log")
            ax3.set_xlabel(r"$z = y/T_0$")
            fig.savefig(file, format="pdf")
            plt.close()


def _plot_mixture(plot_path, plot_dict):
    # gamma-mixture components in (alpha, lambda) space, marker area ~ mixture weight
    with PdfPages(f"{plot_path}/mixture.pdf") as file:
        for x, ip, vals in _iter_setpoints(plot_dict):
            sizes = vals["n_dist"] * np.asarray(vals["weights"])
            fig, ax = plt.subplots(1, 1, figsize=(5, 4))
            ax.scatter(
                np.asarray(vals["conc"]),
                np.asarray(vals["rate"]),
                s=sizes,
                c="r",
                alpha=0.5,
                label=r"$\gamma(z|\alpha, \lambda)$ terms",
            )
            ax.set_xlabel(r"$\alpha$")
            ax.set_ylabel(r"$\lambda$")
            ax.set_xlim(0, 5)
            ax.set_ylim(0, 5)
            ax.grid()
            ax.legend(frameon=False, loc=2)
            ax.text(0.95, 0.95, _label(x, ip), transform=ax.transAxes, ha="right", va="top")
            fig.savefig(file, format="pdf")
            plt.close()


def _plot_phi(plot_path, plot_dict, *, form, filename):
    # Phi = (E+mu)/T vs E with the recovered straight-line fit
    key = f"{form}_fit"
    with PdfPages(f"{plot_path}/{filename}.pdf") as file:
        for x, ip, vals in _iter_setpoints(plot_dict):
            fit = vals[key]
            E = np.asarray(fit["energy_rel"])
            Phi, Phi_fit = np.asarray(fit["Phi_learned"]), np.asarray(fit["Phi_fit"])
            fig, axs = plt.subplots(
                3,
                1,
                figsize=(5, 5),
                sharex=True,
                gridspec_kw={"height_ratios": [3, 1, 1], "hspace": 0.0},
            )
            ax1, ax2, ax3 = axs
            if form == "log":
                ax1.set_xscale("log")
                ax1.set_yscale("log")
                ax1.plot(E, np.abs(Phi), "r-", label="learned")
                ax1.plot(E, np.abs(Phi_fit), "k--", label="fit")
            else:
                ax1.plot(E, Phi, "r-", label="learned")
                ax1.plot(E, Phi_fit, "k--", label="fit")
            ax1.set_ylabel(r"$\Phi = -\log \frac{f}{1\pm f} = \frac{E + \mu}{T}$")
            ax1.legend(frameon=False, loc=4)
            ax1.text(0.95, 0.95, _label(x, ip), transform=ax1.transAxes, ha="right", va="top")
            ax1.text(
                0.05,
                0.95,
                rf"$T$ = {fit['temperature']:>10.4e}"
                "\n"
                rf"$\mu$ = {fit['chem_potential']:>10.4e}"
                "\n"
                rf"$\Delta_\Phi$ = {fit['wrmse']:>10.4e}",
                transform=ax1.transAxes,
                ha="left",
                va="top",
            )

            diff = np.abs(Phi - Phi_fit)
            with np.errstate(divide="ignore", invalid="ignore"):
                rel = np.abs(diff / Phi)
            for ax, vy, lab in [
                (ax2, diff, r"$|\Phi_\mathrm{NN}-\Phi_\mathrm{fit}|$"),
                (ax3, rel, r"$\frac{|\Phi_\mathrm{NN}-\Phi_\mathrm{fit}|}{|\Phi_\mathrm{NN}|}$"),
            ]:
                ax.set_yscale("log")
                ax.plot(E, vy, "r-")
                ax.set_ylabel(lab)
                ax.set_yticks(_YREF)
                for yv in _YREF:
                    ax.axhline(yv, color="k", ls="--", lw=0.5)
                ax.set_ylim(1e-7, 1e1)
            if form == "log":
                ax3.set_xscale("log")
            ax3.set_xlabel(r"$E/T_0$")
            fig.savefig(file, format="pdf")
            plt.close()


# --- xdependence: feature-vs-x evolution -----------------------------------------------------------


def _plot_xdependence(plot_path, plot_dict):
    # one page per feature vs x; a "std" entry draws a +/- std band, phi4_n one line per species
    x = plot_dict["eval_x"]
    xd = plot_dict.get("xdependence")
    if not x or not xd:
        return
    multi = plot_dict.get("multi", False)
    series = xd if multi else [xd]
    names = [n for n in _FEATURE_LABELS if any(n in feats for feats in series)]
    cmap = plt.get_cmap("tab10")
    xa = np.asarray(x)
    with PdfPages(f"{plot_path}/xdependence.pdf") as file:
        for name in names:
            fig, ax = plt.subplots()
            ax.set_xscale("log")
            logy = name in _LOGY_FEATURES
            if logy:
                ax.set_yscale("log")
            bands = []  # deferred so the mean lines alone drive the autoscale
            for ip, feats in enumerate(series):
                feat = feats.get(name)
                if not feat:
                    continue
                color = cmap(ip) if multi else cmap(0)
                label = rf"$p_{ip}$" if multi else None
                mean = np.asarray(feat["mean"], dtype=float)
                ax.plot(xa, mean, "-", color=color, label=label)
                std = feat.get("std")
                if std is not None:
                    lower = mean - np.asarray(std, dtype=float)
                    if logy:  # mean-std can dip <= 0 near equilibrium
                        lower = np.maximum(lower, np.finfo(float).tiny)
                    bands.append((lower, mean + np.asarray(std, dtype=float), color))
            ylim = ax.get_ylim()  # lock to the mean lines, not the wide MC band
            for lower, upper, color in bands:
                ax.fill_between(xa, lower, upper, color=color, alpha=0.2, lw=0)
            ax.set_ylim(ylim)
            if name in ("n_over_n_eq", "n_over_n_start"):
                ax.axhline(1.0, color="k", ls="--", lw=0.5)
            ax.set_xlabel(r"$x$ (freeze-out clock)")
            ax.set_ylabel(_FEATURE_LABELS[name])
            if multi:
                ax.legend(frameon=False, fontsize=7)
            fig.savefig(file, format="pdf", bbox_inches="tight")
            plt.close()


# --- thermalization: N-species temperature convergence check ---------------------------------------


def _plot_thermalization(plot_path, plot_dict):
    # Page 1: per-species T_fit(x) vs the mean of the boundary T0's (the elastic/all thermalization
    # target). Page 2: the decay |T_fit_i(x) - mean(T0)| with an empirical exponential fit, overlaid
    # against the conjectured `thermalize_rate_theory` (amplitude-matched, only the slope is compared).
    x = plot_dict.get("eval_x")
    xd = plot_dict.get("xdependence")
    t0 = plot_dict.get("t0_species")
    if not x or not xd or not t0 or len(t0) < 2:
        return
    xa = np.asarray(x, dtype=float)
    t_mean0 = float(np.mean(t0))
    rate_theory = plot_dict.get("thermalize_rate_theory")
    cmap = plt.get_cmap("tab10")

    series = []
    for ip, feats in enumerate(xd):
        feat = feats.get("temperature")
        if feat:
            series.append((ip, np.asarray(feat["mean"], dtype=float)))
    if not series:
        return

    with PdfPages(f"{plot_path}/thermalization.pdf") as file:
        fig, ax = plt.subplots()
        ax.set_xscale("log")
        for ip, t in series:
            ax.plot(xa, t, "-o", ms=3, color=cmap(ip), label=rf"$p_{ip}$ ($T_0$={t0[ip]:.3g})")
        ax.axhline(t_mean0, color="k", ls="--", lw=0.5, label=r"mean $T_0$")
        ax.set_xlabel(r"$x$ (freeze-out clock)")
        ax.set_ylabel(r"$T_\mathrm{fit}$")
        ax.legend(frameon=False, fontsize=7)
        fig.savefig(file, format="pdf", bbox_inches="tight")
        plt.close()

        fig, ax = plt.subplots()
        ax.set_xscale("log")
        ax.set_yscale("log")
        theory_lines = []  # deferred: the guessed rate can be orders of magnitude off the data
        # (that mismatch is itself the finding), so it must never drive the axis autoscale
        for ip, t in series:
            dT = np.abs(t - t_mean0)
            mask = dT > 0
            px, py = xa[mask], dT[mask]
            if len(px) == 0:
                continue
            color = cmap(ip)
            ax.plot(px, py, "-o", ms=3, color=color, label=rf"$p_{ip}$")
            if len(px) >= 2:
                slope, intercept = np.polyfit(px, np.log(py), 1)
                fit_curve = np.exp(intercept + slope * px)
                ax.plot(px, fit_curve, ":", color=color, lw=1, label=rf"fit rate={-slope:.2e}")
            if rate_theory:
                theory_curve = py[0] * np.exp(-rate_theory * (px - px[0]))
                theory_lines.append((px, theory_curve, color))
        ylim = ax.get_ylim()  # lock to the data/fit before the (possibly wildly off) theory overlay
        for px, theory_curve, color in theory_lines:
            ax.plot(px, theory_curve, "--", color=color, lw=1, alpha=0.5)
        ax.set_ylim(ylim)
        if rate_theory:
            ax.text(
                0.05,
                0.05,
                rf"theory rate (guess) = {rate_theory:.3e}"
                "\ndashed = theory, amplitude-matched at first point (slope is the test)",
                transform=ax.transAxes,
                ha="left",
                va="bottom",
                fontsize=7,
            )
        ax.set_xlabel(r"$x$ (freeze-out clock)")
        ax.set_ylabel(r"$|T_\mathrm{fit} - \overline{T_0}|$")
        ax.legend(frameon=False, fontsize=7)
        fig.savefig(file, format="pdf", bbox_inches="tight")
        plt.close()
