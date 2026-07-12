"""phi4 freeze-out plots. x = exp(logx) is the freeze-out clock; z = y/T_0."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from experiments.plots import plot_training_metric
from experiments.stepping_plots import plot_stepping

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


# --- stepping: per-ODE-step diagnostics (shared with best/phi4_n, see experiments/stepping_plots.py)


def _plot_stepping(cfg, plot_path, plot_dict):
    steps = plot_dict.get("march_steps") or []
    multi = plot_dict.get("multi", False)
    steps_per_species = steps if multi else [steps]
    # processes="all" moves number/energy between species, so per-species n/n0, e/e0 are physics,
    # not a solver-error meter, there.
    species_changing = multi and cfg.model.get("processes", "self") == "all"
    with PdfPages(f"{plot_path}/stepping.pdf") as file:
        plot_stepping(
            file,
            steps_per_species,
            clock_label=r"$x$ (freeze-out clock)",
            log_clock=True,
            cfg=cfg,
            totals=plot_dict.get("march_totals"),
            march_history=plot_dict.get("march_history"),
            monitor_history=plot_dict.get("monitor_history"),
            n_conserved=not species_changing,
            e_conserved=not species_changing,
        )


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
    if not any(vals.get("n_dist", 0) > 0 for _, _, vals in _iter_setpoints(plot_dict)):
        return  # no mixture particles (e.g. an all-EquilibriumParticle run) -> no mixture.pdf
    with PdfPages(f"{plot_path}/mixture.pdf") as file:
        for x, ip, vals in _iter_setpoints(plot_dict):
            if vals.get("n_dist", 0) == 0:  # EquilibriumParticle: no gamma mixture -> skip the page
                continue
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
