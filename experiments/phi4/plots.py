"""phi4 freeze-out plots. x = exp(logx) is the freeze-out clock; z = y/T_0. The generic page
builders (three-panel setpoints, xdependence features, stepping) live in experiments/ shared
modules -- this file keeps only the phi4-specific pages (mixture, Phi fits, thermalization)."""

import numpy as np

from experiments.distribution_plots import YREF, iter_setpoints, plot_three_panel, setpoint_tag
from experiments.plots import plot_training_metric
from experiments.utils import stepping_refs
from experiments.xdependence_plots import plot_xdependence


def plotter(cfg, plot_path, plot_dict):
    if cfg.train and plot_dict.get("train_loss"):
        _plot_pretraining(plot_path, plot_dict)
    if plot_dict.get("telemetry") is not None:
        _plot_stepping(cfg, plot_path, plot_dict)
    if plot_dict.get("boundary"):
        _save_mixture_npz(plot_path, plot_dict)
    if plot_dict.get("setpoints"):
        _plot_setpoints(plot_path, plot_dict)
    if plot_dict.get("eval_x"):
        _plot_xdependence(plot_path, plot_dict)
        if plot_dict.get("multi"):
            _plot_thermalization(plot_path, plot_dict)


def _plot_pretraining(plot_path, plot_dict):
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(f"{plot_path}/pretraining.pdf") as file:
        plot_training_metric(
            file=file,
            metrics=[plot_dict["train_loss"], plot_dict["val_loss"]],
            xs=[None, plot_dict["val_step"]],
            metric_label="Pretrain loss",
            labels=["train", "val"],
            rightmetric=plot_dict["train_lr"],
            rightlabel="Learning rate",
            logy=True,
        )
        for key, vals in plot_dict.get("train_metrics", {}).items():
            if len(vals):
                plot_training_metric(file=file, metrics=[vals], metric_label=key, labels=[key])


# --- stepping: per-ODE-step diagnostics via Telemetry.plot (also persists telemetry.npz) ---------


def _plot_stepping(cfg, plot_path, plot_dict):
    from matplotlib.backends.backend_pdf import PdfPages

    tel = plot_dict["telemetry"]
    tel.save_npz(f"{plot_path}/telemetry.npz")
    with PdfPages(f"{plot_path}/stepping.pdf") as file:
        tel.plot(file, refs=stepping_refs(cfg))


# --- boundary condition: LearnedParticle.export_mixture, the data sibling of mixture.pdf ----------


def _save_mixture_npz(plot_path, plot_dict):
    np.savez_compressed(f"{plot_path}/mixture.npz", **plot_dict["boundary"])


# --- setpoint distributions ------------------------------------------------------------------------


def _plot_setpoints(plot_path, plot_dict):
    from matplotlib.backends.backend_pdf import PdfPages

    multi = plot_dict.get("multi", False)
    sp = plot_dict["setpoints"]
    with PdfPages(f"{plot_path}/distribution.pdf") as file:
        plot_three_panel(
            file, sp, learned_key="f_learned", true_key="f_true", labels=_F_LABELS, multi=multi
        )
    with PdfPages(f"{plot_path}/density.pdf") as file:
        plot_three_panel(
            file,
            sp,
            learned_key="prob_learned",
            true_key="prob_true",
            labels=_P_LABELS,
            multi=multi,
            fix_ylim=True,  # p(y) is O(1); f(y) spans decades
        )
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


def _plot_mixture(plot_path, plot_dict):
    # gamma-mixture components in (alpha, lambda) space, marker area ~ mixture weight
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    sp, multi = plot_dict["setpoints"], plot_dict.get("multi", False)
    if not any(vals.get("n_dist", 0) > 0 for _, _, vals in iter_setpoints(sp, multi=multi)):
        return  # no mixture particles (e.g. an all-EquilibriumParticle run) -> no mixture.pdf
    with PdfPages(f"{plot_path}/mixture.pdf") as file:
        for x, ip, vals in iter_setpoints(sp, multi=multi):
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
            ax.text(0.95, 0.95, setpoint_tag(x, ip), transform=ax.transAxes, ha="right", va="top")
            fig.savefig(file, format="pdf")
            plt.close(fig)


def _plot_phi(plot_path, plot_dict, *, form, filename):
    # Phi = (E-mu)/T vs E with the recovered straight-line fit
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    key = f"{form}_fit"
    with PdfPages(f"{plot_path}/{filename}.pdf") as file:
        for x, ip, vals in iter_setpoints(
            plot_dict["setpoints"], multi=plot_dict.get("multi", False)
        ):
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
            ax1.set_ylabel(r"$\Phi = -\log \frac{f}{1\pm f} = \frac{E - \mu}{T}$")
            ax1.legend(frameon=False, loc=4)
            ax1.text(0.95, 0.95, setpoint_tag(x, ip), transform=ax1.transAxes, ha="right", va="top")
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
                ax.set_yticks(YREF)
                for yv in YREF:
                    ax.axhline(yv, color="k", ls="--", lw=0.5)
                ax.set_ylim(1e-7, 1e1)
            if form == "log":
                ax3.set_xscale("log")
            ax3.set_xlabel(r"$E/T_0$")
            fig.savefig(file, format="pdf")
            plt.close(fig)


# --- xdependence: feature-vs-x evolution (shared builder; phi4 uses the default feature set) -------


def _plot_xdependence(plot_path, plot_dict):
    # one page per feature vs x; a "std" entry draws a +/- std band, phi4_n one line per species
    from matplotlib.backends.backend_pdf import PdfPages

    x = plot_dict["eval_x"]
    xd = plot_dict.get("xdependence")
    if not x or not xd:
        return
    multi = plot_dict.get("multi", False)
    with PdfPages(f"{plot_path}/xdependence.pdf") as file:
        plot_xdependence(
            file, x, xd if multi else [xd], clock_label=r"$x$ (freeze-out clock)", log_clock=True
        )


# --- thermalization: N-species temperature convergence check ---------------------------------------


def _plot_thermalization(plot_path, plot_dict):
    # Page 1: per-species T_fit(x) vs the mean of the boundary T0's (the elastic/all thermalization
    # target). Page 2: the decay |T_fit_i(x) - mean(T0)| with an empirical exponential fit, overlaid
    # against the conjectured `thermalize_rate_theory` (amplitude-matched, only the slope is
    # compared). Both are exp(-rate*(x-x0)) in LINEAR x: rate is Gamma/H at x=1 and Gamma/H grows as
    # x, so int (Gamma/H) dlogx = rate*(x-x0) -- see experiment_n.py's thermalize_rate_theory.
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    x = plot_dict.get("eval_x")
    xd = plot_dict.get("xdependence")
    t0 = plot_dict.get("t0_species")
    if not x or not xd or not t0 or len(t0) < 2:
        return
    xa = np.asarray(x, dtype=float)
    # scattering redistributes ENERGY, not temperature: for N equal-dofs species in the effectively
    # massless regime the march starts in, the asymptote is the quartic mean (rho ~ T^4), not the
    # arithmetic one -- which sits ~12% of the initial gap away and floors page 2's residual.
    t_mean0 = float(np.mean(np.asarray(t0, dtype=float) ** 4) ** 0.25)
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
        ax.axhline(t_mean0, color="k", ls="--", lw=0.5, label=r"$(\overline{T_0^4})^{1/4}$")
        ax.set_xlabel(r"$x$ (freeze-out clock)")
        ax.set_ylabel(r"$T_\mathrm{fit}$")
        ax.legend(frameon=False, fontsize=7)
        fig.savefig(file, format="pdf", bbox_inches="tight")
        plt.close(fig)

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
        ax.set_ylabel(r"$|T_\mathrm{fit} - (\overline{T_0^4})^{1/4}|$")
        ax.legend(frameon=False, fontsize=7)
        fig.savefig(file, format="pdf", bbox_inches="tight")
        plt.close(fig)
