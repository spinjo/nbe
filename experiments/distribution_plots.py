"""Shared per-setpoint page builders: the three-panel learned-vs-reference comparison behind
distribution.pdf / density.pdf, plus the gamma-mixture and Phi-fit pages. `plot_setpoints` renders
a whole experiment's file set from a list of page specs.

Three-panel layout: top = learned (red) vs reference (black dashed) with a per-page clock tag,
bottom two = log-scale absolute/relative deviation with fixed decade gridlines and a fixed
(1e-7, 1e1) window.

`setpoints` maps clock value -> vals dict (or -> {ip: vals} when multi), as built by
eval_utils.setpoint_vals; the clock is x for the marching experiments, the iteration for detbal."""

import numpy as np

from experiments.plots import save_page

YREF = [1e0, 1e-2, 1e-4, 1e-6]  # gridlines on the log deviation panels


def decade_guides(ax):
    ax.set_yticks(YREF)
    for yv in YREF:
        ax.axhline(yv, color="k", ls="--", lw=0.5)


def iter_setpoints(setpoints, multi=False):
    # yields (clock, ip, vals); ip is None for the single-species case
    if multi:
        for c, per_species in sorted(setpoints.items()):
            for ip, vals in sorted(per_species.items()):
                yield c, ip, vals
    else:
        for c, vals in sorted(setpoints.items()):
            yield c, None, vals


def setpoint_tag(clock, ip, clock_name="x"):
    value = f"{clock:.2e}" if isinstance(clock, float) else f"{clock}"  # detbal clocks iterations
    tag = f"{clock_name} = {value}"
    return tag if ip is None else tag + rf", $p_{ip}$"


F_LABELS = (
    r"$f(y)$",
    r"$|f_\mathrm{NN} - f_\mathrm{equi}|$",
    r"$|f_\mathrm{NN}/f_\mathrm{equi}-1|$",
)
P_LABELS = (
    r"$p(y)$",
    r"$|p_\mathrm{NN} - p_\mathrm{equi}|$",
    r"$|p_\mathrm{NN}/p_\mathrm{equi}-1|$",
)


def plot_three_panel(
    file,
    setpoints,
    *,
    learned_key,
    true_key,
    labels,
    multi=False,
    grid_key="z",
    xlabel=r"$z = y/T_0$",
    clock_name="x",
    fix_ylim=False,
    true_label="true",
):
    """One page per setpoint into the already-open PdfPages `file` (caller owns it). `labels` =
    (ylabel, diff_label, ratio_label); fix_ylim pins the top panel to the reference's O(1) range
    (density pages; f(y) spans decades and autoscales); `true_label` names the reference curve
    ("true" for equilibrium, "BE endpoint" for best)."""
    import matplotlib.pyplot as plt

    ylabel, diff_label, ratio_label = labels
    for clock, ip, vals in iter_setpoints(setpoints, multi=multi):
        z = np.asarray(vals[grid_key])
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
        ax1.plot(z, true, "k--", label=true_label)
        ax1.set_ylabel(ylabel)
        if fix_ylim:
            ax1.set_ylim(-0.05, float(true.max()) * 1.1)
        ax1.legend(frameon=False, loc=3)
        ax1.text(
            0.95,
            0.95,
            setpoint_tag(clock, ip, clock_name),
            transform=ax1.transAxes,
            ha="right",
            va="top",
        )

        with np.errstate(divide="ignore", invalid="ignore"):
            diff = np.abs(learned - true)
            ratio = np.abs(learned / true - 1)
        for ax, vy, lab in [(ax2, diff, diff_label), (ax3, ratio, ratio_label)]:
            ax.set_yscale("log")
            ax.plot(z, vy, "r-")
            ax.set_ylabel(lab)
            decade_guides(ax)
            # fixed window so pages are comparable across runs -- but it CLIPS both ways, so a
            # curve pinned to the top edge means "off the scale", not "at 10"
            ax.set_ylim(1e-7, 1e1)
        ax3.set_xscale("log")
        ax3.set_xlabel(xlabel)
        save_page(fig, file)


def plot_mixture(file, setpoints, *, multi=False, clock_name="x"):
    """One page per setpoint: gamma-mixture components in (alpha, lambda), marker area ~ weight."""
    import matplotlib.pyplot as plt

    for clock, ip, vals in iter_setpoints(setpoints, multi=multi):
        if vals.get("n_dist", 0) == 0:  # EquilibriumParticle: no gamma mixture -> skip the page
            continue
        fig, ax = plt.subplots(1, 1, figsize=(5, 4))
        ax.scatter(
            np.asarray(vals["conc"]),
            np.asarray(vals["rate"]),
            s=vals["n_dist"] * np.asarray(vals["weights"]),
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
        ax.text(
            0.95,
            0.95,
            setpoint_tag(clock, ip, clock_name),
            transform=ax.transAxes,
            ha="right",
            va="top",
        )
        save_page(fig, file)


def has_mixture(setpoints, multi=False):
    return any(vals.get("n_dist", 0) > 0 for _, _, vals in iter_setpoints(setpoints, multi=multi))


def plot_phi_fit(file, setpoints, *, multi=False, clock_name="x"):
    """One page per setpoint: Phi = (E-mu)/T vs E with the recovered straight-line fit."""
    import matplotlib.pyplot as plt

    for clock, ip, vals in iter_setpoints(setpoints, multi=multi):
        fit = vals["phi_fit"]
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
        ax1.set_xscale("log")
        ax1.set_yscale("log")
        ax1.plot(E, np.abs(Phi), "r-", label="learned")
        ax1.plot(E, np.abs(Phi_fit), "k--", label="fit")
        ax1.set_ylabel(r"$\Phi = -\log \frac{f}{1\pm f} = \frac{E - \mu}{T}$")
        ax1.legend(frameon=False, loc=4)
        ax1.text(
            0.95,
            0.95,
            setpoint_tag(clock, ip, clock_name),
            transform=ax1.transAxes,
            ha="right",
            va="top",
        )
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
            decade_guides(ax)
            ax.set_ylim(1e-7, 1e1)
        ax3.set_xscale("log")
        ax3.set_xlabel(r"$E/T_0$")
        save_page(fig, file)


def plot_setpoints(
    plot_path,
    setpoints,
    pages,
    *,
    multi=False,
    clock_name="x",
    phi_fit=False,
    mixture=False,
    **kwargs,
):
    """One PDF per (name, learned_key, true_key, labels, fix_ylim) page spec, plus the optional
    phi_fit.pdf / mixture.pdf pages; `kwargs` is forwarded to plot_three_panel."""
    from matplotlib.backends.backend_pdf import PdfPages

    for name, learned_key, true_key, labels, fix_ylim in pages:
        with PdfPages(f"{plot_path}/{name}.pdf") as file:
            plot_three_panel(
                file,
                setpoints,
                learned_key=learned_key,
                true_key=true_key,
                labels=labels,
                multi=multi,
                clock_name=clock_name,
                fix_ylim=fix_ylim,
                **kwargs,
            )
    if phi_fit:
        with PdfPages(f"{plot_path}/phi_fit.pdf") as file:
            plot_phi_fit(file, setpoints, multi=multi, clock_name=clock_name)
    if mixture and has_mixture(setpoints, multi=multi):
        with PdfPages(f"{plot_path}/mixture.pdf") as file:
            plot_mixture(file, setpoints, multi=multi, clock_name=clock_name)
