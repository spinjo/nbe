"""Shared per-setpoint page builders: the three-panel learned-vs-reference comparison behind
distribution.pdf / density.pdf, plus the gamma-mixture and Phi-fit pages.

`setpoints` maps clock value -> vals dict (or -> {ip: vals} when multi), as built by
eval_utils.setpoint_vals; the clock is x for the marching experiments, the iteration for detbal."""

import numpy as np

from experiments.plots import save_page

YREF = [1e0, 1e-2, 1e-4, 1e-6]


def decade_guides(ax):
    ax.set_yticks(YREF)
    for yv in YREF:
        ax.axhline(yv, color="k", ls="--", lw=0.5)


def iter_setpoints(setpoints, multi=False):
    """Yields (clock, ip, vals); ip is None for the single-species case."""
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


def _three_panel_figure(tag):
    """A tall main panel over two deviation panels, tagged with the setpoint in the top corner."""
    import matplotlib.pyplot as plt

    fig, (ax1, ax2, ax3) = plt.subplots(
        3,
        1,
        figsize=(5, 5),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1, 1], "hspace": 0.0},
    )
    ax1.text(0.95, 0.95, tag, transform=ax1.transAxes, ha="right", va="top")
    return fig, ax1, ax2, ax3


def _deviation_panels(axes, x, curves, xlabel):
    """The two log panels under the main one; the window is fixed so pages compare across runs,
    but it clips, so a curve on the top edge means off the scale rather than at 10."""
    for ax, (y, label) in zip(axes, curves, strict=True):
        ax.set_yscale("log")
        ax.plot(x, y, "r-")
        ax.set_ylabel(label)
        decade_guides(ax)
        ax.set_ylim(1e-7, 1e1)
    axes[-1].set_xscale("log")
    axes[-1].set_xlabel(xlabel)


def plot_three_panel(
    file,
    setpoints,
    *,
    stem,
    labels,
    multi=False,
    grid_key="z",
    xlabel=r"$z = y/T_0$",
    clock_name="x",
    fix_ylim=False,
    true_label="true",
):
    """One page per setpoint into the already-open PdfPages `file` (caller owns it): learned vs
    reference on top, log-scale absolute and relative deviation below. fix_ylim pins the top panel
    to the reference's own range, for the density pages; f(y) spans decades and autoscales."""
    ylabel, diff_label, ratio_label = labels
    for clock, ip, vals in iter_setpoints(setpoints, multi=multi):
        z = np.asarray(vals[grid_key])
        learned = np.asarray(vals[f"{stem}_learned"])
        true = np.asarray(vals[f"{stem}_true"])
        fig, ax1, ax2, ax3 = _three_panel_figure(setpoint_tag(clock, ip, clock_name))
        ax1.plot(z, learned, "r-", label="learned")
        ax1.plot(z, true, "k--", label=true_label)
        ax1.set_ylabel(ylabel)
        if fix_ylim:
            top = float(true.max())
            ax1.set_ylim(-0.05 * top, 1.1 * top)
        ax1.legend(frameon=False, loc=3)

        diff = np.abs(learned - true)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.abs(learned / true - 1)
        _deviation_panels((ax2, ax3), z, [(diff, diff_label), (ratio, ratio_label)], xlabel)
        save_page(fig, file)


def plot_mixture(file, setpoints, *, multi=False, clock_name="x"):
    """One page per setpoint: gamma-mixture components in (alpha, lambda), marker area ~ weight."""
    import matplotlib.pyplot as plt

    for clock, ip, vals in iter_setpoints(setpoints, multi=multi):
        if vals.get("n_dist", 0) == 0:  # EquilibriumParticle has no gamma mixture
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


def plot_phi_fit(file, setpoints, *, multi=False, clock_name="x"):
    """One page per setpoint: Phi = (E-mu)/T vs E with the recovered straight-line fit."""
    for clock, ip, vals in iter_setpoints(setpoints, multi=multi):
        fit = vals["phi_fit"]
        E = np.asarray(fit["energy_rel"])
        Phi, Phi_fit = np.asarray(fit["Phi_learned"]), np.asarray(fit["Phi_fit"])
        fig, ax1, ax2, ax3 = _three_panel_figure(setpoint_tag(clock, ip, clock_name))
        ax1.set_xscale("log")
        ax1.set_yscale("log")
        ax1.plot(E, np.abs(Phi), "r-", label="learned")
        ax1.plot(E, np.abs(Phi_fit), "k--", label="fit")
        ax1.set_ylabel(r"$\Phi = -\log \frac{f}{1\pm f} = \frac{E - \mu}{T}$")
        ax1.legend(frameon=False, loc=4)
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
        _deviation_panels(
            (ax2, ax3),
            E,
            [
                (diff, r"$|\Phi_\mathrm{NN}-\Phi_\mathrm{fit}|$"),
                (rel, r"$\frac{|\Phi_\mathrm{NN}-\Phi_\mathrm{fit}|}{|\Phi_\mathrm{NN}|}$"),
            ],
            r"$E/T_0$",
        )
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
    grid_key="z",
    xlabel=r"$z = y/T_0$",
    true_label="true",
):
    """One PDF per (name, stem, labels, fix_ylim) page spec, reading `stem`_learned against
    `stem`_true, plus the optional phi_fit.pdf / mixture.pdf pages."""
    from matplotlib.backends.backend_pdf import PdfPages

    for name, stem, labels, fix_ylim in pages:
        with PdfPages(f"{plot_path}/{name}.pdf") as file:
            plot_three_panel(
                file,
                setpoints,
                stem=stem,
                labels=labels,
                multi=multi,
                clock_name=clock_name,
                fix_ylim=fix_ylim,
                grid_key=grid_key,
                xlabel=xlabel,
                true_label=true_label,
            )
    if phi_fit:
        with PdfPages(f"{plot_path}/phi_fit.pdf") as file:
            plot_phi_fit(file, setpoints, multi=multi, clock_name=clock_name)
    if mixture and any(v.get("n_dist", 0) for _, _, v in iter_setpoints(setpoints, multi=multi)):
        with PdfPages(f"{plot_path}/mixture.pdf") as file:
            plot_mixture(file, setpoints, multi=multi, clock_name=clock_name)
