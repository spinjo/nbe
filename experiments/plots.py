"""Plot pages shared by the experiments: training, per-setpoint distributions, x-dependence."""

import numpy as np

from experiments.telemetry_plots import plot_stepping


def save_page(fig, file):
    """Write `fig` as one page of the open PdfPages `file` and close it."""
    import matplotlib.pyplot as plt

    fig.savefig(file, format="pdf", bbox_inches="tight")
    plt.close(fig)


def plot_common(cfg, plot_path, plot_dict, *, extra_pages=None):
    """pretraining.pdf and stepping.pdf for every marching experiment (telemetry.npz: run())."""
    from matplotlib.backends.backend_pdf import PdfPages

    if plot_dict["train_loss"]:
        with PdfPages(f"{plot_path}/pretraining.pdf") as file:
            plot_training_metric(
                file=file,
                metrics=[plot_dict["train_loss"], plot_dict["val_loss"]],
                xs=[None, plot_dict["val_step"]],
                metric_label="Pretrain loss",
                labels=["train", "val"],
                lr=plot_dict["train_lr"],
                logy=True,
            )
            for key, vals in plot_dict["train_metrics"].items():
                if len(vals):
                    plot_training_metric(file=file, metrics=[vals], metric_label=key, labels=[key])

    ev = cfg.evolution
    refs = {
        "clock_label": plot_dict["clock_label"],
        "log_clock": plot_dict["log_clock"],
        "dlogx_min": ev.dlogx_min,
        "dlogx_max": ev.dlogx_max,
        "pi_tol": float(ev.pi.tol) if ev.step_control == "pi" else None,
        "cfl_guard": ev.cfl_guard,
    }
    tel = plot_dict["telemetry"]
    with PdfPages(f"{plot_path}/stepping.pdf") as file:
        plot_stepping(tel, file, refs)
        if extra_pages is not None:
            extra_pages(file, plot_dict)


def plot_training_metric(file, metrics, metric_label, labels, *, xs=None, lr=None, logy=False):
    """Training curves vs iteration; `xs` places a series recorded at other steps (val_step)."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    for metric, label, x in zip(metrics, labels, xs or [None] * len(metrics), strict=True):
        if len(metric) == 0:
            continue
        its = np.arange(1, len(metric) + 1) if x is None else np.asarray(x)
        assert len(its) == len(metric), f"series {label!r}: {len(metric)} points, {len(its)} steps"
        ax.plot(its, np.where(np.isfinite(metric), metric, np.nan), label=label)

    if logy:
        ax.set_yscale("log")
    if lr is not None:
        axright = ax.twinx()
        axright.plot(range(1, len(lr) + 1), np.where(np.isfinite(lr), lr, np.nan), color="crimson")
        axright.set_ylabel("Learning rate")
    ax.set_ylabel(metric_label)
    ax.set_xlabel("Number of iterations")
    if ax.get_legend_handles_labels()[1]:  # a label-less legend warns
        ax.legend(frameon=False, loc="upper right")
    save_page(fig, file)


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


def decade_guides(ax):
    decades = [1e0, 1e-2, 1e-4, 1e-6]
    ax.set_yticks(decades)
    for yv in decades:
        ax.axhline(yv, color="k", ls="--", lw=0.5)


def _iter_setpoints(setpoints):
    """(clock, ip, vals) from clock -> vals or clock -> {ip: vals}; ip is None for the former."""
    for clock, entry in sorted(setpoints.items()):
        per_species = entry if isinstance(next(iter(entry)), int) else {None: entry}
        for ip, vals in sorted(per_species.items()):
            yield clock, ip, vals


def _setpoint_tag(clock, ip, clock_name):
    value = f"{clock:.2e}" if isinstance(clock, float) else f"{clock}"  # detbal clocks iterations
    tag = f"{clock_name} = {value}"
    return tag if ip is None else tag + rf", $p_{ip}$"


def _tag(ax, text):
    ax.text(0.95, 0.95, text, transform=ax.transAxes, ha="right", va="top")


def _three_panel_figure(tag):
    """A tall main panel over two deviation panels, tagged top right."""
    import matplotlib.pyplot as plt

    fig, (ax1, ax2, ax3) = plt.subplots(
        3,
        1,
        figsize=(5, 5),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1, 1], "hspace": 0.0},
    )
    _tag(ax1, tag)
    return fig, ax1, ax2, ax3


def _deviation_panels(axes, x, curves, xlabel):
    """Two log panels in a fixed window so runs compare; a curve on the top edge is off scale."""
    for ax, (y, label) in zip(axes, curves, strict=True):
        ax.set_yscale("log")
        ax.plot(x, y, "r-")
        ax.set_ylabel(label)
        decade_guides(ax)
        ax.set_ylim(1e-7, 1e1)
    axes[-1].set_xscale("log")
    axes[-1].set_xlabel(xlabel)


def _mixture_pages(file, setpoints, clock_name):
    """Gamma-mixture components in (alpha, lambda), marker area ~ weight."""
    import matplotlib.pyplot as plt

    for clock, ip, vals in _iter_setpoints(setpoints):
        if vals["n_dist"] == 0:  # EquilibriumParticle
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
        _tag(ax, _setpoint_tag(clock, ip, clock_name))
        save_page(fig, file)


def _phi_fit_pages(file, setpoints, clock_name):
    """Phi = (E-mu)/T vs E against its straight-line fit."""
    for clock, ip, vals in _iter_setpoints(setpoints):
        fit = vals["phi_fit"]
        E = np.asarray(fit["energy_rel"])
        Phi, Phi_fit = np.asarray(fit["Phi_learned"]), np.asarray(fit["Phi_fit"])
        fig, ax1, ax2, ax3 = _three_panel_figure(_setpoint_tag(clock, ip, clock_name))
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
    clock_name="x",
    phi_fit=False,
    mixture=False,
    grid_key="z",
    xlabel=r"$z = y/T_0$",
    true_label="true",
):
    """One PDF per (name, stem, labels, fix_ylim) spec, `stem`_learned vs `stem`_true per setpoint.

    `setpoints` maps clock -> vals, or clock -> {ip: vals} for several species. fix_ylim pins the
    top panel to the reference's range; phi_fit and mixture add phi_fit.pdf and mixture.pdf."""
    from matplotlib.backends.backend_pdf import PdfPages

    for name, stem, (ylabel, diff_label, ratio_label), fix_ylim in pages:
        with PdfPages(f"{plot_path}/{name}.pdf") as file:
            for clock, ip, vals in _iter_setpoints(setpoints):
                z = np.asarray(vals[grid_key])
                learned = np.asarray(vals[f"{stem}_learned"])
                true = np.asarray(vals[f"{stem}_true"])
                fig, ax1, ax2, ax3 = _three_panel_figure(_setpoint_tag(clock, ip, clock_name))
                ax1.plot(z, learned, "r-", label="learned")
                ax1.plot(z, true, "k--", label=true_label)
                ax1.set_ylabel(ylabel)
                top = float(true.max())
                if fix_ylim and np.isfinite(top):  # the eq reference is 0/0 where n_eq underflows
                    ax1.set_ylim(-0.05 * top, 1.1 * top)
                ax1.legend(frameon=False, loc=3)

                diff = np.abs(learned - true)
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratio = np.abs(learned / true - 1)
                _deviation_panels((ax2, ax3), z, [(diff, diff_label), (ratio, ratio_label)], xlabel)
                save_page(fig, file)
    if phi_fit:
        with PdfPages(f"{plot_path}/phi_fit.pdf") as file:
            _phi_fit_pages(file, setpoints, clock_name)
    if mixture:  # a PdfPages with no page writes no file
        with PdfPages(f"{plot_path}/mixture.pdf") as file:
            _mixture_pages(file, setpoints, clock_name)


# phi4's features, in default page order
_FEATURE_LABELS = {
    "n_over_n_eq": r"$n / n_\mathrm{eq}$ (relic)",
    "n_over_n_start": r"$n / n(x_0)$ (conservation)",
    "e_over_e_start": r"$e / e(x_0)$ (conservation)",
    "n": r"$n$ (learned)",
    "n_eq": r"$n_\mathrm{eq}$",
    "coll_over_h": r"$\langle |C / H| \rangle$ (net)",
    "gain_over_h": r"$\langle \Gamma_+ / H \rangle$ (gain)",
    "loss_over_h": r"$\langle \Gamma_- / H \rangle$ (loss)",
    "temperature": r"$T_\mathrm{fit}$",
    "chem_potential": r"$\mu_\mathrm{fit}$",
    "m_over_T": r"$m_\mathrm{eff} / T$",
    "eta_density": r"$\eta$ density",
    "energy_density": r"energy density",
    "pressure_density": r"pressure density",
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


def _expand_order(order, series):
    """Features in `order`, each followed by its [process] variants; unlisted ones last."""
    present = list(dict.fromkeys(name for feats in series for name in feats))
    out = []
    for base in order:
        if base in present:
            out.append(base)
        out += sorted(n for n in present if n.startswith(f"{base}["))
    return out + [n for n in present if n not in out]


def plot_xdependence(
    plot_path,
    x,
    series,
    *,
    clock_label,
    log_clock,
    feature_order=None,
    labels=None,
    hlines=None,
    overlays=None,
):
    """xdependence.pdf: per feature, a mean line (+/- std band) per species of `series` vs `x`.

    overlays: {feature: (y_values, style, label)}, kept out of the autoscale like the bands."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    labels = {**_FEATURE_LABELS, **(labels or {})}
    order = _expand_order(feature_order or list(_FEATURE_LABELS), series)
    multi = len(series) > 1
    xa = np.asarray(x)
    with PdfPages(f"{plot_path}/xdependence.pdf") as file:
        for name in order:
            base, _, process = name.partition("[")
            fig, ax = plt.subplots()
            if log_clock:
                ax.set_xscale("log")
            logy = base in _LOGY_FEATURES
            if logy:
                ax.set_yscale("log")
            bands = []
            for ip, feats in enumerate(series):
                feat = feats.get(name)
                if not feat:
                    continue
                color = f"C{ip}"
                mean = np.asarray(feat["mean"], dtype=float)
                ax.plot(xa, mean, "-", color=color, label=rf"$p_{ip}$" if multi else None)
                std = feat.get("std")
                if std is not None:
                    std = np.asarray(std, dtype=float)
                    lower = mean - std
                    if logy:  # mean - std can dip <= 0 near equilibrium
                        lower = np.maximum(lower, np.finfo(float).tiny)
                    bands.append((lower, mean + std, color))
            ylim = ax.get_ylim()  # autoscale to the mean lines only
            for lower, upper, color in bands:
                ax.fill_between(xa, lower, upper, color=color, alpha=0.2, lw=0)
            overlay = (overlays or {}).get(name)
            if overlay:
                y_vals, style, overlay_label = overlay
                ax.plot(xa, y_vals, label=overlay_label, **style)
            ax.set_ylim(ylim)
            hline = (hlines or {}).get(base)
            if hline is not None:
                ax.axhline(hline, color="k", ls="--", lw=0.5)
            ax.set_xlabel(clock_label)
            ax.set_ylabel(labels.get(base, base) + (f"  {process[:-1]}" if process else ""))
            if multi or overlay:
                ax.legend(frameon=False, fontsize=7)
            save_page(fig, file)
