"""phi4 freeze-out plots. x = exp(logx) is the freeze-out clock; z = y/T_0. The generic page
builders (three-panel setpoints, xdependence features, stepping) live in experiments/ shared
modules -- this file keeps only the phi4-specific pages (mixture, Phi fits)."""

import numpy as np

from experiments.distribution_plots import (
    F_LABELS,
    P_LABELS,
    has_mixture,
    plot_mixture,
    plot_phi_fit,
    plot_three_panel,
)
from experiments.plots import plot_common
from experiments.xdependence_plots import plot_xdependence


def plotter(cfg, plot_path, plot_dict):
    plot_common(cfg, plot_path, plot_dict)
    if plot_dict.get("boundary"):
        # the data sibling of mixture.pdf; paper/equilibrium.py reads it
        np.savez_compressed(f"{plot_path}/mixture.npz", **plot_dict["boundary"])
    if plot_dict.get("setpoints"):
        _plot_setpoints(plot_path, plot_dict)
    if plot_dict.get("eval_x") and plot_dict.get("xdependence"):
        _plot_xdependence(plot_path, plot_dict)


# --- setpoint distributions ------------------------------------------------------------------------


def _plot_setpoints(plot_path, plot_dict):
    from matplotlib.backends.backend_pdf import PdfPages

    multi = plot_dict.get("multi", False)
    sp = plot_dict["setpoints"]
    with PdfPages(f"{plot_path}/distribution.pdf") as file:
        plot_three_panel(
            file, sp, learned_key="f_learned", true_key="f_true", labels=F_LABELS, multi=multi
        )
    with PdfPages(f"{plot_path}/density.pdf") as file:
        plot_three_panel(
            file,
            sp,
            learned_key="prob_learned",
            true_key="prob_true",
            labels=P_LABELS,
            multi=multi,
            fix_ylim=True,  # p(y) is O(1); f(y) spans decades
        )
    with PdfPages(f"{plot_path}/phi_fit.pdf") as file:
        plot_phi_fit(file, sp, multi=multi)
    if not multi and has_mixture(sp):
        with PdfPages(f"{plot_path}/mixture.pdf") as file:
            plot_mixture(file, sp)


# --- xdependence: feature-vs-x evolution (shared builder; phi4 uses the default feature set) -------


def _plot_xdependence(plot_path, plot_dict):
    # one page per feature vs x; a "std" entry draws a +/- std band, phi4_n one line per species
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(f"{plot_path}/xdependence.pdf") as file:
        plot_xdependence(
            file,
            plot_dict["eval_x"],
            plot_dict["xdependence"],
            clock_label=r"$x$ (freeze-out clock)",
            log_clock=True,
        )
