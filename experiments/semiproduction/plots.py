"""Semiproduction plots: phi1's Y and T_phi1/T against x_phys, one line per eval row."""

import numpy as np

from experiments.plots import F_LABELS, P_LABELS, plot_common, plot_setpoints
from experiments.telemetry_plots import Pages


def _yield_pages(file, plot_dict):
    import matplotlib.pyplot as plt

    refs = {"clock_label": plot_dict["clock_label"], "log_clock": plot_dict["log_clock"]}
    pg = Pages(plot_dict["telemetry"], file, plt, refs)
    c = plot_dict["curves"]

    def draw_Y(ax):
        if not c["Y_dm"]:
            return False
        ax.plot(c["x_phys"], c["Y_dm"], color="C1", lw=1.2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"$x = m_{\phi_1}/T$")
        ax.set_ylabel(r"$Y_{\phi_1} = n_{\phi_1}/s$")
        return True

    def draw_T(ax):
        if not c["T_dm"]:
            return False
        T = plot_dict["m_rows"] / np.asarray(c["x_phys"])  # per row: m(c) / x_phys(c)
        ax.plot(c["x_phys"], np.asarray(c["T_dm"]) / T, color="C1", lw=1.2)
        ax.set_xscale("log")
        ax.set_xlabel(r"$x = m_{\phi_1}/T$")
        ax.set_ylabel(r"$T_{\phi_1}/T$ ($T_{\phi_1} = P_{\phi_1}/n_{\phi_1}$)")
        return True

    pg.page("Outcome", "yields (committed steps)", draw_Y)
    pg.page("Outcome", "kinetic temperatures", draw_T)


def train_plotter(cfg, plot_path, plot_dict):
    plot_common(cfg, plot_path, plot_dict, extra_pages=_yield_pages)
    plot_setpoints(
        plot_path,
        plot_dict["setpoints"],
        [("distribution", "f", F_LABELS, False), ("density", "prob", P_LABELS, True)],
    )
