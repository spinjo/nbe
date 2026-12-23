"""Coscattering plots: Y_psi1 and Y_psi2 against x_phys."""

import numpy as np

from experiments.plots import F_LABELS, P_LABELS, plot_common, plot_setpoints
from experiments.telemetry_plots import Pages


def _yield_pages(file, plot_dict):
    import matplotlib.pyplot as plt

    refs = {"clock_label": plot_dict["clock_label"], "log_clock": plot_dict["log_clock"]}
    pg = Pages(plot_dict["telemetry"], file, plt, refs)
    c, variant = plot_dict["curves"], plot_dict["variant"]

    def draw_Y(ax):
        if not c["Y_psi1"]:
            return False
        x = np.asarray(c["x_phys"])
        for key, label in (("Y_psi1", r"$Y_{\psi_1}$"), ("Y_psi2", r"$Y_{\psi_2}$")):
            ax.plot(x, c[key], lw=1.2, label=f"{label} ({variant})")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"$x = m/T$")
        ax.set_ylabel(r"$Y = n/s$")
        return True

    pg.page("Outcome", f"yields, variant {variant} (committed steps)", draw_Y)


def train_plotter(cfg, plot_path, plot_dict):
    plot_common(cfg, plot_path, plot_dict, extra_pages=_yield_pages)
    plot_setpoints(
        plot_path,
        plot_dict["setpoints"],
        [
            ("distribution", "f", F_LABELS, False),
            ("density", "prob", P_LABELS, True),
        ],
    )
