"""Forbidden-scalar run plots: the common training pages plus Y(x_phys) and y(x_phys) per eval row."""

import numpy as np

from experiments.plots import F_LABELS, P_LABELS, plot_common, plot_setpoints, plot_xdependence
from experiments.telemetry_plots import Pages


def _plot_rows(K, most=8):
    """All of a short row set, else ~most evenly spaced rows incl. both ends."""
    return (
        list(range(K))
        if K <= most
        else sorted({round(i * (K - 1) / (most - 1)) for i in range(most)})
    )


def _yield_pages(file, plot_dict):
    import matplotlib.pyplot as plt

    refs = {"clock_label": plot_dict["clock_label"], "log_clock": plot_dict["log_clock"]}
    pg = Pages(plot_dict["telemetry"], file, plt, refs)
    c, rows = plot_dict["curves"], _plot_rows(len(plot_dict["r"]))

    def draw(key, ylabel, logy):
        def fn(ax):
            if not c[key]:
                return False
            v, x = np.asarray(c[key]), np.asarray(c["x_phys"])
            for k in rows:
                ax.plot(
                    x,
                    v[:, k],
                    lw=1.2,
                    label=f"r = {plot_dict['r'][k]:.3g}",
                )
            ax.set_xscale("log")
            if logy:
                ax.set_yscale("log")
            ax.set_xlabel(r"$x = m_1/T$")
            ax.set_ylabel(ylabel)
            return True

        return fn

    pg.page("Outcome", "yield Y = n/s (committed steps)", draw("Y", r"$Y$", True))
    pg.page(
        "Outcome",
        "DM temperature parameter y (Fig. 8 right)",
        draw("y", r"$y = m_1 T_\chi / s^{2/3}$", False),
    )


def train_plotter(cfg, plot_path, plot_dict):
    plot_common(cfg, plot_path, plot_dict, extra_pages=_yield_pages)
    plot_setpoints(
        plot_path,
        plot_dict["setpoints"],
        [("distribution", "f", F_LABELS, False), ("density", "prob", P_LABELS, True)],
    )


def eval_plotter(cfg, plot_path, plot_dict):
    if plot_dict["eval_x"]:
        plot_xdependence(
            plot_path,
            plot_dict["eval_x"],
            plot_dict["xdependence"],
            clock_label=plot_dict["clock_label"],
            log_clock=plot_dict["log_clock"],
            hlines={"n_over_n_eq": 1.0},
        )
