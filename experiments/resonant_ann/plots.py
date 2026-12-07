"""Resonant-annihilation run plots: forbidden_dm's pages with the rows labelled by delta."""

import numpy as np

from experiments.forbidden_dm.plots import _plot_rows
from experiments.forbidden_dm.plots import eval_plotter as eval_plotter
from experiments.plots import F_LABELS, P_LABELS, plot_common, plot_setpoints
from experiments.telemetry_plots import Pages


def _yield_pages(file, plot_dict):
    import matplotlib.pyplot as plt

    refs = {"clock_label": plot_dict["clock_label"], "log_clock": plot_dict["log_clock"]}
    pg = Pages(plot_dict["telemetry"], file, plt, refs)
    c, rows = plot_dict["curves"], _plot_rows(len(plot_dict["delta"]))

    def draw(key, ylabel, logy):
        def fn(ax):
            if not c[key]:
                return False
            v, x = np.asarray(c[key]), np.asarray(c["x_phys"])
            for k in rows:
                ax.plot(x, v[:, k], lw=1.2, label=rf"$\delta$ = {plot_dict['delta'][k]:.3g}")
            ax.set_xscale("log")
            if logy:
                ax.set_yscale("log")
            ax.set_xlabel(r"$x = m_\chi/T$")
            ax.set_ylabel(ylabel)
            return True

        return fn

    pg.page("Outcome", "yield Y = n/s per species (committed steps)", draw("Y", r"$Y$", True))
    pg.page(
        "Outcome", "DM temperature parameter y", draw("y", r"$y = m_\chi T_\chi / s^{2/3}$", False)
    )


def train_plotter(cfg, plot_path, plot_dict):
    plot_common(cfg, plot_path, plot_dict, extra_pages=_yield_pages)
    plot_setpoints(
        plot_path,
        plot_dict["setpoints"],
        [("distribution", "f", F_LABELS, False), ("density", "prob", P_LABELS, True)],
    )
