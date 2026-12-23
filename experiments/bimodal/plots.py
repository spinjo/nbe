"""Bimodal run plots: the common training pages plus Y(x) and T_kin/T(x) of phi1 and phi2."""

import numpy as np

from experiments.plots import F_LABELS, P_LABELS, plot_common, plot_setpoints
from experiments.telemetry_plots import Pages


def _yield_pages(file, plot_dict):
    import matplotlib.pyplot as plt

    refs = {"clock_label": plot_dict["clock_label"], "log_clock": plot_dict["log_clock"]}
    pg = Pages(plot_dict["telemetry"], file, plt, refs)
    c = plot_dict["curves"]

    def draw(keys, ylabel, logy):
        def fn(ax):
            if not c["x"]:
                return False
            for key in (k for k in keys if c[k]):  # no phi2 after the handover
                ax.plot(c["x"], np.asarray(c[key]), lw=1.2, label=key)
            ax.set_xscale("log")
            if logy:
                ax.set_yscale("log")
            ax.set_xlabel(r"$x = m_{\phi_2}/T$")
            ax.set_ylabel(ylabel)
            ax.legend()
            return True

        return fn

    pg.page("Outcome", "yields Y = n/s (committed steps)", draw(("Y_phi1", "Y_phi2"), r"$Y$", True))
    t_kin = draw(("T_phi1", "T_phi2"), r"$T_{\rm kin}/T$", True)
    pg.page("Outcome", "kinetic temperature P/n over T", t_kin)


def train_plotter(cfg, plot_path, plot_dict):
    plot_common(cfg, plot_path, plot_dict, extra_pages=_yield_pages)
    plot_setpoints(
        plot_path,
        plot_dict["setpoints"],
        [("distribution", "f", F_LABELS, False), ("density", "prob", P_LABELS, True)],
    )
