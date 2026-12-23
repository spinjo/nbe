"""phi4 freeze-out plots: x = exp(logx) is the freeze-out clock, z = y/T_0."""

import numpy as np

from experiments.plots import F_LABELS, P_LABELS, plot_common, plot_setpoints, plot_xdependence
from experiments.telemetry_plots import Pages


def _relic_pages(file, plot_dict):
    """stepping.pdf's relic page: n/n_eq along the march."""
    import matplotlib.pyplot as plt

    refs = {"clock_label": plot_dict["clock_label"], "log_clock": plot_dict["log_clock"]}
    pg = Pages(plot_dict["telemetry"], file, plt, refs)
    pg.page(
        "Outcome",
        "number density relative to equilibrium (the freeze-out relic)",
        pg.scalar("n_over_neq", ylabel=r"$n/n_{eq}$", scale="log", hlines=(1.0,)),
    )


def train_plotter(cfg, plot_path, plot_dict):
    plot_common(cfg, plot_path, plot_dict, extra_pages=_relic_pages)
    if plot_dict.get("boundary"):
        # the data sibling of mixture.pdf; paper/equilibrium/eval.py reads it
        np.savez_compressed(f"{plot_path}/mixture.npz", **plot_dict["boundary"])
    plot_setpoints(
        plot_path,
        plot_dict["setpoints"],
        # p(y) is O(1); f(y) spans decades
        [
            ("distribution", "f", F_LABELS, False),
            ("density", "prob", P_LABELS, True),
        ],
        phi_fit=True,
        mixture=True,
    )


def eval_plotter(cfg, plot_path, plot_dict):
    if plot_dict["eval_x"]:
        hlines = {"n_over_n_eq": 1.0, "e_over_e_start": 1.0, "n_over_n_start": 1.0}
        plot_xdependence(
            plot_path,
            plot_dict["eval_x"],
            plot_dict["xdependence"],
            clock_label=plot_dict["clock_label"],
            log_clock=plot_dict["log_clock"],
            hlines=hlines,
        )
