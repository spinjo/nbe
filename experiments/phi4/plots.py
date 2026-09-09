"""phi4 freeze-out plots: x = exp(logx) is the freeze-out clock, z = y/T_0. Every page comes from
the shared builders in experiments/, on their default feature set and labels."""

import numpy as np

from experiments.distribution_plots import F_LABELS, P_LABELS, plot_setpoints
from experiments.plots import plot_common
from experiments.xdependence_plots import plot_xdependence


def train_plotter(cfg, plot_path, plot_dict):
    plot_common(cfg, plot_path, plot_dict)
    if plot_dict.get("boundary"):
        # the data sibling of mixture.pdf; paper/equilibrium.py reads it
        np.savez_compressed(f"{plot_path}/mixture.npz", **plot_dict["boundary"])
    multi = plot_dict["multi"]
    if plot_dict["setpoints"]:
        plot_setpoints(
            plot_path,
            plot_dict["setpoints"],
            # p(y) is O(1); f(y) spans decades
            [
                ("distribution", "f", F_LABELS, False),
                ("density", "prob", P_LABELS, True),
            ],
            multi=multi,
            phi_fit=True,
            mixture=not multi,
        )


def eval_plotter(cfg, plot_path, plot_dict):
    if plot_dict["eval_x"]:
        # one page per feature vs x; a "std" entry draws a +/- std band, phi4_n one line per species
        plot_xdependence(
            plot_path,
            plot_dict["eval_x"],
            plot_dict["xdependence"],
            clock_label=plot_dict["clock_label"],
            log_clock=plot_dict["log_clock"],
            hlines={"n_over_n_eq": 1.0, "n_over_n_start": 1.0, "e_over_e_start": 1.0},
        )
