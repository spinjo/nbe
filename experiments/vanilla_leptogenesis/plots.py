"""Leptogenesis run plots: the common pretraining/stepping pages and the f_N setpoints."""

from experiments.plots import F_LABELS, P_LABELS, plot_common, plot_setpoints


def train_plotter(cfg, plot_path, plot_dict):
    plot_common(cfg, plot_path, plot_dict)
    plot_setpoints(
        plot_path,
        plot_dict["setpoints"],
        [
            ("distribution", "f", F_LABELS, False),
            ("density", "prob", P_LABELS, True),
        ],
    )
