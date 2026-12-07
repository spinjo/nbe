"""Leptogenesis run plots: the common pretraining/stepping pages and the f_N setpoints."""

from experiments.plots import F_LABELS, P_LABELS, plot_common, plot_setpoints, plot_xdependence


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
