"""Noble gas plots: stepping.pdf, and noble_gas.npz for paper/noble_gas.py."""

import numpy as np

from experiments.plots import plot_common


def train_plotter(cfg, plot_path, plot_dict):
    plot_common(cfg, plot_path, plot_dict)
    np.savez_compressed(f"{plot_path}/noble_gas.npz", **plot_dict["curves"])


def eval_plotter(cfg, plot_path, plot_dict):
    pass
