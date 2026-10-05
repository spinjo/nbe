"""phi4 freeze-out plots: x = exp(logx) is the freeze-out clock, z = y/T_0."""

import numpy as np

from experiments.plots import F_LABELS, P_LABELS, plot_common, plot_setpoints, plot_xdependence
from experiments.telemetry_plots import Pages


def _conserves_species_number(cfg):
    # "all" moves number between species, so only the summed n is conserved
    return not ("processes" in cfg.model and cfg.model.processes == "all")


def _relic_pages(cfg):
    """stepping.pdf's relic pages: phi4_1 records n_over_neq, phi4_n the per-species curves."""
    unit = 1.0 if _conserves_species_number(cfg) else None

    def pages(file, plot_dict):
        import matplotlib.pyplot as plt

        refs = {"clock_label": plot_dict["clock_label"], "log_clock": plot_dict["log_clock"]}
        pg = Pages(plot_dict["telemetry"], file, plt, refs)
        pg.page(
            "Outcome",
            "number density relative to equilibrium (the freeze-out relic)",
            pg.scalar("n_over_neq", ylabel=r"$n/n_{eq}$", scale="log", hlines=(1.0,)),
        )
        pg.page(
            "Outcome",
            "per-species number density relative to its initial value",
            pg.species("n_over_n0_species", ylabel=r"$n/n_0$", hlines=(unit,)),
        )
        pg.page(
            "Outcome",
            "per-species number density relative to equilibrium (per-species relic)",
            pg.species("n_over_neq_species", ylabel=r"$n/n_{eq}$", scale="log", hlines=(1.0,)),
        )

    return pages


def train_plotter(cfg, plot_path, plot_dict):
    plot_common(cfg, plot_path, plot_dict, extra_pages=_relic_pages(cfg))
    if plot_dict.get("boundary"):
        # the data sibling of mixture.pdf; paper/equilibrium.py reads it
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
        mixture=not plot_dict["multi"],
    )


def eval_plotter(cfg, plot_path, plot_dict):
    if plot_dict["eval_x"]:
        hlines = {"n_over_n_eq": 1.0, "e_over_e_start": 1.0}
        if _conserves_species_number(cfg):
            hlines["n_over_n_start"] = 1.0
        plot_xdependence(
            plot_path,
            plot_dict["eval_x"],
            plot_dict["xdependence"],
            clock_label=plot_dict["clock_label"],
            log_clock=plot_dict["log_clock"],
            hlines=hlines,
        )
