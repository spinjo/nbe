"""Co-SIMP run plots: the common training pages plus Y(z) and T_chi/T(z)."""

from experiments.plots import F_LABELS, P_LABELS, plot_common, plot_setpoints
from experiments.telemetry_plots import Pages


def _yield_pages(file, plot_dict):
    import matplotlib.pyplot as plt

    refs = {"clock_label": plot_dict["clock_label"], "log_clock": plot_dict["log_clock"]}
    pg = Pages(plot_dict["telemetry"], file, plt, refs)
    c = plot_dict["curves"]

    def draw(key, ylabel, logy):
        def fn(ax):
            if not c[key]:
                return False
            ax.plot(c["z"], c[key], lw=1.2)
            if logy:
                ax.set_yscale("log")
            ax.set_ylabel(ylabel)
            return True

        return fn

    z_label = r"$z = M/T$"
    pg.page("Outcome", "yield Y = n/s (committed steps)", draw("Y", r"$Y$", True), xlabel=z_label)
    pg.page(
        "Outcome",
        "kinetic temperature P/n over T",
        draw("T_chi", r"$T_\chi/T$", False),
        xlabel=z_label,
    )


def train_plotter(cfg, plot_path, plot_dict):
    plot_common(cfg, plot_path, plot_dict, extra_pages=_yield_pages)
    plot_setpoints(
        plot_path,
        plot_dict["setpoints"],
        [("distribution", "f", F_LABELS, False), ("density", "prob", P_LABELS, True)],
    )
