"""Template run plots: the common pages, Y(x), and the distribution function at the saved steps."""

from experiments.plots import F_LABELS, P_LABELS, plot_common, plot_setpoints
from experiments.telemetry_plots import Pages


def _yield_page(file, plot_dict):
    import matplotlib.pyplot as plt

    refs = {"clock_label": plot_dict["clock_label"], "log_clock": plot_dict["log_clock"]}
    pg = Pages(plot_dict["telemetry"], file, plt, refs)
    curves = plot_dict["curves"]

    def draw(ax):
        if not curves["Y"]:
            return False
        ax.plot(curves["x"], curves["Y"], lw=1.2)
        ax.set_yscale("log")
        ax.set_ylabel(r"$Y$")
        return True

    pg.page("Outcome", "yield Y = n/s (committed steps)", draw, xlabel=r"$x = m_\chi/T$")


def train_plotter(cfg, plot_path, plot_dict):
    plot_common(cfg, plot_path, plot_dict, extra_pages=_yield_page)
    plot_setpoints(
        plot_path,
        plot_dict["setpoints"],
        [("distribution", "f", F_LABELS, False), ("density", "prob", P_LABELS, True)],
    )
