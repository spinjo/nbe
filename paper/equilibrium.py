"""Equilibrium fits: NBE g = y^2 f against Bose-Einstein / Fermi-Dirac (page 1), and the fit error
over iterations for natural gradient vs Adam (page 2) and for a long Adam run (page 3), geometric
mean and +-1 sigma band over seeds. Reads equilibrium/, writes equilibrium.pdf.
"""

import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.ticker import LogLocator, MaxNLocator  # noqa: E402
from style import save, use_house_style  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = (
    ("boson_m0", r"boson, $m/T = 0$", "#6BAFD6"),
    ("boson_m1", r"boson, $m/T = 1$", "#0B4F8A"),
    ("fermion_m0", r"fermion, $m/T = 0$", "#E8820C"),
    ("fermion_m1", r"fermion, $m/T = 1$", "#7F2704"),
)
SEEDS_DIR = "seeds"
LONG_SEEDS_DIR = "seeds_long"
XLIM = (0.0, 12.0)
TOP_YLIM = (0.0, 0.7)
DEV_YLIM = (1e-9, 1e-3)
DEV_YREF = (1e-4, 1e-6, 1e-8)
MAE_YLIM = (1e-8, 1e1)
ITER_REF = 100
ITER_LONG = 10000
ADAM_STYLE = dict(ls="--")
LOSS_CASES = ("boson_m0", "fermion_m0")
BAND_ALPHA = 0.18
XLABEL = r"$y$"
YLABEL_X = -0.18
YLABEL_Y = 0.56
YLABEL_Y_DEV = 0.42
LEGEND_PAD = 0.6
LW = 1.9

FONTSIZE = 16
FIGSIZE = (5.6, 3.92)
MARGINS = dict(left=0.215, right=0.965, top=0.919, bottom=0.194)
use_house_style(FONTSIZE)


def load_case(npz_dir, name, label, color):
    mix = np.load(os.path.join(npz_dir, f"{name}.mixture.npz"))
    return dict(
        name=name,
        label=label,
        color=color,
        y=mix["y"],
        g=mix["g_learned"],
        g_target=mix["g_true"],
    )


def load_all(npz_dir):
    return [load_case(npz_dir, name, label, color) for name, label, color in CASES]


def _load_runs(npz_dir, subdir, pattern):
    """Validation MAE per iteration of every seed matching pattern."""
    runs = []
    for path in sorted(glob.glob(os.path.join(npz_dir, subdir, pattern))):
        tel = np.load(path)
        runs.append(
            dict(step=tel["aux/pretrain_val_step"].astype(int), mae=tel["aux/pretrain_val_mae"])
        )
    return runs


def load_seeds(npz_dir, name):
    return {
        key: _load_runs(npz_dir, SEEDS_DIR, f"{name}.s*.{suffix}.npz")
        for key, suffix in (("natgrad", "telemetry"), ("adam", "adam_telemetry"))
    }


def load_long_seeds(npz_dir, name):
    return _load_runs(npz_dir, LONG_SEEDS_DIR, f"{name}.s*.adam_telemetry.npz")


def band(runs):
    """Geometric mean over seeds with a +-1 sigma band, both in log space."""
    log = np.log(np.stack([r["mae"] for r in runs]))
    mu, sigma = log.mean(axis=0), log.std(axis=0, ddof=1)
    return runs[0]["step"], np.exp(mu), np.exp(mu - sigma), np.exp(mu + sigma)


def plot_distribution(cases, file):
    fig, (ax, ax_dev) = plt.subplots(
        2,
        1,
        figsize=FIGSIZE,
        sharex=True,
        height_ratios=[3, 1],
        gridspec_kw={"hspace": 0.0},
    )
    for case in cases:
        ax.plot(case["y"], case["g"], color=case["color"], lw=LW, label=case["label"], zorder=3)
        ax_dev.plot(
            case["y"], np.abs(case["g"] / case["g_target"] - 1.0), color=case["color"], lw=LW
        )

    ax.set_xlim(*XLIM)
    ax.set_ylim(*TOP_YLIM)
    ax.set_ylabel(r"$g(y) = y^2 f(y)$")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="lower"))
    ax.legend(
        loc="upper right",
        frameon=False,
        handlelength=0.9,
        handletextpad=0.4,
        labelspacing=0.25,
        borderpad=0.2,
        borderaxespad=LEGEND_PAD,
    )

    ax_dev.set_yscale("log")
    ax_dev.set_ylim(*DEV_YLIM)
    ax_dev.set_xlabel(XLABEL)
    ax_dev.set_ylabel(r"$|g / g_\mathrm{target} - 1|$")
    ax_dev.set_yticks(DEV_YREF)
    ax_dev.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    for yv in DEV_YREF:
        ax_dev.axhline(yv, color="k", ls="--", lw=0.5, zorder=0)
    ax.yaxis.set_label_coords(YLABEL_X, YLABEL_Y)
    ax_dev.yaxis.set_label_coords(YLABEL_X, YLABEL_Y_DEV)

    save(fig, file, MARGINS)


def plot_loss(cases, seeds, file):
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for case in [c for c in cases if c["name"] in LOSS_CASES]:
        for key, style in (("adam", ADAM_STYLE), ("natgrad", {})):
            step, mean, lo, hi = band(seeds[case["name"]][key])
            window = step <= ITER_REF
            ax.fill_between(
                step[window],
                lo[window],
                hi[window],
                color=case["color"],
                alpha=BAND_ALPHA,
                lw=0,
                zorder=1,
            )
            ax.plot(step[window], mean[window], color=case["color"], lw=LW, zorder=3, **style)
    for label, style in (("Adam", ADAM_STYLE), ("natural gradient", {})):
        ax.plot([], [], color="0.35", lw=LW, label=label, **style)
    ax.set_yscale("log")
    ax.set_xlim(0, ITER_REF)
    ax.set_ylim(*MAE_YLIM)
    ax.set_xlabel("iteration")
    ax.set_ylabel(r"$|g - g_\mathrm{target}|$")
    ax.yaxis.set_label_coords(YLABEL_X, 0.5)
    ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=8))
    ax.legend(
        loc="upper right",
        frameon=False,
        handlelength=1.6,
        handletextpad=0.4,
        labelspacing=0.25,
        borderpad=0.2,
        borderaxespad=LEGEND_PAD,
    )
    save(fig, file, MARGINS)


def plot_loss_long(cases, long_seeds, file):
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for case in [c for c in cases if c["name"] in LOSS_CASES]:
        step, mean, lo, hi = band(long_seeds[case["name"]])
        window = step <= ITER_LONG
        ax.fill_between(
            step[window],
            lo[window],
            hi[window],
            color=case["color"],
            alpha=BAND_ALPHA,
            lw=0,
            zorder=1,
        )
        ax.plot(
            step[window],
            mean[window],
            color=case["color"],
            lw=LW,
            zorder=3,
            label=case["label"],
            **ADAM_STYLE,
        )
    ax.set_yscale("log")
    ax.set_xlim(0, ITER_LONG)
    ax.set_ylim(*MAE_YLIM)
    ax.set_xlabel("iteration")
    ax.set_ylabel(r"$|g - g_\mathrm{target}|$")
    ax.yaxis.set_label_coords(YLABEL_X, 0.5)
    ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=8))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=2, integer=True))
    ax.get_xticklabels()[-1].set_horizontalalignment("right")
    ax.text(0.04, 0.95, "Adam", transform=ax.transAxes, ha="left", va="top")
    ax.legend(
        loc="upper right",
        frameon=False,
        handlelength=1.6,
        handletextpad=0.4,
        labelspacing=0.25,
        borderpad=0.2,
        borderaxespad=LEGEND_PAD,
    )
    save(fig, file, MARGINS)


def main():
    npz_dir = os.path.join(HERE, "equilibrium")
    cases = load_all(npz_dir)
    seeds = {name: load_seeds(npz_dir, name) for name in LOSS_CASES}
    long_seeds = {name: load_long_seeds(npz_dir, name) for name in LOSS_CASES}
    with PdfPages(os.path.join(HERE, "equilibrium.pdf")) as file:
        plot_distribution(cases, file)
        plot_loss(cases, seeds, file)
        plot_loss_long(cases, long_seeds, file)


if __name__ == "__main__":
    main()
