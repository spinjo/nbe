"""Massless Bose-Einstein against its geometric series truncated at M = n_dist mixture components
gamma(eps|2, k), k <= M; analytic. Writes boson_ndist.pdf.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from style import save, use_house_style  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
N_DIST = (3, 5, 10, 50)
CMAP = "Blues"
CMAP_RANGE = (0.42, 0.95)
TRUTH_STYLE = dict(color="k", lw=0.9, ls="--", zorder=4)
XLIM = (0.0, 12.0)
TOP_YLIM = (0.0, 0.7)
DEV_YLIM = (1e-11, 1e-1)
DEV_YREF = (1e-2, 1e-4, 1e-6, 1e-8, 1e-10)
DEV_YLABELED = (1e-2, 1e-6, 1e-10)
N_Y = 4001
XLABEL = r"$y$"
YLABEL_X = -0.18
YLABEL_Y = 0.56
YLABEL_Y_DEV = 0.42
LEGEND_PAD = 0.6
LW = 1.9

# equilibrium.py's page 1 geometry
FONTSIZE = 16
FIGSIZE = (5.6, 3.92)
MARGINS = dict(left=0.215, right=0.965, top=0.919, bottom=0.194)
use_house_style(FONTSIZE)


def _colors(n):
    lo, hi = CMAP_RANGE
    return [plt.get_cmap(CMAP)(lo + (hi - lo) * i / max(n - 1, 1)) for i in range(n)]


def g_exact(y):
    return y**2 / np.expm1(y)


def g_series(y, n_dist):
    """y^2 * sum_{k=1}^{n_dist} e^{-k y}; term k is the gamma(eps|2, k) component."""
    k = np.arange(1, n_dist + 1)[:, None]
    return y**2 * np.exp(-k * y).sum(axis=0)


def deviation(y, n_dist):
    """|g_M / g - 1| = e^{-M y}, in closed form to resolve it below 1e-16."""
    return np.exp(-n_dist * y)


def plot(y, path):
    fig, (ax, ax_dev) = plt.subplots(
        2,
        1,
        figsize=FIGSIZE,
        sharex=True,
        height_ratios=[3, 1],
        gridspec_kw={"hspace": 0.0},
    )
    ax.plot(y, g_exact(y), label=r"boson, $m/T = 0$", **TRUTH_STYLE)
    for m, color in zip(N_DIST, _colors(len(N_DIST)), strict=True):
        ax.plot(y, g_series(y, m), color=color, lw=LW, label=rf"$M = {m}$", zorder=3)
        ax_dev.plot(y, deviation(y, m), color=color, lw=LW)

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
    ax_dev.set_ylabel(r"$|g_M / g - 1|$")
    ax_dev.set_yticks(
        DEV_YREF,
        labels=[rf"$10^{{{round(np.log10(v))}}}$" if v in DEV_YLABELED else "" for v in DEV_YREF],
    )
    ax_dev.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    for yv in DEV_YREF:
        ax_dev.axhline(yv, color="k", ls="--", lw=0.5, zorder=0)
    ax.yaxis.set_label_coords(YLABEL_X, YLABEL_Y)
    ax_dev.yaxis.set_label_coords(YLABEL_X, YLABEL_Y_DEV)

    save(fig, path, MARGINS)


def main():
    y = np.linspace(XLIM[0], XLIM[1], N_Y)[1:]
    plot(y, os.path.join(HERE, "boson_ndist.pdf"))


if __name__ == "__main__":
    main()
