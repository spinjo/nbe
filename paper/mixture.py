"""Gamma mixture with M = 10 components fitted to the massless Bose-Einstein distribution: h = y^2 f
with its weighted components and the relative error. Reads mixture/, writes mixture.pdf.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from style import save, use_house_style

HERE = os.path.dirname(os.path.abspath(__file__))
COLOR = "#0B4F8A"
LW = 1.9
COMPONENT_LW = 0.8
XLIM = (0.0, 12.0)
TOP_YLIM = (0.0, 0.7)
DEV_YLIM = (1e-9, 1e-3)
DEV_YREF = (1e-4, 1e-6, 1e-8)
YLABEL_X = -0.18
YLABEL_Y = 0.56
YLABEL_Y_DEV = 0.42

FONTSIZE = 16
FIGSIZE = (5.6, 3.92)
MARGINS = dict(left=0.215, right=0.965, top=0.919, bottom=0.194)
use_house_style(FONTSIZE)


def plot(mix, path):
    y = mix["y"]
    fig, (ax, ax_dev) = plt.subplots(
        2,
        1,
        figsize=FIGSIZE,
        sharex=True,
        height_ratios=[3, 1],
        gridspec_kw={"hspace": 0.0},
    )
    for h in mix["h_components"]:
        ax.plot(y, h, color=COLOR, lw=COMPONENT_LW, zorder=2)
    ax.plot(y, mix["h"], color=COLOR, lw=LW, zorder=3)
    ax_dev.plot(y, np.abs(mix["h"] / mix["h_target"] - 1.0), color=COLOR, lw=LW)
    ax.set_xlim(*XLIM)
    ax.set_ylim(*TOP_YLIM)
    ax.set_ylabel(r"$h(y) = y^2 f(y)$")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="lower"))
    ax.text(
        0.96,
        0.95,
        rf"Boson, $m = 0$, $M = {len(mix['h_components'])}$",
        transform=ax.transAxes,
        ha="right",
        va="top",
    )

    ax_dev.set_yscale("log")
    ax_dev.set_ylim(*DEV_YLIM)
    ax_dev.set_xlabel(r"$y$")
    ax_dev.set_ylabel(r"$|h / h_\mathrm{target} - 1|$")
    ax_dev.set_yticks(DEV_YREF)
    ax_dev.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    for yv in DEV_YREF:
        ax_dev.axhline(yv, color="k", ls="--", lw=0.5, zorder=0)
    ax.yaxis.set_label_coords(YLABEL_X, YLABEL_Y)
    ax_dev.yaxis.set_label_coords(YLABEL_X, YLABEL_Y_DEV)
    save(fig, path, MARGINS)


def main():
    mix = np.load(os.path.join(HERE, "mixture", "mixture.npz"))
    plot(mix, os.path.join(HERE, "mixture.pdf"))


if __name__ == "__main__":
    main()
