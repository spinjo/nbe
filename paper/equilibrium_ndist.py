"""Equilibrium fits with M = n_dist mixture components against Bose-Einstein / Fermi-Dirac, one page
per case. Reads equilibrium_ndist/, writes equilibrium_ndist.pdf.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from style import save, use_house_style  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = (
    ("boson_m0", r"boson, $m/T = 0$"),
    ("boson_m1", r"boson, $m/T = 1$"),
    ("fermion_m0", r"fermion, $m/T = 0$"),
    ("fermion_m1", r"fermion, $m/T = 1$"),
)
N_DIST = (3, 5, 10, 50)
CMAP = "Blues"
CMAP_RANGE = (0.42, 0.95)
XLIM = (0.0, 12.0)
TOP_YLIM = (0.0, 0.7)
DEV_YLIM = (1e-11, 1e-1)
DEV_YREF = (1e-2, 1e-4, 1e-6, 1e-8, 1e-10)
DEV_YLABELED = (1e-2, 1e-6, 1e-10)
XLABEL = r"$y$"
YLABEL_X = -0.18
YLABEL_Y = 0.56
YLABEL_Y_DEV = 0.42
LEGEND_PAD = 0.6
LW = 1.9
TARGET_STYLE = dict(color="k", lw=0.9, ls="--", zorder=4)

# equilibrium.py's page 1 geometry
FONTSIZE = 16
FIGSIZE = (5.6, 3.92)
MARGINS = dict(left=0.215, right=0.965, top=0.919, bottom=0.194)
use_house_style(FONTSIZE)


def _colors(n):
    lo, hi = CMAP_RANGE
    return [plt.get_cmap(CMAP)(lo + (hi - lo) * i / max(n - 1, 1)) for i in range(n)]


def load_case(npz_dir, name, label):
    fits = []
    for n in N_DIST:
        mix = np.load(os.path.join(npz_dir, f"{name}.n{n}.mixture.npz"))
        fits.append(
            dict(
                n_dist=n,
                y=mix["y"],
                g=mix["g_learned"],
                g_target=mix["g_true"],
            )
        )
    return dict(name=name, label=label, fits=fits)


def plot_case(case, file):
    fig, (ax, ax_dev) = plt.subplots(
        2,
        1,
        figsize=FIGSIZE,
        sharex=True,
        height_ratios=[3, 1],
        gridspec_kw={"hspace": 0.0},
    )
    ref = case["fits"][0]
    ax.plot(ref["y"], ref["g_target"], label=case["label"], **TARGET_STYLE)
    for f, color in zip(case["fits"], _colors(len(case["fits"])), strict=True):
        ax.plot(f["y"], f["g"], color=color, lw=LW, label=rf"NBE $M = {f['n_dist']}$", zorder=3)
        ax_dev.plot(f["y"], np.abs(f["g"] / f["g_target"] - 1.0), color=color, lw=LW)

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
    ax_dev.set_yticks(
        DEV_YREF,
        labels=[rf"$10^{{{round(np.log10(v))}}}$" if v in DEV_YLABELED else "" for v in DEV_YREF],
    )
    ax_dev.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    for yv in DEV_YREF:
        ax_dev.axhline(yv, color="k", ls="--", lw=0.5, zorder=0)
    ax.yaxis.set_label_coords(YLABEL_X, YLABEL_Y)
    ax_dev.yaxis.set_label_coords(YLABEL_X, YLABEL_Y_DEV)

    save(fig, file, MARGINS)


def main():
    npz_dir = os.path.join(HERE, "equilibrium_ndist")
    with PdfPages(os.path.join(HERE, "equilibrium_ndist.pdf")) as file:
        for spec in CASES:
            plot_case(load_case(npz_dir, *spec), file)


if __name__ == "__main__":
    main()
