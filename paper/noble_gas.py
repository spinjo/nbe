"""App. E noble gases, two pages. Page 1: the Ne-Ar isochoric relaxation of Munafo et al. 2014
(Sec. 5.1): species temperatures T_a against t, NBE lines against their BESS and DSMC (Torres)
symbols, and T_method/T_NBE per species below. Page 2: the Ne-Ar-Kr-Xe mixture, NBE alone.
Reads noble_gas/{ne_ar,mixture,reference_munafo2014}.npz, writes noble_gas.pdf.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from scipy.interpolate import PchipInterpolator
from style import STACK_MARGINS, STACK_PAGE, save, use_house_style

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "noble_gas")
OUT = os.path.join(HERE, "noble_gas.pdf")

SHRINK = 0.7  # of STACK_PAGE's height, at STACK_PAGE's absolute vertical margins
PAGE = (STACK_PAGE[0], SHRINK * STACK_PAGE[1])
MARGINS = dict(
    STACK_MARGINS,
    right=0.95,  # room for the last t tick
    top=1 - (1 - STACK_MARGINS["top"]) / SHRINK,
    bottom=STACK_MARGINS["bottom"] / SHRINK,
)
HEIGHTS = (3, 1, 1)
COLOURS = {"Ne": "#2a78d6", "Ar": "#eb6834", "Kr": "#1baf7a", "Xe": "#eda100"}
LW = 1.9
T_SCALE = 1e-9  # s
BASELINES = {"BESS": "^", "DSMC": "o"}  # marker
MARKER = dict(ls="none", ms=3.5, mfc="none", mew=0.8)
R_LIM = (0.991, 1.009)
R_TICKS = (0.995, 1.005)  # the reference line marks 1
R_LABEL = r"$\frac{T}{T_\mathrm{NBE}}$"  # stacked: fits the short ratio panels
YLABEL_X = -0.15
T_INF = dict(color="k", ls="--", lw=1.2, zorder=1)  # beneath lines and markers

use_house_style(legend_fontsize=12)


def baselines(ref, species):
    """{method: (t [s], T [K])} at every DSMC symbol time, BESS interpolated there."""
    t = ref[f"dsmc_t_{species}"]
    bess = np.interp(t, ref[f"bess_t_{species}"], ref[f"bess_T_{species}"])
    return {"BESS": (t, bess), "DSMC": (t, ref[f"dsmc_T_{species}"])}


def legends(ax, species, markers=(), loc="upper right"):
    """Species by colour, left of the methods in black."""
    methods = [plt.Line2D([], [], **T_INF)]
    methods += [plt.Line2D([], [], color="k", marker=BASELINES[b], **MARKER) for b in markers]
    methods += [plt.Line2D([], [], color="k", lw=LW)]
    labels = [r"$T_\infty$", *markers, "NBE"]
    first = ax.legend(methods, labels, frameon=False, loc=loc)
    ax.add_artist(first)
    fig = ax.figure
    fig.subplots_adjust(**MARGINS)  # final layout, so the extent below holds in axes units
    box = first.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transAxes.inverted())
    handles = [plt.Line2D([], [], color=COLOURS[s], lw=LW) for s in species]
    ax.legend(
        handles,
        species,
        frameon=False,
        loc=loc,
        bbox_to_anchor=(box.x0, 1.0 if loc.startswith("upper") else 0.0),
    )


def page_ne_ar(file):
    d = np.load(os.path.join(DATA, "ne_ar.npz"))
    ref = np.load(os.path.join(DATA, "reference_munafo2014.npz"))
    species = [str(s) for s in d["species"]]
    t, T = d["t"], d["T"]

    fig, axes = plt.subplots(
        3, 1, sharex=True, figsize=PAGE, gridspec_kw={"height_ratios": HEIGHTS, "hspace": 0}
    )
    ax_T, ax_r = axes[0], axes[1:]
    for a, (s, ax) in enumerate(zip(species, ax_r, strict=True)):
        colour = COLOURS[s]
        nbe = PchipInterpolator(t, T[a])
        ax_T.plot(t / T_SCALE, T[a], color=colour, lw=LW)
        ax.axhline(1.0, color=colour, lw=LW)
        for method, (tb, Tb) in baselines(ref, s).items():
            style = dict(MARKER, color=colour, marker=BASELINES[method])
            ax_T.plot(tb / T_SCALE, Tb, **style)
            ax.plot(tb / T_SCALE, Tb / nbe(tb), **style)
        ax.text(0.97, 0.93, s, transform=ax.transAxes, ha="right", va="top", fontsize=12)
        ax.set_ylim(*R_LIM)
        ax.set_yticks(R_TICKS)
        ax.set_ylabel(R_LABEL)
        ax.yaxis.set_label_coords(YLABEL_X, 0.5)

    ax_T.axhline(d["T_inf"], **T_INF)
    legends(ax_T, species, BASELINES)
    ax_T.set_ylabel(r"$T\;[\mathrm{K}]$")
    ax_T.yaxis.set_label_coords(YLABEL_X, 0.5)
    ax_r[1].set_xlabel(r"$t\;[\mathrm{ns}]$")
    ax_r[1].set_xlim(0.0, t[-1] / T_SCALE)
    ax_T.set_ylim(280.0, 560.0)  # legend above the lines; 300 clear of the ratio ticks
    save(fig, file, MARGINS)


def page_mixture(file):
    d = np.load(os.path.join(DATA, "mixture.npz"))
    species = [str(s) for s in d["species"]]
    t, T = d["t"] / T_SCALE, d["T"]

    fig, ax = plt.subplots(figsize=PAGE)
    for a, s in enumerate(species):
        ax.plot(t, T[a], color=COLOURS[s], lw=LW)
    ax.axhline(d["T_inf"], **T_INF)
    legends(ax, species, loc="lower right")
    ax.set_ylabel(r"$T\;[\mathrm{K}]$")
    ax.yaxis.set_label_coords(YLABEL_X, 0.5)
    ax.set_xlabel(r"$t\;[\mathrm{ns}]$")
    ax.set_xlim(0.0, t[-1])
    save(fig, file, MARGINS)


def main():
    with PdfPages(OUT, metadata={"CreationDate": None}) as file:
        page_ne_ar(file)
        page_mixture(file)


if __name__ == "__main__":
    main()
