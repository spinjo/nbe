"""DRAKE's sub-threshold ('forbidden') scalar DM with early kinetic decoupling, the TH model
(arXiv:2103.01944 Sec. 5.3, Fig. 7): Omega_c h^2 / (Omega_c h^2)_nBE against r_phi = m_phi2/m_phi1
for the full Boltzmann equation (fit f), full elastic term. DRAKE (orange, dash-dotted, triangles at
its markers) against NBE_f (blue): the conditional march over r (solid) and one unconditional run
per marker (dashed, open circles). Lower panel: (DRAKE - uncond) / uncond and (cond - uncond) /
uncond at the markers.
Reads subthreshold/{cond,direct}.npz and subthreshold/reference_fig7.csv, writes subthreshold.pdf.
"""

import csv
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator
from style import LEGEND, save, use_house_style

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "subthreshold")
OMEGA_TARGET = 0.12  # (Omega h^2)_nBE, DRAKE's denominator
OMEGA_PER_Y = 2.7633e10  # Omega h^2 / Y at m1 = 100 GeV, DRAKE's constants

FONTSIZE = 16
FIGSIZE = (5.6, 3.92)
MARGINS = dict(left=0.195, right=0.965, top=0.965, bottom=0.165)
HEIGHTS = (3, 1)
YLABEL_X = -0.15
LW = 1.9
REF_LW = 1.2
DOT = dict(marker="o", ms=4.0, mfc="white", mew=1.0)
TRIANGLE = dict(marker="^", ls="none", ms=5.0, mfc="white", mew=1.0)
DASH = (0, (4, 2))
DASHDOT = (0, (5, 2, 1, 2))
C = "#1f77b4"  # NBE
C_DRAKE = "#ff7f0e"
R_LIM = (0.89, 1.21)
RATIO_LIM = (0.75, 5.0)
DELTA_LIM = (-0.04, 0.04)
DELTA_TICKS = (-0.02, 0.0, 0.02)

use_house_style(FONTSIZE)


def _fig7():
    """(r, ratio) of DRAKE's fBE curve with C_el, vector-extracted from Fig. 7."""
    with open(os.path.join(DATA, "reference_fig7.csv")) as f:
        rows = [row for row in csv.DictReader(line for line in f if not line.startswith("#"))]
    rows = sorted(
        (float(row["r"]), float(row["ratio"])) for row in rows if row["curve"] == "fBE_Cel"
    )
    return np.array(rows).T


def page_fig7():
    rd, vd = _fig7()
    with np.load(os.path.join(DATA, "cond.npz")) as d:
        r, ratio = d["r"], d["Y"] * OMEGA_PER_Y / OMEGA_TARGET
    with np.load(os.path.join(DATA, "direct.npz")) as d:
        r_mark, dots = d["r"], d["Y"] * OMEGA_PER_Y / OMEGA_TARGET

    fig, (ax, axr) = plt.subplots(
        2, 1, figsize=FIGSIZE, sharex=True, height_ratios=HEIGHTS, gridspec_kw={"hspace": 0.0}
    )
    sel = (rd >= R_LIM[0]) & (rd <= R_LIM[1])
    ax.axhline(1.0, color="k", ls=":", lw=REF_LW, zorder=1)
    ax.plot(rd[sel], vd[sel], color=C_DRAKE, ls=DASHDOT, lw=REF_LW, zorder=2)
    ax.plot(r_mark, np.interp(r_mark, rd, vd), color=C_DRAKE, zorder=3, **TRIANGLE)
    ax.plot(r, ratio, color=C, lw=LW, zorder=4)
    ax.plot(r_mark, dots, color=C, ls=DASH, lw=REF_LW, zorder=5, **DOT)
    axr.axhline(0.0, color=C, ls=DASH, lw=REF_LW, zorder=2)
    axr.plot(r_mark, np.interp(r_mark, r, ratio) / dots - 1, color=C, lw=LW, zorder=4)
    axr.plot(r_mark, np.interp(r_mark, rd, vd) / dots - 1, color=C_DRAKE, zorder=3, **TRIANGLE)
    styles = [
        Line2D([], [], color=C_DRAKE, lw=REF_LW, label="DRAKE", **(TRIANGLE | dict(ls=DASHDOT))),
        Line2D([], [], color=C, lw=REF_LW, ls=DASH, label=r"NBE$_f$ (Unconditional)", **DOT),
        Line2D([], [], color=C, lw=LW, label=r"NBE$_f$ (Conditional)"),
    ]
    ax.legend(handles=styles, loc="lower right", **LEGEND)
    ax.set_ylim(*RATIO_LIM)
    ax.yaxis.set_major_locator(FixedLocator([1, 2, 3, 4, 5]))
    ax.set_ylabel(r"$(\Omega_c h^2)/(\Omega_c h^2)_{\mathrm{fit}\,\mu}$")
    axr.set_ylim(*DELTA_LIM)
    axr.yaxis.set_major_locator(FixedLocator(DELTA_TICKS))
    axr.set_ylabel(r"$\delta_\mathrm{rel}$")
    for a in (ax, axr):
        a.yaxis.set_label_coords(YLABEL_X, 0.5)
    axr.set_xlim(*R_LIM)
    axr.xaxis.set_major_locator(FixedLocator([0.9, 1.0, 1.1, 1.2]))
    axr.set_xlabel(r"$r_\phi = m_{\phi_2}/m_{\phi_1}$")
    return fig


def main():
    with PdfPages(os.path.join(HERE, "subthreshold.pdf"), metadata={"CreationDate": None}) as pdf:
        save(page_fig7(), pdf, MARGINS)


if __name__ == "__main__":
    main()
