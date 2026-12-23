"""Delta N_eff of a freeze-in ALP against its coupling (arXiv:2602.11100 Fig. 6). p1: against f_a,
lepton channels; p2: against g_agamma, Primakoff at five T_0. NBE_f: one conditional run per curve
read off its saved state every 0.025 decade (neff_alp/eval.py); dashed: 2602's code rerun
with its two bugs fixed, markers at its solve couplings; delta_rel of it below. Reads neff_alp/,
writes neff_alp.pdf.
"""

import math
import os

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from style import LEGEND, grid, save, use_house_style

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "neff_alp")
LEPTONS = ("e", "mu", "tau")
T_IN = ("0.1", "1", "10", "100", "1000")

# page geometry, fonts and legend layout of paper/equilibrium.py
FONTSIZE = 16
FIGSIZE = (5.6, 3.92)
MARGINS = dict(left=0.17, right=0.965, top=0.965, bottom=0.165)
YLABEL_X = -0.13
YLIM = (1e-2, 3.0)  # the frame of 2602 Fig. 6, both pages
GRID = dict(height_ratios=(3, 1), hspace=0)  # every page: main panel, lower panel
FRAME_MARGIN = 1.15  # lower panels: symmetric frame, this factor beyond the largest |value| drawn
TICK_REACH = 0.75  # lower panels: outer ticks within this share of the frame (labels off the seam)
TICK_STEPS = (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8)
P1_FRAME, P1_TICK = 0.01, 0.01  # p1: lower panel fixed at +-1 %, points beyond it leave it
LW = 1.9
MARK = dict(marker="o", ms=3.2, mec="white", mew=0.4)  # 2602's solve couplings, on the dashed
# the curve colours of 2602 Fig. 6 (matplotlib tab10)
LEPTON_COLOUR = {"e": "#1f77b4", "mu": "#ff7f0e", "tau": "#2ca02c"}
TIN_COLOUR = {
    "1000": "#d62728",
    "100": "#9467bd",
    "10": "#e377c2",
    "1": "#bcbd22",
    "0.1": "#17becf",
}
LEPTON_LABEL = {"e": "$e$", "mu": r"$\mu$", "tau": r"$\tau$"}
TIN_LABEL = {"1000": "$10^3$", "100": "100", "10": "10", "1": "1", "0.1": "0.1"}  # GeV
INK = "0.35"

use_house_style(FONTSIZE)  # one size for every label, legends included


def _csv(name):
    with open(os.path.join(DATA, f"reference_{name}.csv")) as f:
        lines = [line for line in f if not line.startswith("#")]
    return np.genfromtxt(lines, delimiter=",", names=True, dtype=None, encoding=None)


def _npz(name):
    """The run's dense coupling rows and Delta N_eff on them."""
    with np.load(os.path.join(DATA, f"{name}.npz")) as d:
        return d["coupling"], d["dneff"]


def _panels():
    """Main panel and the lower panel below it, one log x axis."""
    fig, (ax, axl) = plt.subplots(2, 1, figsize=FIGSIZE, sharex=True, gridspec_kw=GRID)
    ax.set_xscale("log")
    for a in (ax, axl):
        a.yaxis.set_label_coords(YLABEL_X, 0.5)
        grid(a)
    return fig, ax, axl


def _frame(axl, peak, zero_ls, fixed=None):
    """Symmetric linear frame about the zero line, FRAME_MARGIN beyond the largest |value| drawn;
    ticks -t, 0, t with t the largest TICK_STEPS x 10^k up to TICK_REACH of the frame.
    fixed = (frame, t) instead sets both."""
    axl.axhline(0.0, color=INK, lw=0.8, ls=zero_ls)
    if fixed is None:
        lim = FRAME_MARGIN * peak
        e = math.floor(math.log10(TICK_REACH * lim))
        t = max(m * 10**e for m in TICK_STEPS if m * 10**e <= TICK_REACH * lim)
    else:
        lim, t = fixed
    axl.set_ylim(-lim, lim)
    axl.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([-t, 0.0, t]))
    axl.yaxis.set_major_formatter(  # 0, not 0.0
        matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace("-", "−") if v else "0")
    )


def _ref(side, curve, coupling):
    """2602's curve with its code fixed."""
    t = _csv(f"2602_fig6_{side}_fixed")
    sel = t["curve"] == curve
    return 10 ** t[coupling][sel], 10 ** t["log10_delta_neff"][sel]


def _style_legend(ax, loc):
    handles = [
        Line2D([], [], color=INK, lw=1.2, ls="--", label="Barbieri et al.", **MARK),
        Line2D([], [], color=INK, lw=LW, label=r"NBE$_f$"),
    ]
    ax.legend(handles=handles, loc=loc, **LEGEND)


def _draw(ax, axr, c, x, dn, fixed):
    """NBE_f: conditional curve (line); 2602 with its code fixed (dashed, markers at its solve
    couplings, on top). Below, (X - NBE_f) / NBE_f against the line (log-log between its dense rows)
    inside the line's range. Returns the largest |ratio| drawn."""
    fx, fy = fixed
    on = (fx >= x[0]) & (fx <= x[-1])
    line = 10 ** np.interp(np.log10(fx[on]), np.log10(x), np.log10(dn))
    r = fy[on] / line - 1
    for a, v, d in ((ax, fx, fy), (axr, fx[on], r)):
        a.plot(v, d, "--", color=c, lw=1.2, zorder=2)
        a.plot(v, d, ls="none", color=c, zorder=4, **MARK)
    ax.plot(x, dn, color=c, lw=LW, zorder=3)
    return np.abs(r).max()


def _coupling_page(pdf, curves, xlim, xlabel, loc_curves, loc_style, title=None, frame=None):
    """p1, p2: curves = [(colour, label, (x, dn), fixed)], fixed = (fx, fy);
    frame: the lower panel's fixed (frame, tick), None = fitted to the curves."""
    fig, ax, axr = _panels()
    ax.set_yscale("log")
    ax.set_ylim(*YLIM)
    ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.1, 1.0]))  # 1e-2: panel below
    ax.set_ylabel(r"$\Delta N_\text{eff}$")
    peak = 0.0
    for c, label, line, fixed in curves:
        peak = max(peak, _draw(ax, axr, c, *line, fixed))
        ax.plot([], [], color=c, lw=LW, label=label)
    ax.set_xlim(*xlim)
    # p2: the titled list, tucked in its corner
    pad = {} if title is None else dict(borderaxespad=0.2)
    leg = ax.legend(loc=loc_curves, title=title, **(LEGEND | pad))
    ax.add_artist(leg)
    _style_legend(ax, loc_style)
    _frame(axr, peak, zero_ls="-", fixed=frame)  # 0 = the NBE_f line
    axr.set_ylabel(r"$\delta_\mathrm{rel}$")
    axr.set_xlabel(xlabel)
    save(fig, pdf, MARGINS)


def page_leptons(pdf):
    curves = [
        (
            LEPTON_COLOUR[ch],
            LEPTON_LABEL[ch],
            _npz(ch),
            _ref("left", ch, "log10_fa_gev"),
        )
        for ch in LEPTONS
    ]
    xlabel = r"$f_a$ [GeV]"
    _coupling_page(
        pdf, curves, (1e3, 1e8), xlabel, "upper right", "lower left", frame=(P1_FRAME, P1_TICK)
    )


def page_primakoff(pdf):
    curves = [  # 2602's legend order, hot to cold
        (
            TIN_COLOUR[t],
            TIN_LABEL[t],
            _npz(f"photon_t{t}"),
            _ref("right", f"tin_{t}", "log10_g_gev"),
        )
        for t in T_IN[::-1]
    ]
    xlabel = r"$g_{a\gamma}$ [GeV$^{-1}$]"
    _coupling_page(pdf, curves, (1e-10, 1e-6), xlabel, "lower right", "upper left", r"$T_0$ [GeV]")


def main():
    with PdfPages(os.path.join(HERE, "neff_alp.pdf"), metadata={"CreationDate": None}) as pdf:
        page_leptons(pdf)
        page_primakoff(pdf)


if __name__ == "__main__":
    main()
