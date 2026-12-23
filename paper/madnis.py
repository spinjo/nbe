"""MadNIS gain on the collision step term along one march per experiment that uses MadNIS, one page
each: the effective sample gain G, plain vs flow sampling on the same f. Reads madnis/<name>.npz
(from madnis/eval_gpu.py), writes madnis.pdf with one page per entry of PAGES, in that order.

Both arms draw the march's N samples on the same f, test momenta and conditions, plain without the
flows. G = sigma_plain^2 / sigma_flow^2 with sigma^2 the squared relative MC error of the step term
summed over the species, each arm's N split over the processes as the march's allocator converges
to, N_p ~ sigma_p. The variances are summed over the repeats of a step; each evaluated step is its
own point. Plain NBE is G = 1.
Pages end at X_MAX. Coscattering: above it psi1 has decoupled (collision rate below ~0.1 H) and
plain sampling misses the part of momentum space that still contributes, so sigma_plain and with it
G are too low. Reheating: above it lies < 0.1 % of the march's collision term, carried by a few
rows, and G is noise.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter
from style import save, use_house_style

HERE = os.path.dirname(os.path.abspath(__file__))

X_E = r"$x_e = m_e/T$"
X_PSI = r"$x_{\psi_1} = m_{\psi_1}/T$"
# npz: (label, x label); reheating: T differs between the T_RH rows; a T = 1 at the start (20 MeV)
PAGES = {
    "neff_precision": (r"SM $N_\text{eff}$", X_E),
    "coscattering_simplified_f": ("Coscattering, simplified", X_PSI),
    "coscattering_f": ("Coscattering, full", X_PSI),
    "thermalisation_2to3_cond": ("Scalar thermalisation", r"$t$"),
    "neff_reheating_cond": ("Reheating", r"$x = a\,m_e$"),
    "coscattering_cond_f": ("Coscattering, conditional", X_PSI),
}
X_MAX = {  # in the page's x
    "coscattering_simplified_f": 150.0,
    "coscattering_f": 150.0,
    "neff_reheating_cond": 200.0,
    "coscattering_cond_f": 150.0,
}
PLAIN = dict(color="#8CC5E3", label="NBE")  # thermalisation_madnis.py's colours
FLOW = dict(color="#0B4F8A", label="NBE+NIS")
LW = 1.6
LW_GRID = 0.8
LIM = (0.5, 1e5)  # every page; the legend rows sit in the top two decades, above the curves
TICKS = 10.0 ** np.arange(6)

# thermalisation_madnis.py's page width and margins in inches, 70 % of its height
YLABEL_X = -0.18
FONTSIZE = 16
FIGSIZE = (5.6, 2.74)
MARGINS = dict(left=0.215, right=0.965, top=0.955, bottom=0.277)
use_house_style(FONTSIZE)


def load(name):
    d = np.load(os.path.join(HERE, "madnis", f"{name}.npz"))
    keep = d["x"] <= X_MAX.get(name, np.inf)
    return {k: d[k][keep] for k in ("x", "var_proc", "scale")}


def gain(d):
    """G per evaluated step."""
    var = np.nansum(np.sqrt(d["var_proc"]), -1) ** 2  # N times the variance at N_p ~ sigma_p
    sigma2 = (var.sum(2) / d["scale"][:, :1].sum(2) ** 2).sum(-1)  # (step, arm)
    return sigma2[:, 0] / sigma2[:, 1]


def page(pdf, d, label, xlabel):
    x = d["x"]
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.axhline(1.0, lw=LW, color=PLAIN["color"])
    ax.plot(x, gain(d), lw=LW, color=FLOW["color"])
    ax.set(yscale="log", ylim=LIM, yticks=TICKS, ylabel=r"$G$")
    ax.yaxis.set_label_coords(YLABEL_X, 0.5)
    for tick in TICKS:  # decade lines
        ax.axhline(tick, lw=LW_GRID, color="k", alpha=0.2, zorder=0)
    ax.text(0.98, 0.965, label, transform=ax.transAxes, ha="right", va="top")
    ax.legend(
        handles=[Line2D([], [], lw=LW, **arm) for arm in (PLAIN, FLOW)],
        loc="upper left",
        frameon=False,
        handlelength=1.2,
        handletextpad=0.4,
        labelspacing=0.55,
        borderpad=0.0,
        borderaxespad=0.3,
    )
    ax.set_xlim(x[0], x[-1])
    if xlabel == r"$t$":
        ax.set_xticks(np.linspace(x[0], x[-1], 5))
        ax.get_xticklabels()[-1].set_horizontalalignment("right")
    else:
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(NullFormatter())  # else a short axis labels them
    ax.set_xlabel(xlabel)
    save(fig, pdf, MARGINS)


def main():
    with PdfPages(os.path.join(HERE, "madnis.pdf"), metadata={"CreationDate": None}) as pdf:
        for name, labels in PAGES.items():
            page(pdf, load(name), *labels)


if __name__ == "__main__":
    main()
