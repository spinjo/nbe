"""MadNIS gain on the neutrino collision integrals along the N_eff march: effective sample gain G,
unweighting efficiency <w>/w_max and the sample gain at fixed walltime G_time, plain vs flow
sampling on the same f. Reads neff_madnis/ (from neff_madnis/eval_gpu.py), writes neff_madnis.pdf.

Both arms draw the march's N samples on the same f and test momenta, plain without the flows.
G = sigma_plain^2 / sigma_flow^2 with sigma the relative Monte Carlo error of the step term, the
variances summed over the repeats and the WINDOW nearest evaluated steps, so plain NBE is G = 1.
<w>/w_max is averaged over the same repeats and steps. G_time = G t_plain / t_flow, t the A30 wall
per solver iteration of the march, pooled over the same steps: t_flow measured, t_plain the same
with the flow training removed and the collision wall scaled by the plain/flow sampling wall,
timed on the A30 at the march's batch (timing.npz).
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from style import save, use_house_style

HERE = os.path.dirname(os.path.abspath(__file__))

ARMS = ("plain", "flow")  # order of the npz's arm axis
SPECIES = ("nu_1", "nu_2", "nu_3")  # of its species axis
SPECIES_LABEL = {"nu_1": r"$\nu_1$", "nu_2": r"$\nu_2$", "nu_3": r"$\nu_3$"}
SPECIES_COLOR = {"nu_1": "#0B4F8A", "nu_2": "#3D996B", "nu_3": "#E8820C"}
ARM_STYLE = {
    "flow": dict(ls="-", label="NBE+MadNIS"),
    "plain": dict(ls=(0, (3.0, 1.5)), label="NBE"),
}
WINDOW = 5
LW_STEP = 1.2
LW_GRID = 0.8
G_LIM = (0.5, 1e4)
G_TIME_LIM = (0.7, 200.0)
EFF_LIM = (3e-3, 3.0)
X_TICKS = (1e-2, 1e0, 1e2)
LW = 1.6

# thermalisation_madnis.py's page, panels, axes box and legend
HEIGHTS = (2.0, 1.0, 1.0)
YLABEL_X = -0.18
LEGEND_PAD = 0.05
FONTSIZE = 16
FIGSIZE = (5.6, 3.92)
MARGINS = dict(left=0.215, right=0.965, top=0.919, bottom=0.194)
use_house_style(FONTSIZE)


def window_sum(a, k):
    """Sum over the k nearest steps, fewer at the ends."""
    c = np.cumsum(np.pad(a, [(1, 0)] + [(0, 0)] * (a.ndim - 1)), axis=0)
    i = np.arange(len(a))
    lo, hi = np.clip(i - k // 2, 0, None), np.clip(i + k // 2 + 1, None, len(a))
    return c[hi] - c[lo]


def gain(d):
    """G per evaluated step and species."""
    var = window_sum((d["sigma"] ** 2).sum(2), WINDOW)  # (step, arm, species)
    return var[:, 0] / var[:, 1]


def wall_ratio(d, timing):
    """t_plain / t_flow per evaluated step."""
    plain, flow = timing["sampling"].sum(0)
    step, coll, train = window_sum(d["wall"], WINDOW).T
    return (step - train - (1 - plain / flow) * coll) / step


def unweighting(d):
    """<w>/w_max per evaluated step, arm and species."""
    eff = d["eff"].mean(2)
    return window_sum(eff, WINDOW) / window_sum(np.ones_like(eff), WINDOW)


def plot(d, timing, path):
    x = d["x"]
    G, eff = gain(d), unweighting(d)
    G_time = G * wall_ratio(d, timing)[:, None]
    fig, (ax_g, ax_eps, ax_time) = plt.subplots(
        3, 1, figsize=FIGSIZE, sharex=True, gridspec_kw=dict(height_ratios=HEIGHTS, hspace=0.0)
    )
    for ax in (ax_g, ax_time):
        ax.axhline(1.0, lw=LW, color="k", ls=ARM_STYLE["plain"]["ls"])
    for j, name in enumerate(SPECIES):
        color = SPECIES_COLOR[name]
        ax_g.plot(x, G[:, j], lw=LW_STEP, color=color, label=SPECIES_LABEL[name])
        ax_time.plot(x, G_time[:, j], lw=LW_STEP, color=color)
        for a, arm in enumerate(ARMS):
            ax_eps.plot(x, eff[:, a, j], lw=LW_STEP, color=color, ls=ARM_STYLE[arm]["ls"])

    ax_g.set_yscale("log")
    ax_g.set_ylim(*G_LIM)
    ax_g.set_yticks([1, 10, 100, 1000, 1e4])
    ax_g.set_ylabel(r"$G$")
    legend = dict(  # opaque, so the decade lines stop at it
        facecolor="white",
        edgecolor="none",
        framealpha=1.0,
        fancybox=False,
        labelspacing=0.05,
        handlelength=1.6,
        handletextpad=0.4,
        borderpad=0.05,
        borderaxespad=LEGEND_PAD,
    )
    handles = [Line2D([], [], lw=LW, color="k", **ARM_STYLE[arm]) for arm in ARMS]
    for leg in (
        ax_g.legend(loc="upper left", **legend | dict(handlelength=1.2)),
        ax_g.legend(handles=handles, loc="upper right", **legend),
    ):
        ax_g.add_artist(leg)
        leg.set_zorder(1.5)  # over the decade lines, under the curves

    ax_eps.set_yscale("log")
    ax_eps.set_ylim(*EFF_LIM)
    ax_eps.set_yticks([1e-2, 1e-1, 1e0])
    ax_eps.set_ylabel(r"$\langle w \rangle / w_\text{max}$")

    ax_time.set_yscale("log")
    ax_time.set_ylim(*G_TIME_LIM)
    ax_time.set_yticks([1, 10, 100])
    ax_time.set_ylabel(r"$G_\text{time}$")
    ax_time.set_xscale("log")
    ax_time.set_xlim(x[0], x[-1])
    ax_time.set_xticks(X_TICKS)
    ax_time.set_xlabel(r"$x$")
    for ax in (ax_g, ax_eps, ax_time):
        ax.yaxis.set_label_coords(YLABEL_X, 0.5)
        for y in ax.get_yticks():  # decade lines
            ax.axhline(y, lw=LW_GRID, color="k", alpha=0.2, zorder=0)
    save(fig, path, MARGINS)


def main():
    d = np.load(os.path.join(HERE, "neff_madnis", "neff_madnis.npz"))
    timing = np.load(os.path.join(HERE, "neff_madnis", "timing.npz"))
    plot(d, timing, os.path.join(HERE, "neff_madnis.pdf"))


if __name__ == "__main__":
    main()
