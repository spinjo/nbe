"""MadNIS gain on the phi phi <-> phi phi phi collision integral along the march: effective sample
gain G, unweighting efficiency <w>/w_max and the sample gain at fixed walltime G_time, plain vs flow
sampling. Reads thermalisation_madnis/ (from thermalisation_madnis/eval_gpu.py), writes
thermalisation_madnis.pdf.

G = (int p^2 sigma_plain / int p^2 sigma_flow)^2 at equal N, sigma^2 = sum_k Var(w_k) over the 2-
and 3-body legs. <w>/w_max treats C2 + C3 as one MC at the equal split, with w_max the largest of
the N draws per grid point, averaged over p with the weight p^2 (A_2 + A_3), A_k = E|w_k|.
G_time = G t_plain / t_flow, t the A30 wall per solver iteration of the march: t_flow measured,
t_plain the same with the flow training removed and the collision wall scaled by the plain/flow
sampling wall at equal N.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from style import save, use_house_style

HERE = os.path.dirname(os.path.abspath(__file__))

ARM_STYLE = (  # order of the npz's arm axis
    dict(color="#8CC5E3", label="NBE"),
    dict(color="#0B4F8A", label="NBE+MadNIS"),
)
LW_STEP = 1.2
LW_GRID = 0.8
G_LIM = (0.7, 400.0)
G_TIME_LIM = (0.7, 100.0)
HEIGHTS = (2.0, 1.0, 1.0)
LW = 1.6

# set beside equilibrium.py's pages, so the same page, axes box and legend
YLABEL_X = -0.18
LEGEND_PAD = 0.15
FONTSIZE = 16
FIGSIZE = (5.6, 3.92)
MARGINS = dict(left=0.215, right=0.965, top=0.919, bottom=0.194)
use_house_style(FONTSIZE)


def gain(d):
    """G per step (T,)."""
    return (d["sigma"][:, 0] / d["sigma"][:, 1]) ** 2


def wall_ratio(d):
    """t_plain / t_flow per step (T,), nan at t = 0."""
    plain, flow = d["sampling"].sum(axis=0)  # over the processes
    step, coll, train = d["wall"].T
    with np.errstate(invalid="ignore"):  # no march wall before the first step
        return (step - train - (1 - plain / flow) * coll) / step


def plot(d, path):
    t = d["t"]
    G = gain(d)
    fig, (ax_g, ax_eps, ax_time) = plt.subplots(
        3, 1, figsize=FIGSIZE, sharex=True, gridspec_kw=dict(height_ratios=HEIGHTS, hspace=0.0)
    )
    plain, flow = ARM_STYLE
    for ax in (ax_g, ax_time):
        ax.axhline(1.0, lw=LW, color=plain["color"])
    ax_g.plot(t, G, lw=LW_STEP, color=flow["color"])
    ax_time.plot(t, G * wall_ratio(d), lw=LW_STEP, color=flow["color"])
    ax_g.set_yscale("log")
    ax_g.set_ylim(*G_LIM)
    ax_g.set_yticks([1, 10, 100])
    ax_g.set_ylabel(r"$G$")
    ax_g.legend(
        handles=[
            Line2D([], [], lw=LW, color=plain["color"], label=plain["label"]),
            Line2D([], [], lw=LW, color=flow["color"], label=flow["label"]),
        ],
        frameon=False,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.0),
        bbox_transform=ax_g.get_yaxis_transform(),  # anchored on G = 1
        labelspacing=0.1,
        handlelength=1.6,
        handletextpad=0.4,
        borderpad=0.0,
        borderaxespad=LEGEND_PAD,
    )

    for a, arm in enumerate(ARM_STYLE):
        ax_eps.plot(t, d["eff"][:, a], lw=LW_STEP, color=arm["color"])
    ax_eps.set_yscale("log")
    ax_eps.set_ylim(3e-3, 0.5)
    ax_eps.set_yticks([1e-2, 1e-1])
    ax_eps.set_ylabel(r"$\langle w \rangle / w_\text{max}$")

    ax_time.set_yscale("log")
    ax_time.set_ylim(*G_TIME_LIM)
    ax_time.set_yticks([1, 10])
    ax_time.set_ylabel(r"$G_\text{time}$")
    ax_time.set_xlim(0, t[-1])
    ax_time.set_xticks(np.linspace(0, t[-1], 5))
    ax_time.get_xticklabels()[-1].set_horizontalalignment("right")
    ax_time.set_xlabel(r"$t$")
    for ax in (ax_g, ax_eps, ax_time):
        ax.yaxis.set_label_coords(YLABEL_X, 0.5)
        for y in ax.get_yticks():  # decade lines
            ax.axhline(y, lw=LW_GRID, color="k", alpha=0.2, zorder=0)
    save(fig, path, MARGINS)


def main():
    d = np.load(os.path.join(HERE, "thermalisation_madnis", "thermalisation_madnis.npz"))
    plot(d, os.path.join(HERE, "thermalisation_madnis.pdf"))


if __name__ == "__main__":
    main()
