"""MadNIS gain on the neutrino collision integrals along the N_eff march: effective sample gain G
and unweighting efficiency <w>/w_max, plain vs flow sampling on the same f. Reads neff_madnis/
(from neff_madnis_eval.py), writes neff_madnis.pdf.

G = (sigma_plain^2 N_plain) / (sigma_flow^2 N_flow), the per-sample variance ratio with sigma the
relative Monte Carlo error of the step term at each arm's N, the variances summed over the repeats
and the WINDOW nearest evaluated steps, so plain NBE is G = 1. <w>/w_max is averaged over the same
repeats and steps.
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from style import save, use_house_style  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

SPECIES_LABEL = {"nu_1": r"$\nu_1$", "nu_2": r"$\nu_2$", "nu_3": r"$\nu_3$"}
SPECIES_COLOR = {"nu_1": "#0B4F8A", "nu_2": "#3D996B", "nu_3": "#E8820C"}
ARM_STYLE = {
    "flow": dict(ls="-", label="NBE+MadNIS"),
    "plain": dict(ls=(0, (3.0, 1.5)), label="NBE"),
}
WINDOW = 5
LW_STEP = 1.2
G_LIM = (0.7, 1000.0)
EFF_LIM = (3e-3, 0.8)
X_TICKS = (1e-2, 1e0, 1e2)
LW = 1.6

# best_madnis.py's page, panels, axes box and legend
HEIGHTS = (1.6, 1.0)
YLABEL_X = -0.18
LEGEND_PAD = 0.6
FONTSIZE = 16
FIGSIZE = (5.6, 3.92)
MARGINS = dict(left=0.215, right=0.965, top=0.919, bottom=0.194)
use_house_style(FONTSIZE)


def load(path):
    d = np.load(path)
    meta = json.loads(str(d["meta"]))
    return {k: d[k] for k in d.files if k != "meta"} | dict(meta=meta)


def window_sum(a, k):
    """Sum over the k nearest steps, fewer at the ends."""
    c = np.cumsum(np.pad(a, [(1, 0)] + [(0, 0)] * (a.ndim - 1)), axis=0)
    i = np.arange(len(a))
    lo, hi = np.clip(i - k // 2, 0, None), np.clip(i + k // 2 + 1, None, len(a))
    return c[hi] - c[lo]


def gain(d):
    """G per evaluated step and species."""
    arms, n = d["meta"]["arms"], d["meta"]["nsamples"]
    var = {arm: window_sum((d["sigma"][:, a] ** 2).sum(1), WINDOW) for a, arm in enumerate(arms)}
    return var["plain"] * n["plain"] / (var["flow"] * n["flow"])


def unweighting(d):
    """<w>/w_max per evaluated step, arm and species."""
    eff = d["eff"].mean(2)
    return window_sum(eff, WINDOW) / window_sum(np.ones_like(eff), WINDOW)


def plot(d, path):
    x, species = d["x"], d["meta"]["species"]
    G, eff = gain(d), unweighting(d)
    arms = d["meta"]["arms"]
    fig, (ax_g, ax_eps) = plt.subplots(
        2, 1, figsize=FIGSIZE, sharex=True, gridspec_kw=dict(height_ratios=HEIGHTS, hspace=0.0)
    )
    ax_g.axhline(1.0, lw=LW, color="k", ls=ARM_STYLE["plain"]["ls"])
    for j, name in enumerate(species):
        color = SPECIES_COLOR[name]
        ax_g.plot(x, G[:, j], lw=LW_STEP, color=color, label=SPECIES_LABEL[name])
        for a, arm in enumerate(arms):
            ax_eps.plot(x, eff[:, a, j], lw=LW_STEP, color=color, ls=ARM_STYLE[arm]["ls"])

    ax_g.set_yscale("log")
    ax_g.set_ylim(*G_LIM)
    ax_g.set_yticks([1, 10, 100, 1000])
    ax_g.set_ylabel(r"sample gain $G$")
    legend = dict(
        bbox_transform=ax_g.get_yaxis_transform(),  # anchored on G = 1
        frameon=False,
        labelspacing=0.25,
        handlelength=1.6,
        handletextpad=0.4,
        borderpad=0.2,
        borderaxespad=LEGEND_PAD,
    )
    ax_g.add_artist(ax_g.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), **legend))
    handles = [Line2D([], [], lw=LW, color="k", **ARM_STYLE[arm]) for arm in ("plain", "flow")]
    ax_g.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.0), **legend)

    ax_eps.set_yscale("log")
    ax_eps.set_ylim(*EFF_LIM)
    ax_eps.set_yticks([1e-2, 1e-1])
    ax_eps.set_ylabel(r"$\langle w \rangle / w_\text{max}$")
    ax_eps.set_xscale("log")
    ax_eps.set_xlim(x[0], x[-1])
    ax_eps.set_xticks(X_TICKS)
    ax_eps.set_xlabel(r"$x$")
    for ax in (ax_g, ax_eps):
        ax.yaxis.set_label_coords(YLABEL_X, 0.5)
    save(fig, path, MARGINS)


def main():
    d = load(os.path.join(HERE, "neff_madnis", "neff_madnis.npz"))
    plot(d, os.path.join(HERE, "neff_madnis.pdf"))


if __name__ == "__main__":
    main()
