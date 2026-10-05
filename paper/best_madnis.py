"""MadNIS gain on the phi phi <-> phi phi phi collision integral along the march: effective sample
gain G and unweighting efficiency <w>/w_max, plain vs flow sampling. Reads best_madnis/ (from
best_madnis_eval.py), writes best_madnis.pdf.

G = (int p^2 sigma_plain / int p^2 sigma_flow)^2 at equal N, sigma^2 = sum_k Var(w_k) over the 2- and
3-body legs. <w>/w_max treats C2 + C3 as one MC at the equal split, with w_max the largest of the N
draws per grid point, averaged over p with the weight p^2 (A_2 + A_3), A_k = E|w_k|.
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

ARM_STYLE = {
    "plain": dict(color="#8CC5E3", label="NBE"),
    "tracking": dict(color="#0B4F8A", label="NBE+MadNIS"),
}
LW_STEP = 1.2
G_LIM = (0.7, 400.0)
HEIGHTS = (1.6, 1.0)
LW = 1.6

# set beside equilibrium.py's pages, so the same page, axes box and legend
YLABEL_X = -0.18
LEGEND_PAD = 0.6
FONTSIZE = 16
FIGSIZE = (5.6, 3.92)
MARGINS = dict(left=0.215, right=0.965, top=0.919, bottom=0.194)
use_house_style(FONTSIZE)


def _moment(p, f):
    """int p^2 f dp over the last axis."""
    return np.trapezoid(p**2 * f, p, axis=-1)


def load(path):
    d = np.load(path)
    return dict(
        t=d["t"],
        p=d["p"],
        sums=d["sums"],  # (T, arm, process, chunk, {w, |w|, w^2}, p)
        peak=d["peak"],  # (T, arm, process, p) largest single w^2
        meta=json.loads(str(d["meta"])),
    )


def gain(d):
    """G per step (T,) from the chunk-summed moments."""
    n = np.array([d["meta"]["nsamples"][arm] for arm in d["meta"]["arms"]], dtype=float)
    sums = d["sums"].sum(axis=3)  # (T, arm, process, {w, |w|, w^2}, p)
    mu, m2 = (sums[..., i, :] / n[:, None, None] for i in (0, 2))
    error = _moment(d["p"], np.sqrt((m2 - mu**2).sum(axis=2)))  # (T, arm)
    return (error[:, 0] / error[:, 1]) ** 2


def unweighting(d):
    """<|W|> / max|W|, W = K w_k, (T, arm)."""
    n = np.array([d["meta"]["nsamples"][arm] for arm in d["meta"]["arms"]], dtype=float)
    A = d["sums"][:, :, :, :, 1].sum(axis=3) / n[:, None, None]  # (T, arm, process, p)
    K, A_tot = A.shape[2], A.sum(axis=2)
    weight = d["p"] ** 2 * A_tot
    eps = A_tot / (K * np.sqrt(d["peak"]).max(axis=2))
    return (weight * eps).sum(-1) / weight.sum(-1)


def plot(d, path):
    t = d["t"]
    eps_uw = unweighting(d)
    fig, (ax_g, ax_eps) = plt.subplots(
        2, 1, figsize=FIGSIZE, sharex=True, gridspec_kw=dict(height_ratios=HEIGHTS, hspace=0.0)
    )
    plain, flow = ARM_STYLE["plain"], ARM_STYLE["tracking"]
    ax_g.axhline(1.0, lw=LW, color=plain["color"])
    ax_g.plot(t, gain(d), lw=LW_STEP, color=flow["color"])
    ax_g.set_yscale("log")
    ax_g.set_ylim(*G_LIM)
    ax_g.set_yticks([1, 10, 100])
    ax_g.set_ylabel(r"sample gain $G$")
    ax_g.legend(
        handles=[
            Line2D([], [], lw=LW, color=plain["color"], label=plain["label"]),
            Line2D([], [], lw=LW, color=flow["color"], label=flow["label"]),
        ],
        frameon=False,
        loc="upper left",
        labelspacing=0.25,
        handlelength=1.6,
        handletextpad=0.4,
        borderpad=0.2,
        borderaxespad=LEGEND_PAD,
    )

    for a, arm in enumerate(d["meta"]["arms"]):
        ax_eps.plot(t, eps_uw[:, a], lw=LW_STEP, color=ARM_STYLE[arm]["color"])
    ax_eps.set_yscale("log")
    ax_eps.set_ylim(3e-3, 0.5)
    ax_eps.set_yticks([1e-2, 1e-1])
    ax_eps.set_ylabel(r"$\langle w \rangle / w_\text{max}$")
    ax_eps.set_xlim(0, t[-1])
    ax_eps.set_xticks(np.linspace(0, t[-1], 5))
    ax_eps.get_xticklabels()[-1].set_horizontalalignment("right")
    ax_eps.set_xlabel(r"$t$")
    for ax in (ax_g, ax_eps):
        ax.yaxis.set_label_coords(YLABEL_X, 0.5)
    save(fig, path, MARGINS)


def main():
    d = load(os.path.join(HERE, "best_madnis", "best_madnis.npz"))
    plot(d, os.path.join(HERE, "best_madnis.pdf"))


if __name__ == "__main__":
    main()
