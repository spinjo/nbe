"""Bimodal freeze-in with number-changing self-interactions (Kahlhoefer, Wesener 2611.25812, Sec.
4.3): phi2 -> phi1 phi1 with phi2 frozen out of phi3 phi3 <-> phi2 phi2, phi1 phi1 <-> phi1 phi1
phi1 at |M_23|^2 = 2e-11 GeV^-2. nbe: phi1 a learned f(p), phi2 an equilibrium shape at its own
learned T and mu; run 1 (phi2 marched) to x_phi2 = 480, run 2 (phi1 alone from run 1's state) to
1.4e4.

p1-p3: Fig. 12 at x_phi2 = 13, 220, 1.4e4: y^3 f_phi1(y), y the comoving momentum. DSMC = the
paper's histogram (Maxwell-Boltzmann, no 1 +- f factors), NBE (Boltzmann) = nbe with the paper's
statistics, NBE = nbe with Bose-Einstein statistics. Lower panel (DSMC - NBE (Boltzmann)) / NBE
(Boltzmann) per DSMC bin of >= N_MIN particles, NBE averaged over the bin in ln y.
p4-p6: where the NBE run's test momenta land at the same x: their density per unit ln y, per mixture
component at its weight, p_{l=1} (dashed) and each backward channel (solid).
Reads bimodal/{quantum,boltzmann,test_momenta}.npz and bimodal/reference_fig12_y3f_x_*.csv;
writes bimodal.pdf.
"""

import csv
import math
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
from style import save, use_house_style

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "bimodal")
NAME = "bimodal"
RUNS = dict(mb="boltzmann", be="quantum")  # curve -> npz
GSTAR_S = 3.91
INK = "0.35"
STYLE = {  # legend order
    "dsmc": dict(color="#ff7f0e", lw=1.4, ls="--", label="DSMC"),
    "mb": dict(color=INK, lw=1.4, ls="-.", label="NBE (Boltzmann)"),
    "be": dict(color="#1f77b4", lw=1.9, ls="-", label="NBE"),
}
SNAP_X = (  # Fig. 12 panels
    ("1.3e1", 13.0, "13"),
    ("2.2e2", 220.0, "220"),
    ("1.4e4", 1.4e4, r"1.4\cdot 10^4"),
)
N_END, Y_END = 45000.0, 2.63e-4  # 2611 Sec. 4.4: O(45000) phi1 at the end, its Fig. 14 Y_phi1
N_MIN = 30  # lower panel: DSMC bins of >= N_MIN particles
X_LIM, X_TICKS = (4e-3, 8e2), (1e-2, 1.0, 1e2)
# the upper y limit grows by this factor from the highest curve until the legend and label clear
HEAD_STEP = 1.04
DELTA_LIM, DELTA_TICKS = (-0.4, 0.4), (-0.2, 0.0, 0.2)
CHANNELS = {  # backward channel: rows drawn as this process's products
    "00<->1": (r"$\phi_2\to\phi_1\phi_1$", "#d62728"),
    "00<->000": (r"$3\phi_1\to 2\phi_1$", "#9467bd"),
    "000<->00": (r"$2\phi_1\to 3\phi_1$", "#8c564b"),
}
ROWS_F = dict(color="k", lw=1.4, ls="--", label=r"$p_{\ell=1}(y)$")
REBIN = 2  # the diagnostics' row bins merged in pairs

# one geometry for all six pages, set three in a row; fixed gutters, so the axes boxes line up
FONTSIZE = 16
FIGSIZE = (4.2, 3.15)
GUTTER = dict(left=0.80, right=0.12, top=0.08, bottom=0.62)  # inches
MARGINS = dict(
    left=GUTTER["left"] / FIGSIZE[0],
    right=1 - GUTTER["right"] / FIGSIZE[0],
    top=1 - GUTTER["top"] / FIGSIZE[1],
    bottom=GUTTER["bottom"] / FIGSIZE[1],
)
HEIGHTS = (2.4, 1)
# axes fraction: the label's right edge 0.5 in left
YLABEL_X = -0.50 / (FIGSIZE[0] - GUTTER["left"] - GUTTER["right"])
LEGEND = dict(
    frameon=False,
    handlelength=1.3,
    handletextpad=0.4,
    labelspacing=0.25,
    borderpad=0.2,
    borderaxespad=0.35,
)
TAG_RIGHT = dict(x=0.97, y=0.96, ha="right", va="top")
LW = 1.9

use_house_style(FONTSIZE)


def load_run(name):
    with np.load(os.path.join(DATA, f"{name}.npz")) as d:
        return {k: d[k] for k in d.files}


def snapshot(run, x):
    i = int(np.argmin(np.abs(np.log(run["x"] / x))))
    return run["y"], run["f"][i]


def load_curves(name):
    """Each curve of a digitised reference csv: its PDF paths (#k) joined in order, a repeated path
    once."""
    paths = defaultdict(dict)
    with open(os.path.join(DATA, name)) as fh:
        for r in csv.DictReader(line for line in fh if not line.startswith("#")):
            curve, k = r["curve"].split("#")
            paths[curve].setdefault(k, []).append((float(r["x"]), float(r["y"])))
    out = {}
    for curve, ps in paths.items():
        kept = []
        for p in ps.values():
            if p not in kept:
                kept.append(p)
        out[curve] = np.array([pt for p in kept for pt in p]).T
    return out


def bins(xs, hs):
    """The DSMC histogram's bins (lo, hi, height) from its step path."""
    b = [
        (x0, x1, h0)
        for x0, x1, h0, h1 in zip(xs, xs[1:], hs, hs[1:], strict=False)
        if h0 == h1 and x1 > x0
    ]
    return (np.array(v) for v in zip(*sorted(b), strict=True))


def bin_average(y, g, lo, hi):
    """nbe's average of g over [lo, hi] in ln y (trapezoid on its grid, the edges interpolated)."""
    out = []
    for a, b in zip(lo, hi, strict=True):
        k = (y > a) & (y < b)
        yy = np.concatenate(([a], y[k], [b]))
        out.append(np.trapezoid(np.interp(np.log(yy), np.log(y), g), np.log(yy)) / math.log(b / a))
    return np.array(out)


def _kw(key):
    return {k: v for k, v in STYLE[key].items() if k != "label"}


def hits(fig, ax, texts, lines, pad=4.0):
    """Whether a drawn point lies inside a legend row's text or handle box or the label's box
    (display units, padded), or the boxes meet."""
    fig.subplots_adjust(**MARGINS)
    fig.canvas.draw()
    parts = [  # a legend by its rows' texts and handles
        [p.get_window_extent() for p in (*t.get_texts(), *t.legend_handles, t.get_title())]
        if hasattr(t, "legend_handles")
        else [t.get_window_extent()]
        for t in texts
    ]
    if any(
        a.overlaps(b) for i, pa in enumerate(parts) for pb in parts[i + 1 :] for a in pa for b in pb
    ):
        return True
    for bb in (b.padded(pad) for pa in parts for b in pa if b.width > 0):
        for x, y in lines:
            px, py = ax.transData.transform(np.column_stack((x, y))).T
            if ((px > bb.x0) & (px < bb.x1) & (py > bb.y0) & (py < bb.y1)).any():
                return True
    return False


def fit_top(fig, ax, texts, lines, top):
    """The lowest upper y limit, in steps of HEAD_STEP over the highest curve top, at which no curve
    meets the texts."""
    for k in range(60):
        ax.set_ylim(0.0, top * HEAD_STEP ** (k + 1))
        if not hits(fig, ax, texts, lines):
            break


def save_page(pdf, fig, axes):
    for a in axes:
        a.yaxis.set_label_coords(YLABEL_X, 0.5)
    save(fig, pdf, MARGINS)


def page_fig12(pdf, models, ref, x, xlabel):
    """y^3 f at one x: DSMC and the two nbe runs; lower panel (DSMC - NBE (Boltzmann)) / NBE
    (Boltzmann) per DSMC bin."""
    lo, hi, h = bins(*ref["m23_2e-11"])
    dn = h * np.log(hi / lo)
    y_dsmc = dn.sum() / (2 * math.pi**2) / (2 * math.pi**2 / 45 * GSTAR_S)
    n_bin = N_END * y_dsmc / Y_END * dn / dn.sum()  # the bin's share of N_phi1(x)
    fig, (ax, axr) = plt.subplots(
        2, 1, figsize=FIGSIZE, sharex=True, height_ratios=HEIGHTS, gridspec_kw={"hspace": 0.0}
    )
    edges = np.append(lo, hi[-1])
    ax.stairs(h, edges, **_kw("dsmc"), zorder=3, baseline=None)
    drawn = [(np.repeat(edges, 2)[1:-1], np.repeat(h, 2))]
    for key in ("mb", "be"):
        y, f = snapshot(models[key], x)
        g = y**3 * f
        ax.plot(y, g, **_kw(key), zorder=4 if key == "mb" else 5)
        drawn.append((y, g))
        if key == "mb":
            b = bin_average(y, g, lo, hi)
            full = np.full(h.shape, np.nan)  # a gap where a bin holds < N_MIN particles
            k = n_bin >= N_MIN
            full[k] = h[k] / b[k] - 1
            axr.stairs(full, edges, **_kw("dsmc"), zorder=3, baseline=None)
    axr.axhline(0.0, **_kw("mb"), zorder=2)
    ax.set(xscale="log", xlim=X_LIM, xticks=X_TICKS)
    ax.set_ylabel(r"$10^3\,y^3 f^{(\phi_1)}$")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{1e3 * v:g}"))
    axr.set(ylim=DELTA_LIM, yticks=DELTA_TICKS)
    axr.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axr.set_ylabel(r"$\delta_\mathrm{rel}$")
    axr.set_xlabel(r"$y$")
    leg = ax.legend(
        handles=[Line2D([], [], **v) for v in STYLE.values()], loc="upper left", **LEGEND
    )
    label = ax.text(s=f"$x_{{\\phi_2}} = {xlabel}$", transform=ax.transAxes, **TAG_RIGHT)
    top = max(yy[(xx > X_LIM[0]) & (xx < X_LIM[1])].max() for xx, yy in drawn)
    fit_top(fig, ax, (leg, label), drawn, top)
    save_page(pdf, fig, (ax, axr))


def load_test_momenta():
    """[(rows per unit ln y: f, then each channel; the channels)] at SNAP_X, and the bin edges in ln
    y."""
    d = load_run("test_momenta")
    return [(d[f"rows_{i}"], d[f"channels_{i}"]) for i in range(len(SNAP_X))], d["lny_edges"]


def page_rows(pdf, rows, channels, edges, xlabel):
    """The test momenta by origin at one x (module docstring, p4-p6)."""
    edges = edges[::REBIN]
    centres, ey = np.exp(0.5 * (edges[1:] + edges[:-1])), np.exp(edges)
    rows = rows.reshape(len(rows), -1, REBIN).mean(axis=2)
    p_dens = rows[0]
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.stairs(
        p_dens, ey, **{k: v for k, v in ROWS_F.items() if k != "label"}, zorder=3, baseline=None
    )
    shown = (centres > X_LIM[0]) & (centres < X_LIM[1])
    drawn, top = [(centres, p_dens)], [p_dens[shown].max()]
    handles = [Line2D([], [], **ROWS_F)]
    for j, ch in enumerate(channels):
        lab, col = CHANNELS[ch]
        ax.stairs(rows[1 + j], ey, color=col, lw=LW, zorder=4, baseline=None)
        drawn.append((centres, rows[1 + j]))
        top.append(rows[1 + j][shown].max())
        handles.append(Line2D([], [], color=col, lw=LW, label=lab))
    ax.set(xscale="log", xlim=X_LIM, xticks=X_TICKS)
    # three-character ticks, clear of the label
    ax.yaxis.set_major_locator(MaxNLocator(4, steps=(1, 2, 10)))
    ax.set_ylabel(r"$p_\mathrm{test}(y)$")
    ax.set_xlabel(r"$y$")
    leg = ax.legend(handles=handles, loc="upper left", **LEGEND)
    label = ax.text(s=f"$x_{{\\phi_2}} = {xlabel}$", transform=ax.transAxes, **TAG_RIGHT)
    fit_top(fig, ax, (leg, label), drawn, max(top))
    save_page(pdf, fig, (ax,))


def main():
    models = {k: load_run(name) for k, name in RUNS.items()}
    snaps, edges = load_test_momenta()
    with PdfPages(os.path.join(HERE, f"{NAME}.pdf"), metadata={"CreationDate": None}) as pdf:
        for tag, x, xlabel in SNAP_X:
            page_fig12(pdf, models, load_curves(f"reference_fig12_y3f_x_{tag}.csv"), x, xlabel)
        for (_, _, xlabel), (rows, channels) in zip(SNAP_X, snaps, strict=True):
            page_rows(pdf, rows, channels, edges, xlabel)


if __name__ == "__main__":
    main()
