"""Equilibrium-pretraining quality: NBE's fitted y^2*f against the analytic BE/FD distribution, and
its convergence against a tuned Adam.

Reads this directory's npz (equi_<case>.mixture.npz from LearnedParticle.export_mixture,
equi_<case>.telemetry.npz from Telemetry.save_npz, plus an .adam_telemetry.npz for LOSS_CASES only,
all written by equilibrium_runs.sh) and writes equilibrium.pdf.
Run: venv/bin/python paper/equilibrium.py
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.ticker import LogLocator, MaxNLocator  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
# One hue per statistics, two lightnesses as the m/T ladder: blue/orange stays separable under both
# deuteranopia and greyscale, and the ladder reads as "same species, heavier".
CASES = (
    ("boson_m0", r"boson, $m/T = 0$", "#6BAFD6"),
    ("boson_m1", r"boson, $m/T = 1$", "#0B4F8A"),
    ("fermion_m0", r"fermion, $m/T = 0$", "#E8820C"),
    ("fermion_m1", r"fermion, $m/T = 1$", "#7F2704"),
)
SEED = 0  # shared by every case: the fit lands in a seed-dependent basin, so the seed IS the result
GRID_RTOL = 1e-12  # the four runs share one validation_grid; a mismatch means mismatched configs
XLIM = (0.0, 12.0)  # every case is below 1e-3 of its peak past y ~ 11
TOP_YLIM = (0.0, 0.72)
DEV_YLIM = (1e-9, 1e-3)
DEV_YREF = (1e-4, 1e-6, 1e-8)  # gridlines, the experiments/distribution_plots.py YREF idiom
MAE_YLIM = (1e-8, 1e0)  # the massless fermion floors near 4e-8
# page 2 runs on iterations; the wall-clock asymmetry (an Adam step is cheaper than a
# natural-gradient one, see `summarize`) is quoted in the caption rather than folded into the axis.
# The window is well past natural gradient's noise floor at ~40 steps.
ITER_REF = 100
ADAM_STYLE = dict(ls="--")
LOSS_CASES = ("boson_m0", "fermion_m0")
XLABEL = r"$y$"
YLABEL_X = -0.18  # shared x-offset of both y-labels, in axes coordinates
LEGEND_PAD = 0.6  # borderaxespad of both pages' legends, so they sit equally far into the corner
LW = 1.3
TRUE_STYLE = dict(color="k", lw=0.9, ls="--", zorder=4)

# House style, shared with project13-guide/tagging-guide/scaling/plot.py (and best_collision.py).
# Needs a LaTeX install with mathdesign/Charter; no fallback on purpose, since a silent font
# substitution would produce a figure that no longer matches the rest of the paper.
FONTSIZE = 20
FIGSIZE = (5.6, 4.9)  # both pages, with MARGINS below and no bbox_inches="tight"
MARGINS = dict(left=0.215, right=0.965, top=0.935, bottom=0.155)
matplotlib.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": "Charter",
        "text.usetex": True,
        "text.latex.preamble": (r"\usepackage[bitstream-charter]{mathdesign} \usepackage{amsmath}"),
        "font.size": FONTSIZE,
        "axes.titlesize": FONTSIZE,
        "axes.labelsize": FONTSIZE,
        "xtick.labelsize": FONTSIZE,
        "ytick.labelsize": FONTSIZE,
        "legend.fontsize": FONTSIZE,
        "figure.titlesize": FONTSIZE,
        "savefig.dpi": 300,
        "lines.markeredgewidth": 0.8,
        "xtick.major.size": 4,
        "ytick.major.size": 4,
    }
)


# --- loading ---------------------------------------------------------------------------------


def _history(tel):
    """One run's validation MAE per iteration, with the cumulative training seconds it cost."""
    step = tel["aux/pretrain_val_step"].astype(int)
    # the step axis counts completed updates (base_experiment._record_validation): step 0 is the
    # untrained network at no training cost, step s the state train_time[s-1] seconds bought
    t = np.concatenate([[0.0], tel["aux/pretrain_train_time"]])[step]
    return dict(step=step, mae=tel["aux/pretrain_val_mae"], time=t)


def load_case(npz_dir, name, label, color):
    """One case: the boundary distribution + mixture split, plus its loss history. The Adam
    comparison exists only for LOSS_CASES, which are the only ones page 2 draws."""
    mix = np.load(os.path.join(npz_dir, f"equi_{name}.mixture.npz"))
    tel = np.load(os.path.join(npz_dir, f"equi_{name}.telemetry.npz"))
    adam = os.path.join(npz_dir, f"equi_{name}.adam_telemetry.npz")
    return dict(
        natgrad=_history(tel),
        adam=_history(np.load(adam)) if name in LOSS_CASES else None,
        name=name,
        label=label,
        color=color,
        meta=json.loads(str(mix["meta"])),
        y=mix["y"],
        g=mix["g_learned"],
        g_true=mix["g_true"],
        components=mix["g_components"],
        weights=mix["weights"],
        train_loss=tel["aux/pretrain_train_loss"],
    )


def load_all(npz_dir):
    return [load_case(npz_dir, name, label, color) for name, label, color in CASES]


def check_consistency(cases):
    """Every case must share the validation grid (the ratio panel compares them point by point) and
    the g measure (g = y^2*f only at g_measure=number)."""
    ref = cases[0]
    for c in cases:
        if c["y"].shape != ref["y"].shape or not np.allclose(c["y"], ref["y"], rtol=GRID_RTOL):
            raise SystemExit(f"{c['name']}: y grid differs from {ref['name']}")
        if c["meta"]["g_measure"] != "number":
            raise SystemExit(
                f"{c['name']}: g_measure={c['meta']['g_measure']!r}, expected 'number'"
            )
        if not np.allclose(c["components"].sum(axis=0), c["g"], rtol=1e-9):
            raise SystemExit(f"{c['name']}: mixture components do not sum to g_learned")
        if c["meta"]["seed"] != SEED:
            raise SystemExit(f"{c['name']}: seed={c['meta']['seed']}, expected {SEED}")


def _at_step(history, s_max):
    """Best MAE reached within the first `s_max` iterations."""
    keep = np.nonzero(history["step"] <= s_max)[0]
    return float(history["mae"][keep].min())


def _step_time(history):
    """Mean seconds per iteration, past the first (which carries the one-off CUDA warmup)."""
    i = int(np.searchsorted(history["step"], 1))
    return (history["time"][-1] - history["time"][i]) / (history["step"][-1] - history["step"][i])


def summarize(cases):
    """Console table behind the figure; the per-step times are what page 2's iteration axis hides,
    so the caption has to quote them."""
    print(f"page 2 window: the first {ITER_REF} iterations of either optimizer")
    print(
        f"{'case':<12} {'seed':>5} {'med|r-1|':>10} {'max|r-1|':>10} "
        f"{'MAE ng':>10} {'MAE adam':>10} {'ratio':>8} {'ms/it ng':>9} {'ms/it adam':>11}"
    )
    for c in cases:
        dev = np.abs(c["g"] / c["g_true"] - 1.0)
        bulk = (c["y"] > 0.3) & (c["y"] < 10.0)
        ng = _at_step(c["natgrad"], ITER_REF)
        ad = _at_step(c["adam"], ITER_REF) if c["adam"] else None
        adam = (
            f"{ad:>10.2e} {ad / ng:>7.0f}x "
            f"{1e3 * _step_time(c['natgrad']):>9.1f} {1e3 * _step_time(c['adam']):>11.1f}"
            if ad
            else f"{'':>10} {'':>8} {'':>9} {'':>11}"
        )
        print(
            f"{c['name']:<12} {c['meta']['seed']:>5} "
            f"{np.median(dev[bulk]):>10.2e} {dev[bulk].max():>10.2e} "
            f"{ng:>10.2e} {adam}"
        )


def report_limits(cases):
    for c in cases:
        keep = c["y"] <= XLIM[1]  # the panels only show this window
        dev = np.abs(c["g"] / c["g_true"] - 1.0)[keep]
        qs = np.quantile(dev[dev > 0], [0.5, 0.9, 0.99, 1.0])
        clipped = np.mean((dev < DEV_YLIM[0]) | (dev > DEV_YLIM[1]))
        g = c["g"][keep]
        print(
            f"{c['name']:<12} dev q50/q90/q99/max = "
            + " ".join(f"{q:.2e}" for q in qs)
            + f"   outside DEV_YLIM: {clipped:.1%}   g max {g.max():.3f}"
            + (f"   adam final MAE: {c['adam']['mae'].min():.2e}" if c["adam"] else "")
        )


def _save(fig, file):
    """Fixed margins, no tight bbox -- both pages then share a page size and an axes rectangle."""
    fig.subplots_adjust(**MARGINS)
    fig.savefig(file, format="pdf")
    plt.close(fig)


# --- page 1: the distribution and its relative error -------------------------------------------


def plot_distribution(cases, file, *, show_truth=False):
    fig, (ax, ax_dev) = plt.subplots(
        2,
        1,
        figsize=FIGSIZE,
        sharex=True,
        height_ratios=[3, 1],
        gridspec_kw={"hspace": 0.0},
    )
    for case in cases:
        ax.plot(case["y"], case["g"], color=case["color"], lw=LW, label=case["label"], zorder=3)
        ax_dev.plot(case["y"], np.abs(case["g"] / case["g_true"] - 1.0), color=case["color"], lw=LW)
    if show_truth:  # off by default: at 1e-6 the truth is invisibly on top of the learned curve
        for case in cases:
            ax.plot(case["y"], case["g_true"], **TRUE_STYLE)

    ax.set_xlim(*XLIM)
    ax.set_ylim(*TOP_YLIM)
    ax.set_ylabel(r"$g = y^2 f(y)$")
    # prune the 0.0: at hspace=0 it lands on the ratio panel's top tick label
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="lower"))
    # every case has decayed by the right half, the only gap wide enough for these labels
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
    ax_dev.set_ylabel(r"$|g / g_\mathrm{true} - 1|$")
    ax_dev.set_yticks(DEV_YREF)  # the decade gridlines double as the only ticks that fit
    ax_dev.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    for yv in DEV_YREF:
        ax_dev.axhline(yv, color="k", ls="--", lw=0.5, zorder=0)
    for axis in (ax, ax_dev):
        axis.yaxis.set_label_coords(YLABEL_X, 0.5)

    _save(fig, file)


# --- page 2: the pretrain loss history ----------------------------------------------------------


def plot_loss(cases, file):
    """Fit error vs iterations: natural gradient (solid) against a tuned Adam (dashed). The axis
    hides that the two steps cost differently -- see `summarize` for the per-step wall-clock."""
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for case in [c for c in cases if c["name"] in LOSS_CASES]:
        for key, style in (("adam", ADAM_STYLE), ("natgrad", {})):
            h = case[key]
            keep = h["step"] <= ITER_REF
            ax.plot(h["step"][keep], h["mae"][keep], color=case["color"], lw=LW, **style)
    for label, style in (("Adam", ADAM_STYLE), ("natural gradient", {})):
        ax.plot(
            [], [], color="0.35", lw=LW, label=label, **style
        )  # page 1 already keys the colours
    ax.set_yscale("log")
    ax.set_xlim(0, ITER_REF)
    ax.set_ylim(*MAE_YLIM)
    ax.set_xlabel("iteration")
    ax.set_ylabel(r"$\left\langle \left| g - g_\mathrm{true} \right| \right\rangle_{y \sim p(y)}$")
    ax.yaxis.set_label_coords(YLABEL_X, 0.5)
    ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=8))
    ax.legend(
        loc="upper right",
        frameon=False,
        handlelength=1.6,  # a dashed handle needs the extra length to read as dashed
        handletextpad=0.4,
        labelspacing=0.25,
        borderpad=0.2,
        borderaxespad=LEGEND_PAD,
    )
    _save(fig, file)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz-dir", default=HERE)
    ap.add_argument("--out-dir", default=HERE)
    ap.add_argument(
        "--truth", action="store_true", help="overlay the analytic target (a visual test)"
    )
    ap.add_argument("--limits", action="store_true", help="print the quantiles behind the ylims")
    args = ap.parse_args()

    cases = load_all(args.npz_dir)
    check_consistency(cases)
    summarize(cases)
    if args.limits:
        report_limits(cases)

    path = os.path.join(args.out_dir, "equilibrium.pdf")
    with PdfPages(path) as file:
        plot_distribution(cases, file, show_truth=args.truth)
        plot_loss(cases, file)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
