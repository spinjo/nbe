"""Equilibrium-pretraining quality: NBE's fitted y^2*f against the analytic BE/FD distribution, and
its convergence against a tuned Adam.

Reads this directory's npz (equi_<case>.mixture.npz from LearnedParticle.export_mixture for the
fit, equi_seeds/<case>.s<seed>.[adam_]telemetry.npz from Telemetry.save_npz -- one pair of
optimizer histories per seed -- for the convergence, and equi_seeds_long/<case>.s<seed>.adam_telemetry.npz for the long Adam window, all written by equilibrium_runs.sh) and writes
equilibrium.pdf.
Run: venv/bin/python paper/equilibrium.py
"""

import argparse
import glob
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
SEED = 0  # page 1 only: the fit lands in a seed-dependent basin, so the seed IS the result there.
# Page 2 instead shows that basin lottery, as a band over independent seeds (SEEDS_DIR).
SEEDS_DIR = "equi_seeds"
# Page 3 is page 2's Adam arms alone, over a 100x longer window and out of their own npz set (the
# page-2 runs stop at SEED_ITERS). Same optimizer settings, so each curve is the page-2 one
# continued: what the short window cannot show is that Adam's descent then STALLS, decades above
# where natural gradient already sat after ~40 steps.
LONG_SEEDS_DIR = "equi_seeds_long"
GRID_RTOL = 1e-12  # the four runs share one validation_grid; a mismatch means mismatched configs
XLIM = (0.0, 12.0)  # every case is below 1e-3 of its peak past y ~ 11
TOP_YLIM = (0.0, 0.7)  # the tallest case peaks at 0.648; the legend clears it from above
DEV_YLIM = (1e-9, 1e-3)
DEV_YREF = (1e-4, 1e-6, 1e-8)  # gridlines, the experiments/distribution_plots.py YREF idiom
MAE_YLIM = (1e-8, 1e1)  # the massless fermion band floors near 2e-8; the top decade is
# legend headroom, clearing the Adam band at ~2e-2 under the legend. Page 3 reuses it unchanged,
# empty lower half and all: that emptiness IS the statement, and a shared axis lets the reader
# carry page 2's natural-gradient floor over by eye.
# page 2 runs on iterations; the wall-clock asymmetry (an Adam step is cheaper than a
# natural-gradient one, see `summarize`) is quoted in the caption rather than folded into the axis.
# The window is well past natural gradient's noise floor at ~40 steps.
ITER_REF = 100
ITER_LONG = 10000  # page 3; its 2 x 10 seed runs are ~30 min on a laptop GPU
ADAM_STYLE = dict(ls="--")
LOSS_CASES = ("boson_m0", "fermion_m0")
BAND_ALPHA = 0.18
# a seed counts as "totally failed", and is dropped from the band, if its MAE went non-finite or
# never improved on the untrained network by this factor inside the window. Set well under the
# weakest healthy arm -- Adam on boson_m0 only gains ~5x in 100 iterations -- so this catches a run
# that did nothing, not a slow one. As of 2026-08-20 it drops none of the 40 runs.
FAIL_GAIN = 2.0
XLABEL = r"$y$"
YLABEL_X = -0.18  # shared x-offset of both y-labels, in axes coordinates
# page 1's ratio-panel label is taller than its panel, so on the compacted page the two labels are
# nudged apart along y (axes coordinates) instead of both sitting centred and colliding
YLABEL_Y = 0.56
YLABEL_Y_DEV = 0.42
LEGEND_PAD = 0.6  # borderaxespad of both pages' legends, so they sit equally far into the corner
LW = 1.9
TARGET_STYLE = dict(color="k", lw=0.9, ls="--", zorder=4)

# House style, shared with project13-guide/tagging-guide/scaling/plot.py (and best_collision.py).
# Needs a LaTeX install with mathdesign/Charter; no fallback on purpose, since a silent font
# substitution would produce a figure that no longer matches the rest of the paper.
FONTSIZE = 16  # the rest of paper/ sits at 15; the ylims above assume this size
FIGSIZE = (5.6, 3.92)  # both pages, with MARGINS below and no bbox_inches="tight"
# fractional, so the vertical entries are the uncompacted (5.6, 4.9) page's margins scaled by
# 4.9/3.92: the tick labels and axis titles keep the same absolute room, and only the axes
# rectangle takes the 20%.
MARGINS = dict(left=0.215, right=0.965, top=0.919, bottom=0.194)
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
    """One case's converged fit: the boundary distribution and its mixture split (page 1)."""
    mix = np.load(os.path.join(npz_dir, f"equi_{name}.mixture.npz"))
    return dict(
        name=name,
        label=label,
        color=color,
        meta=json.loads(str(mix["meta"])),
        y=mix["y"],
        g=mix["g_learned"],
        g_target=mix["g_true"],  # the npz key is export_mixture's; the figure calls it the target
        components=mix["g_components"],
        weights=mix["weights"],
    )


def load_all(npz_dir):
    return [load_case(npz_dir, name, label, color) for name, label, color in CASES]


def _load_runs(npz_dir, subdir, pattern, what):
    """Every seed npz matching one pattern, as histories tagged with the seed in the filename."""
    paths = sorted(glob.glob(os.path.join(npz_dir, subdir, pattern)))
    if not paths:
        raise SystemExit(f"{what}: no seed npz under {subdir}/ -- run equilibrium_runs.sh")
    runs = []
    for path in paths:
        h = _history(np.load(path))
        h["seed"] = int(os.path.basename(path).split(".")[1][1:])
        runs.append(h)
    return runs


def load_seeds(npz_dir, name):
    """Every seed's pair of optimizer histories for one LOSS_CASE, keyed by optimizer. Seeds are
    whatever equilibrium_runs.sh left on disk; a run that totally failed is dropped here, with the
    drop reported by `summarize` rather than silently swallowed."""
    return {
        key: _load_runs(npz_dir, SEEDS_DIR, f"{name}.s*.{suffix}.npz", f"{name}/{key}")
        for key, suffix in (("natgrad", "telemetry"), ("adam", "adam_telemetry"))
    }


def load_long_seeds(npz_dir, name):
    """Every seed's Adam history over the page-3 window."""
    return _load_runs(npz_dir, LONG_SEEDS_DIR, f"{name}.s*.adam_telemetry.npz", f"{name}/adam long")


def _failed(history, s_max=ITER_REF):
    """A run that went non-finite or never got off the untrained network's error."""
    mae = history["mae"][history["step"] <= s_max]
    return not np.all(np.isfinite(mae)) or mae.min() * FAIL_GAIN > mae[0]


def keep_drop(runs, s_max=ITER_REF):
    """One optimizer's runs, split into the ones the band uses and the ones it drops."""
    return [r for r in runs if not _failed(r, s_max)], [r for r in runs if _failed(r, s_max)]


def split_failures(seeds):
    """Split each optimizer's runs into the ones the band uses and the ones it drops."""
    return {key: keep_drop(runs) for key, runs in seeds.items()}


def band(runs):
    """Geometric mean of the per-seed MAE with a +-1 sigma band, both taken in log space: the
    curves span decades on a log axis, where an arithmetic mean is just the worst seed and its
    band would reach below zero."""
    step = runs[0]["step"]
    for r in runs[1:]:
        if r["step"].shape != step.shape or not np.array_equal(r["step"], step):
            raise SystemExit("seed runs disagree on the validation step grid")
    mae = np.stack([r["mae"] for r in runs])
    if not np.all(mae > 0):
        raise SystemExit("a seed reported MAE <= 0; the log-space band is undefined")
    if len(runs) < 2:
        raise SystemExit(f"only {len(runs)} seed(s) survived; a band needs at least two")
    log = np.log(mae)
    mu, sigma = log.mean(axis=0), log.std(axis=0, ddof=1)
    return step, np.exp(mu), np.exp(mu - sigma), np.exp(mu + sigma)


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


def _gmean_at_step(runs, s_max):
    """The ensemble's geometric-mean best MAE -- the number page 2's mean curve ends on."""
    return float(np.exp(np.mean([np.log(_at_step(r, s_max)) for r in runs])))


def _step_time(history):
    """Mean seconds per iteration, past the first (which carries the one-off CUDA warmup)."""
    i = int(np.searchsorted(history["step"], 1))
    return (history["time"][-1] - history["time"][i]) / (history["step"][-1] - history["step"][i])


def summarize(cases, seeds, long_seeds):
    """Console table behind the figure. The fit columns are the seed-0 page-1 runs; the MAE columns
    are page 2's seed ensemble, so they are geometric means over the surviving seeds. The per-step
    times are what page 2's iteration axis hides, so the caption has to quote them."""
    print(f"page 2 window: the first {ITER_REF} iterations of either optimizer")
    print(
        f"{'case':<12} {'seed':>5} {'med|r-1|':>10} {'max|r-1|':>10} "
        f"{'MAE ng':>10} {'MAE adam':>10} {'ratio':>8} {'ms/it ng':>9} {'ms/it adam':>11}"
    )
    for c in cases:
        dev = np.abs(c["g"] / c["g_target"] - 1.0)
        bulk = (c["y"] > 0.3) & (c["y"] < 10.0)
        kept = (
            {k: v[0] for k, v in split_failures(seeds[c["name"]]).items()}
            if c["name"] in seeds
            else None
        )
        if kept:
            ng, ad = (_gmean_at_step(kept[k], ITER_REF) for k in ("natgrad", "adam"))
            tail = (
                f"{ng:>10.2e} {ad:>10.2e} {ad / ng:>7.0f}x "
                f"{1e3 * _step_time(kept['natgrad'][0]):>9.1f} "
                f"{1e3 * _step_time(kept['adam'][0]):>11.1f}"
            )
        else:
            tail = f"{'':>10} {'':>10} {'':>8} {'':>9} {'':>11}"
        print(
            f"{c['name']:<12} {c['meta']['seed']:>5} "
            f"{np.median(dev[bulk]):>10.2e} {dev[bulk].max():>10.2e} {tail}"
        )
    print(f"\nseed ensemble (page 2), best MAE within {ITER_REF} iterations:")
    for name, runs in seeds.items():
        for key, (kept, dropped) in split_failures(runs).items():
            _report_ensemble(name, key, kept, dropped, ITER_REF)
    print(f"\nlong Adam ensemble (page 3), best MAE within {ITER_LONG} iterations:")
    for name, runs in long_seeds.items():
        kept, dropped = keep_drop(runs, ITER_LONG)
        _report_ensemble(name, "adam", kept, dropped, ITER_LONG)
        # the payoff line: 30x the iterations buys Adam this little over page 2's window
        short = _gmean_at_step(split_failures(seeds[name])["adam"][0], ITER_REF)
        print(
            f"{name:<12} {'':<8} gain over the first {ITER_REF} iterations: "
            f"{short / _gmean_at_step(kept, ITER_LONG):.1f}x  "
            f"({1e3 * _step_time(kept[0]):.1f} ms/it)"
        )


def _report_ensemble(name, key, kept, dropped, s_max):
    """One optimizer's seed spread inside a window, and which seeds the band dropped."""
    best = sorted(_at_step(r, s_max) for r in kept)
    drops = ",".join(str(r["seed"]) for r in dropped) or "-"
    print(
        f"{name:<12} {key:<8} n={len(kept):>2}/{len(kept) + len(dropped):<2} "
        f"gmean {_gmean_at_step(kept, s_max):.2e}  "
        f"best {best[0]:.2e}  worst {best[-1]:.2e}  dropped seeds: {drops}"
    )


def report_limits(cases):
    for c in cases:
        keep = c["y"] <= XLIM[1]  # the panels only show this window
        dev = np.abs(c["g"] / c["g_target"] - 1.0)[keep]
        qs = np.quantile(dev[dev > 0], [0.5, 0.9, 0.99, 1.0])
        clipped = np.mean((dev < DEV_YLIM[0]) | (dev > DEV_YLIM[1]))
        g = c["g"][keep]
        print(
            f"{c['name']:<12} dev q50/q90/q99/max = "
            + " ".join(f"{q:.2e}" for q in qs)
            + f"   outside DEV_YLIM: {clipped:.1%}   g max {g.max():.3f}"
        )


def _save(fig, file):
    """Fixed margins, no tight bbox -- both pages then share a page size and an axes rectangle."""
    fig.subplots_adjust(**MARGINS)
    fig.savefig(file, format="pdf")
    plt.close(fig)


# --- page 1: the distribution and its relative error -------------------------------------------


def plot_distribution(cases, file, *, show_target=False):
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
        ax_dev.plot(
            case["y"], np.abs(case["g"] / case["g_target"] - 1.0), color=case["color"], lw=LW
        )
    if show_target:  # off by default: at 1e-6 it sits invisibly on top of the learned curve
        for case in cases:
            ax.plot(case["y"], case["g_target"], **TARGET_STYLE)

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
    ax_dev.set_ylabel(r"$|g / g_\mathrm{target} - 1|$")
    ax_dev.set_yticks(DEV_YREF)  # the decade gridlines double as the only ticks that fit
    ax_dev.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    for yv in DEV_YREF:
        ax_dev.axhline(yv, color="k", ls="--", lw=0.5, zorder=0)
    ax.yaxis.set_label_coords(YLABEL_X, YLABEL_Y)
    ax_dev.yaxis.set_label_coords(YLABEL_X, YLABEL_Y_DEV)

    _save(fig, file)


# --- page 2: the pretrain loss history ----------------------------------------------------------


def plot_loss(cases, seeds, file):
    """Fit error vs iterations: natural gradient (solid) against a tuned Adam (dashed), each the
    geometric mean over independent seeds with a +-1 sigma band. The axis hides that the two steps
    cost differently -- see `summarize` for the per-step wall-clock."""
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for case in [c for c in cases if c["name"] in LOSS_CASES]:
        for key, style in (("adam", ADAM_STYLE), ("natgrad", {})):
            kept, _ = split_failures(seeds[case["name"]])[key]
            step, mean, lo, hi = band(kept)
            window = step <= ITER_REF
            ax.fill_between(
                step[window],
                lo[window],
                hi[window],
                color=case["color"],
                alpha=BAND_ALPHA,
                lw=0,
                zorder=1,
            )
            ax.plot(step[window], mean[window], color=case["color"], lw=LW, zorder=3, **style)
    for label, style in (("Adam", ADAM_STYLE), ("natural gradient", {})):
        ax.plot(
            [], [], color="0.35", lw=LW, label=label, **style
        )  # page 1 already keys the colours
    ax.set_yscale("log")
    ax.set_xlim(0, ITER_REF)
    ax.set_ylim(*MAE_YLIM)
    ax.set_xlabel("iteration")
    ax.set_ylabel(
        r"$\left\langle \left| g - g_\mathrm{target} \right| \right\rangle_{y \sim p(y)}$"
    )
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


# --- page 3: Adam alone, over a 100x longer window ----------------------------------------------


def plot_loss_long(cases, long_seeds, file):
    """Page 2's Adam arms alone, run out to ITER_LONG on page 2's axes: same geometric mean over
    seeds, same +-1 sigma band, same limits. Colours are page 1's, but with no second line style
    to key here the legend names the cases instead of the optimizers."""
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for case in [c for c in cases if c["name"] in LOSS_CASES]:
        kept, _ = keep_drop(long_seeds[case["name"]], ITER_LONG)
        step, mean, lo, hi = band(kept)
        window = step <= ITER_LONG
        ax.fill_between(
            step[window],
            lo[window],
            hi[window],
            color=case["color"],
            alpha=BAND_ALPHA,
            lw=0,
            zorder=1,
        )
        ax.plot(
            step[window],
            mean[window],
            color=case["color"],
            lw=LW,
            zorder=3,
            label=case["label"],
            **ADAM_STYLE,
        )
    ax.set_yscale("log")
    ax.set_xlim(0, ITER_LONG)
    ax.set_ylim(*MAE_YLIM)
    ax.set_xlabel("iteration")
    ax.set_ylabel(
        r"$\left\langle \left| g - g_\mathrm{target} \right| \right\rangle_{y \sim p(y)}$"
    )
    ax.yaxis.set_label_coords(YLABEL_X, 0.5)
    ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=8))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=2, integer=True))  # 0 / half / ITER_LONG
    # five digits centred on the last tick would run off the fixed right margin, so that one label
    # ends at its tick instead of straddling it
    ax.get_xticklabels()[-1].set_horizontalalignment("right")
    ax.set_title("Adam", pad=6)  # the whole page is one optimizer, so it goes above the axes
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
        "--target", action="store_true", help="overlay the analytic target (a visual test)"
    )
    ap.add_argument("--limits", action="store_true", help="print the quantiles behind the ylims")
    args = ap.parse_args()

    cases = load_all(args.npz_dir)
    seeds = {name: load_seeds(args.npz_dir, name) for name in LOSS_CASES}
    long_seeds = {name: load_long_seeds(args.npz_dir, name) for name in LOSS_CASES}
    check_consistency(cases)
    summarize(cases, seeds, long_seeds)
    if args.limits:
        report_limits(cases)

    path = os.path.join(args.out_dir, "equilibrium.pdf")
    with PdfPages(path) as file:
        plot_distribution(cases, file, show_target=args.target)
        plot_loss(cases, seeds, file)
        plot_loss_long(cases, long_seeds, file)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
