"""BEST Fig. 2 (right/massive panel): NBE's collision integral against the official BEST solver.

Reads this directory's npz (best_baseline.npz + beans_collision_*.npz, see experiments/best/
export.py for the format) and writes best_collision.pdf.
Run: venv/bin/python paper/best_collision.py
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
BASELINE_NAME = "best_baseline.npz"
ANALYTIC_NAME = "beans_collision_analytic.npz"
ANALYTIC_DENSE_NAME = "beans_collision_analytic_dense.npz"  # same curve, 300 pts, drawn as the line
ANALYTIC_FIT_NAME = "beans_collision_analytic_fit.npz"  # same quadrature on NBE's learned f
MC_GLOB = "beans_collision_n*.npz"
GRID_RTOL = 1e-12  # torch's 10**linspace and numpy's logspace differ by ~1 ulp
MC_PLOT_BUDGETS = (10**4, 10**6)  # the rest stay in the summary; more series only cost legibility
BIG_C_FRAC = 0.02  # summary mask: every ratio is meaningless near C's sign changes
# The ratio panels are cut to where the bulk of the points live, since the sign-change spikes would
# otherwise compress everything else into a band a few pixels tall. Re-tune with --limits.
TOP_YLIM = (1e-8, 1e-2)
RATIO_YLIM = (0.8, 1.2)
DEV_YLIM = (1e-4, 5e0)
SIGNED_HEADROOM = 1.7  # page 2's y-axis top, in units of max |C| -- room for the legend
XLABEL = r"$y$"
YLABEL_X = -0.17  # shared x-offset of all three y-labels, in axes coordinates
# Blue/orange stays separable under both deuteranopia and greyscale and neither competes with the
# red reference; NBE's budgets are one hue at two lightnesses so they read as a ladder.
NBE_COLORS = ("#8CC5E3", "#0B4F8A")
BEST_COLOR = "#E8820C"
MARKER_SIZE = 3.4
TRUE_STYLE = dict(color="red", lw=1.2, ls="-", zorder=5)

# House style, shared with project13-guide/tagging-guide/scaling/plot.py. Needs a LaTeX install with
# mathdesign/Charter; no fallback on purpose, since a silent font substitution would produce a
# figure that no longer matches the rest of the paper.
FONTSIZE = 15
FIGSIZE = (5.5, 6.5)
# Fixed margins and no bbox_inches="tight": tight cropping sizes each page to its own labels, so two
# pages set side by side would come out different widths with misaligned axes. best_evolution.py
# repeats PAGE/MARGINS verbatim to sit next to page 1.
PAGE = (FIGSIZE[0], 0.7 * FIGSIZE[1])
MARGINS = dict(left=0.185, right=0.98, top=0.96, bottom=0.15)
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


def load_curve(path, name, label=""):
    d = np.load(path)
    return dict(
        p=d["p"],
        C=d["C"],
        C_std=d["C_std"] if "C_std" in d.files else None,
        meta=json.loads(str(d["meta"])),
        name=name,
        label=label,
    )


def _names(prefix, budget, symbol=r"N_\mathrm{s}"):
    """(plain name for stdout, LaTeX label for the legend). The symbol differs per solver on
    purpose: the two budgets are not the same quantity, see `_budgets`."""
    k = np.log10(budget)
    exact = abs(k - round(k)) < 1e-9
    plain = f"1e{int(round(k))}" if exact else f"{budget:.3g}"
    power = f"10^{{{int(round(k))}}}" if exact else f"{budget:.3g}"
    return f"{prefix} {plain}", rf"{prefix} ${symbol} = {power}$"


def load_all(npz_dir):
    """(best, analytic, mc), mc sorted by the budget in meta -- never by filename, which only sorts
    correctly by accident. `analytic` carries the dense drawing copy and the learned-f copy."""
    best = load_curve(os.path.join(npz_dir, BASELINE_NAME), "BEST")
    best["name"], best["label"] = _names("BEST", best["meta"]["neval"], symbol=r"N_\mathrm{eval}")
    analytic = load_curve(
        os.path.join(npz_dir, ANALYTIC_NAME), "semi-analytical", "semi-analytical"
    )
    analytic["dense"] = load_curve(os.path.join(npz_dir, ANALYTIC_DENSE_NAME), "dense")
    # not a reference: the quantity NBE's MC is unbiased for. Reported in `summarize`, never drawn.
    analytic["fit"] = load_curve(os.path.join(npz_dir, ANALYTIC_FIT_NAME), "C[f_fit]")
    paths = sorted(glob.glob(os.path.join(npz_dir, MC_GLOB)))
    if not paths:
        raise FileNotFoundError(f"no {MC_GLOB} in {npz_dir}")
    mc = sorted((load_curve(p, "") for p in paths), key=lambda c: c["meta"]["nsamples"])
    for c in mc:
        c["name"], c["label"] = _names("NBE", c["meta"]["nsamples"])
    return best, analytic, mc


def check_consistency(best, analytic, mc):
    """Hard-error rather than plot a mixed set: a grid mismatch means the two sides drifted apart,
    and mixed run names mean a stale npz from an earlier, longer nsamples list is still around."""
    for c in [best, analytic["fit"]] + mc:
        if not np.allclose(c["p"], analytic["p"], rtol=GRID_RTOL, atol=0.0):
            raise ValueError(
                f"grid mismatch: {c['name']} vs semi-analytical "
                f"(max |dp| = {np.abs(c['p'] - analytic['p']).max():.3e}). Re-run one side; "
                "this script must not interpolate."
            )
    runs = {c["meta"]["run_name"] for c in [analytic, analytic["dense"], analytic["fit"]] + mc}
    if len(runs) > 1:
        raise ValueError(f"beans npz files come from different runs: {sorted(runs)}")
    dense = analytic["dense"]["p"]  # off-grid by design, so only its span has to agree
    if not np.allclose(dense[[0, -1]], analytic["p"][[0, -1]], rtol=GRID_RTOL, atol=0.0):
        raise ValueError("the dense semi-analytical curve spans a different range than the grid")


def _sign_change(p, C):
    """p of each sign change of C, linearly interpolated in log p."""
    i = np.nonzero(C[:-1] * C[1:] < 0)[0]
    w = C[i] / (C[i] - C[i + 1])
    return 10 ** (np.log10(p[i]) + w * (np.log10(p[i + 1]) - np.log10(p[i])))


def _series(mc, best):
    """(curve, style) in drawing order. One marker shape and size for every solver, so the eye
    separates them by colour and fill alone; BEST is hollow and drawn last to stay readable where
    it lands on top of NBE."""
    styles = [
        (c, dict(fmt="o", ms=MARKER_SIZE, lw=0.6, alpha=0.9, color=NBE_COLORS[i % len(NBE_COLORS)]))
        for i, c in enumerate(mc)
    ]
    best_style = dict(fmt="o", ms=MARKER_SIZE, mfc="none", mew=0.9, lw=0.6, alpha=0.9)
    return styles + [(best, dict(best_style, color=BEST_COLOR))]


def _budgets(best, mc):
    """(curve, samples per momentum point). BEST's is 4*neval: Vegas' neval is per iteration
    (nitn=2) and per integrator (gain and loss are separate), against N_s for NBE, which forms both
    from a single draw. Even 4x is not an equivalence -- BEST integrates 6-D with a Gaussian energy
    delta, NBE 5-D with exact 4-momentum conservation, and both samplers are adaptive."""
    return [(c, float(c["meta"]["nsamples"])) for c in mc] + [
        (best, 4.0 * float(best["meta"]["neval"]))
    ]


def _legend(ax, analytic_handle, analytic_label, loc="lower left"):
    """Legend order = the true rate, then BEST, then NBE's ladder -- neither the plotting order nor
    matplotlib's default."""
    handles, labels = ax.get_legend_handles_labels()
    order = [len(handles) - 1] + list(range(len(handles) - 1))  # BEST is drawn last
    ax.legend(
        [analytic_handle] + [handles[i] for i in order],
        [analytic_label] + [labels[i] for i in order],
        loc=loc,
        frameon=False,
        handlelength=0.5,
        handletextpad=0.3,
        labelspacing=0.25,
        borderpad=0.2,
        borderaxespad=0.3,
    )


def _save(fig, file):
    fig.subplots_adjust(**MARGINS)
    fig.savefig(file, format="pdf")
    plt.close(fig)


def plot_collision(best, analytic, mc, file):
    fig, (ax, ax_ratio, ax_logratio) = plt.subplots(
        3,
        1,
        figsize=PAGE,
        sharex=True,
        height_ratios=[1.7, 1, 1],
        gridspec_kw={"hspace": 0.0},  # panels share edges; the locators below keep labels apart
    )
    for curve, style in _series(mc, best):
        # on a log axis a 1-sigma bar spanning zero has no lower end; draw the upper half only there
        lower = np.where(curve["C_std"] < np.abs(curve["C"]), curve["C_std"], 0.0)
        ax.errorbar(
            curve["p"],
            np.abs(curve["C"]),
            yerr=[lower, curve["C_std"]],
            label=curve["label"],
            **style,
        )
        ratio = curve["C"] / analytic["C"]
        ratio_err = curve["C_std"] / np.abs(analytic["C"])
        ax_ratio.errorbar(curve["p"], ratio, yerr=ratio_err, **style)
        dev = np.abs(ratio - 1.0)
        ax_logratio.errorbar(
            curve["p"], dev, yerr=[np.where(ratio_err < dev, ratio_err, 0.0), ratio_err], **style
        )

    # after the markers, which would otherwise bury it
    (line,) = ax.plot(analytic["dense"]["p"], np.abs(analytic["dense"]["C"]), **TRUE_STYLE)
    for axis in (ax, ax_ratio, ax_logratio):
        for z in _sign_change(analytic["dense"]["p"], analytic["dense"]["C"]):
            axis.axvline(z, color="0.7", lw=0.5, ls=":", zorder=0)  # C = 0: every ratio diverges
        axis.yaxis.set_label_coords(YLABEL_X, 0.5)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(*TOP_YLIM)
    ax.set_ylabel(r"$|C[f](y)|$")
    ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=6))
    # |C| is flat near its maximum out to y ~ 2 and then falls off the panel, leaving the bottom
    # left as the only region large enough for labels this wide
    _legend(ax, line, analytic["label"], loc="lower left")

    # in ratio space the reference IS the true rate, so it keeps the red line rather than a rule
    ax_ratio.axhline(1.0, color=TRUE_STYLE["color"], lw=TRUE_STYLE["lw"], zorder=5)
    ax_ratio.set_ylim(*RATIO_YLIM)
    ax_ratio.set_ylabel(r"$C / C_\mathrm{true}$")
    # prune both ends: at hspace=0 an edge tick label collides with the neighbouring panel's
    ax_ratio.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))

    ax_logratio.set_yscale("log")
    ax_logratio.set_ylim(*DEV_YLIM)
    ax_logratio.set_xlabel(XLABEL)
    ax_logratio.set_ylabel(r"$|\Delta C| / C_\mathrm{true}$")
    ax_logratio.yaxis.set_major_locator(LogLocator(base=10.0, numticks=4))

    _save(fig, file)


def plot_signed(best, analytic, mc, file):
    """The signed rate on a linear axis: the log-|C| page hides both scale and direction."""
    fig, ax = plt.subplots(figsize=(PAGE[0], 4.5))
    for curve, style in _series(mc, best):
        ax.errorbar(curve["p"], curve["C"], yerr=curve["C_std"], label=curve["label"], **style)
    (line,) = ax.plot(analytic["dense"]["p"], analytic["dense"]["C"], **TRUE_STYLE)
    ax.axhline(0.0, color="k", lw=0.5, ls="--")  # a genuine zero, not the reference curve
    ax.set_xscale("log")
    ax.set_xlabel(XLABEL)
    ax.set_ylabel(r"$C[f](y)$")
    ax.yaxis.set_label_coords(YLABEL_X, 0.5)
    # C is flat near its maximum across the whole left half, so the legend only fits inside the axes
    # if there is headroom opened above the peak for it
    ax.set_ylim(top=SIGNED_HEADROOM * np.abs(analytic["dense"]["C"]).max())
    _legend(ax, line, analytic["label"], loc="upper right")
    _save(fig, file)


def _moment(y, f):
    """int y^2 f dy -- the measure every physical moment of C carries, so the tail (where |C| is
    1e-11 of its peak) counts for nothing."""
    return np.trapezoid(y**2 * f, y)


def _rms(v):
    return np.sqrt((v**2).mean())


def summarize(best, analytic, mc):
    """One row per solver; also appends sigma_bar to each legend label, so call before plotting.

    sigma_bar = int y^2 sigma_C dy / int y^2 |C_true| dy is the statistical error on the
    moment-weighted rate AT THE BUDGET ACTUALLY RUN, which is what compares two solvers;
    sqrt(N)*sigma_bar removes the budget and compares the sampling schemes alone. err/quoted is the
    same functional applied to the actual deviation, over sqrt(2/pi) = mean |x| of a unit normal: 1
    when the scatter is Gaussian, unbiased and correctly sized, growing once a systematic dominates.
    The two pull columns split each residual, since NBE's MC is unbiased for C[f_fit] and not for
    C_true: a column near 1 is MC-limited, one that grows with budget is limited by its own f.
    """
    y, C_true, fit = analytic["p"], analytic["C"], analytic["fit"]
    big = np.abs(C_true) > BIG_C_FRAC * np.abs(C_true).max()
    den = _moment(y, np.abs(C_true))
    print(f"{big.sum()} of {big.size} points with |C| > {BIG_C_FRAC:.0%} of max\n")
    print(
        f"{'series':>12} {'N/point':>9} {'sigma_bar':>10} {'sqrt(N)*sb':>11} {'err/quoted':>11}"
        f" {'pull/C_true':>12} {'pull/C_fit':>11} {'med|C/C_true-1|':>16}"
    )
    for curve, n in _budgets(best, mc):
        sb = _moment(y, curve["C_std"]) / den
        honesty = _moment(y, np.abs(curve["C"] - C_true)) / _moment(y, curve["C_std"])
        print(
            f"{curve['name']:>12} {n:9.0e} {sb:10.2%} {np.sqrt(n) * sb:11.1f}"
            f" {honesty / np.sqrt(2 / np.pi):11.2f}"
            f" {_rms((curve['C'][big] - C_true[big]) / curve['C_std'][big]):12.2f}"
            f" {_rms((curve['C'][big] - fit['C'][big]) / curve['C_std'][big]):11.2f}"
            f" {np.median(np.abs(curve['C'][big] / C_true[big] - 1.0)):16.4f}"
        )
        curve["label"] += rf", $\bar\sigma = {sb:.1%}$".replace("%", r"\%")

    bias = fit["C"][big] / C_true[big] - 1.0
    print(
        f"\nNBE fit error in C, C[f_fit]/C_true - 1: rms {_rms(bias):.2%}, max |.| "
        f"{np.abs(bias).max():.2%} at y = {y[big][np.abs(bias).argmax()]:.3f} "
        f"(pretrain rel L2 = {analytic['meta']['pretrain_rel_l2']:.2e})"
    )
    finest = mc[-1]
    pull = (finest["C"][big] - best["C"][big]) / np.hypot(finest["C_std"][big], best["C_std"][big])
    print(
        f"{finest['name']} vs {best['name']}: median pull {np.median(pull):+.2f}, |pull| < 1 for "
        f"{np.mean(np.abs(pull) < 1):.0%}, < 2 for {np.mean(np.abs(pull) < 2):.0%} of points"
    )


def report_limits(best, analytic, mc):
    """Quantiles behind RATIO_YLIM/DEV_YLIM (--limits). The fraction outside is the number to watch:
    clipping the sign-change spikes is the point, clipping honest points is not."""
    print("\n      series   ratio q05    q50    q95   outside RATIO_YLIM   outside DEV_YLIM")
    for curve in mc + [best]:
        ratio = curve["C"] / analytic["C"]
        dev = np.abs(ratio - 1.0)
        lo, hi = np.quantile(ratio, [0.05, 0.95])
        out_r = np.mean((ratio < RATIO_YLIM[0]) | (ratio > RATIO_YLIM[1]))
        out_d = np.mean((dev < DEV_YLIM[0]) | (dev > DEV_YLIM[1]))
        print(
            f"{curve['name']:>12} {lo:7.3f} {np.median(ratio):6.3f} {hi:6.3f} "
            f"{out_r:16.1%} {out_d:18.1%}"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz-dir", default=HERE)
    ap.add_argument("--out-dir", default=HERE)
    ap.add_argument("--limits", action="store_true", help="print the quantiles behind the ylims")
    args = ap.parse_args()

    best, analytic, mc = load_all(args.npz_dir)
    check_consistency(best, analytic, mc)
    summarize(best, analytic, mc)
    if args.limits:
        report_limits(best, analytic, mc)

    plotted = [c for c in mc if c["meta"]["nsamples"] in MC_PLOT_BUDGETS]
    path = os.path.join(args.out_dir, "best_collision.pdf")
    with PdfPages(path) as file:
        plot_collision(best, analytic, plotted, file)
        plot_signed(best, analytic, plotted, file)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
