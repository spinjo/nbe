"""BEST Fig. 2 (right/massive panel): NBE's collision integral against the official BEST solver.

Both pages plot R = y^2 C_{phiphi->phiphi}[f](y), the rate as it enters the Boltzmann equation's
moments, over a ratio and a relative-deviation panel against the semi-analytical R. They differ only
in the top panel: page 1 is linear R, page 2 log |R|.

Reads this directory's npz (best_baseline.npz + beans_collision_*.npz, see experiments/best/
export.py for the format) and writes best_collision.pdf plus best_collision.txt, the console tables
behind it. The txt also carries the 2->3 (phi phi <-> phi phi phi) block, which has no figure. The
precision meter both blocks quote, sigma_bar, is each series' own MC error over its own rate, so it
needs no reference curve and reads the same on both processes -- see `_sigma_bar`.

NBE runs at one budget in two sampling modes: plain phase-space sampling and the same budget drawn
through the trained MadNIS flow (`beans_collision_madnis_*`, the same config re-run with madnis on;
paper/collision_runs.sh does both legs). Both are unbiased for the same integral, so the pair reads
as a precision ladder at fixed N: what the flow buys is entirely in sigma_bar.
Run: venv/bin/python paper/best_collision.py
"""

import argparse
import contextlib
import glob
import io
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.ticker import LogLocator  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BASELINE_NAME = "best_baseline.npz"
ANALYTIC_NAME = "beans_collision_analytic.npz"
ANALYTIC_DENSE_NAME = "beans_collision_analytic_dense.npz"  # same curve, 300 pts, drawn as the line
ANALYTIC_FIT_NAME = "beans_collision_analytic_fit.npz"  # same quadrature on NBE's learned f
MC_GLOB = "beans_collision_n*.npz"
MADNIS_GLOB = "beans_collision_madnis_n*.npz"  # same budgets, drawn through the trained flow
# the 2->3 companion set: same format, no analytic curve, reported in the txt only (no figure)
BASELINE_2TO3_NAME = "best_baseline_2to3.npz"
MC_2TO3_GLOB = "beans_collision_2to3_n*.npz"
MC_2TO3_MADNIS_GLOB = "beans_collision_2to3_madnis_n*.npz"
NBE_PREFIX = "NBE"
MADNIS_PREFIX = "NBE+MadNIS"
# what a MadNIS curve must share with the plain run whose reference curves it is measured against:
# the physical system, the grid, and -- since pull/C_fit divides by the plain run's analytic_fit --
# the learned f itself. The two runs are separate processes at the same seed, so these are equal by
# construction; a mismatch means one side moved and the accuracy columns compare across systems.
MADNIS_META_KEYS = (
    "mass",
    "coupling",
    "p_min",
    "p_max",
    "n_grid",
    "f0",
    "M_squared",
    "pretrain_rel_l2",
)
TXT_NAME = "best_collision.txt"
GRID_RTOL = 1e-12  # torch's 10**linspace and numpy's logspace differ by ~1 ulp
BIG_C_FRAC = 0.02  # summary mask: every ratio is meaningless near R's sign changes
HEIGHTS = (2.6, 1, 1)  # best_evolution.py repeats these, so the two figures line up side by side
# |R| spans two decades; the decades below it are bought for the legend, which is opaque and would
# otherwise hide the rising left flank it sits on.
TOP_YLIM = (1e-5, 1e1)
# The linear panel's y-axis, in units of max |R|. The curve needs the top; everything below R = 0 on
# the left is empty, so the axis is extended down until the legend fits into that block untouched --
# clear of the negative lobe, which the opaque patch would otherwise cover.
LINEAR_YLIM = (-1.29, 1.15)
LINEAR_YTICKS = (-2.0, 0.0, 2.0)  # only where the curve lives; the block below is the legend's
BUDGET_NOTE_POS = (0.98, 0.05)  # axes coords; the bottom-right corner both pages leave empty
PROCESS_NOTE_POS = (0.03, 0.95)  # axes coords; the top-left corner, above the rising left flank
# The ratio panels are cut to where the bulk of the points live, since the sign-change spikes would
# otherwise compress everything else into a band a few pixels tall. Re-tune with --limits.
RATIO_YLIM = (0.8, 1.2)
RATIO_YTICKS = (0.9, 1.0, 1.1)  # explicit, so the guide rules below cannot drift off the labels
DEV_YLIM = (3e-5, 5e0)  # the flow's deviations run a decade under the plain sampler's
DEV_YTICKS = (1e-3, 1e-1)  # every decade labelled is unreadable in a panel this short
# The labelled ticks of the two short panels, drawn as rules: a panel a few lines tall has no room
# for a reader to walk a deviation back to its axis. Behind the data, like the sign-change rules.
GUIDE_STYLE = dict(color="k", lw=0.5, ls="--", zorder=0)
XLABEL = r"$y$"
# R is defined on the panel that plots it, so the ratio panels below can just say R. The 10^3 keeps
# the linear tick labels to one digit. The label says bare C; the process it stands for is named
# once, in the top panel's top-left corner (PROCESS_NOTE), where a subscripted label would come out
# taller than the panel it belongs to.
R_SCALE = 1e3
PROCESS_NOTE = r"$\phi\phi \to \phi\phi$"
LINEAR_YLABEL = r"$R = 10^3 \, y^2 \, C[f]$"
LOG_YLABEL = r"$|R| = 10^3 \, y^2 \, |C[f]|$"
YLABEL_X = -0.17  # shared x-offset of all three y-labels, in axes coordinates
# Blue/orange stays separable under both deuteranopia and greyscale and neither competes with the
# red reference; NBE's two sampling modes are one hue at two lightnesses so they read as a ladder --
# light is the noisier one, plain sampling, and dark the flow, as when the ladder was two budgets.
NBE_COLORS = ("#8CC5E3", "#0B4F8A")
BEST_COLOR = "#E8820C"
MARKER_SIZE = 3.4
TRUE_STYLE = dict(color="red", lw=1.2, ls="-", zorder=5)
LEGEND_ALPHA = 1.0  # opaque: a translucent patch washes the colours out wherever it lands, so both
# panels buy the legend its own empty block instead (TOP_YLIM / LINEAR_YLIM)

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


def _names(prefix, budget):
    """(plain name for stdout, LaTeX label for the legend). Both solvers' budgets are labelled N_s,
    the number each was asked for; what that buys is not the same on both sides, which is what the
    console table's N/point column reports -- see `_budgets`."""
    k = np.log10(budget)
    exact = abs(k - round(k)) < 1e-9
    plain = f"1e{int(round(k))}" if exact else f"{budget:.3g}"
    power = f"10^{{{int(round(k))}}}" if exact else f"{budget:.3g}"
    return (
        f"{prefix} {plain}",
        rf"{prefix} $N_\mathrm{{s}} = {power}$",
        rf"$N_\mathrm{{s}} = {power}$",
    )


def _fold_common_budget(best, mc):
    """Every series at one budget -> say it once, in the panel's corner, and leave the entries as
    bare names: the legend is then narrow enough to sit above the negative lobe instead of over it.
    Returns that corner note, or None when the budgets differ and each entry has to carry its own.
    The console table is untouched either way -- `name` always keeps the budget."""
    budgets = {int(best["meta"]["neval"])} | {int(c["meta"]["nsamples"]) for c in mc}
    if len(budgets) > 1:
        return None
    for c in [*mc, best]:
        c["label"] = c["prefix"]
    return best["budget_label"]


def _load_mc(npz_dir, pattern, prefix):
    """One NBE sampling mode's curves, sorted by the budget in meta -- never by filename, which only
    sorts correctly by accident. `madnis` tags the flow-sampled set, which the checks treat apart."""
    paths = sorted(glob.glob(os.path.join(npz_dir, pattern)))
    if not paths:
        raise FileNotFoundError(f"no {pattern} in {npz_dir}; run paper/collision_runs.sh")
    mc = sorted((load_curve(p, "") for p in paths), key=lambda c: c["meta"]["nsamples"])
    for c in mc:
        c["name"], c["label"], c["budget_label"] = _names(prefix, c["meta"]["nsamples"])
        c["prefix"], c["madnis"] = prefix, prefix == MADNIS_PREFIX
    return mc


def load_all(npz_dir):
    """(best, analytic, mc), plain NBE first and MadNIS after it -- that order is the drawing order,
    which `_legend` turns into the legend's ladder. `analytic` carries the dense drawing copy and the
    learned-f copy."""
    best = load_curve(os.path.join(npz_dir, BASELINE_NAME), "BEST")
    best["name"], best["label"], best["budget_label"] = _names("BEST", best["meta"]["neval"])
    best["prefix"] = "BEST"
    analytic = load_curve(
        os.path.join(npz_dir, ANALYTIC_NAME), "semi-analytical", "semi-analytical"
    )
    analytic["dense"] = load_curve(os.path.join(npz_dir, ANALYTIC_DENSE_NAME), "dense")
    # not a reference: the quantity NBE's MC is unbiased for. Reported in `summarize`, never drawn.
    analytic["fit"] = load_curve(os.path.join(npz_dir, ANALYTIC_FIT_NAME), "C[f_fit]")
    mc = _load_mc(npz_dir, MC_GLOB, NBE_PREFIX) + _load_mc(npz_dir, MADNIS_GLOB, MADNIS_PREFIX)
    best["budget_note"] = _fold_common_budget(best, mc)
    return best, analytic, mc


def load_2to3(npz_dir):
    """(best, mc) for phi phi <-> phi phi phi, or None when the set has not been produced. Same
    format and same grid as the 2->2 set; there is no analytic curve, since experiments/best/
    analytic.py implements the Sec IV benchmark for 2->2 only."""
    baseline = os.path.join(npz_dir, BASELINE_2TO3_NAME)
    if not os.path.exists(baseline) or not glob.glob(os.path.join(npz_dir, MC_2TO3_GLOB)):
        return None
    best = load_curve(baseline, "BEST")
    best["name"], best["label"], best["budget_label"] = _names("BEST", best["meta"]["neval"])
    best["prefix"] = "BEST"
    plain = _load_mc(npz_dir, MC_2TO3_GLOB, NBE_PREFIX)
    mc = plain + _load_mc(npz_dir, MC_2TO3_MADNIS_GLOB, MADNIS_PREFIX)
    grid = plain[-1]  # the finest plain NBE curve is the grid every other one must land on
    for c in mc + [best]:
        if not np.allclose(c["p"], grid["p"], rtol=GRID_RTOL, atol=0.0):
            raise ValueError(f"2->3 grid mismatch: {c['name']} vs {grid['name']}")
    runs = {c["meta"]["run_name"] for c in plain}  # the MadNIS curves are a separate run by design
    if len(runs) > 1:
        raise ValueError(f"2->3 beans npz files come from different runs: {sorted(runs)}")
    _check_madnis_meta(mc, plain[-1]["meta"], "2->3 ")
    return best, mc


def _check_madnis_meta(mc, reference_meta, tag=""):
    """The MadNIS curves come from their own run, so the run-name check cannot cover them; this is
    what has to hold instead. Floats are compared tightly rather than exactly: the two runs execute
    the same pretrain at the same seed, so anything beyond round-off means they diverged."""
    for c in mc:
        if not c["madnis"]:
            continue
        for key in MADNIS_META_KEYS:
            mine, ref = c["meta"][key], reference_meta[key]
            same = (
                np.isclose(mine, ref, rtol=1e-9, atol=0.0)
                if isinstance(ref, float)
                else mine == ref
            )
            if not same:
                raise ValueError(
                    f"{tag}{c['name']} was produced against a different system than the plain NBE "
                    f"run: {key} = {mine!r} vs {ref!r}. Re-run both legs of "
                    "paper/collision_runs.sh at the same seed."
                )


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
    plain = [c for c in mc if not c["madnis"]]
    runs = {c["meta"]["run_name"] for c in [analytic, analytic["dense"], analytic["fit"]] + plain}
    if len(runs) > 1:
        raise ValueError(f"beans npz files come from different runs: {sorted(runs)}")
    _check_madnis_meta(mc, analytic["meta"])
    dense = analytic["dense"]["p"]  # off-grid by design, so only its span has to agree
    if not np.allclose(dense[[0, -1]], analytic["p"][[0, -1]], rtol=GRID_RTOL, atol=0.0):
        raise ValueError("the dense semi-analytical curve spans a different range than the grid")


def _sign_change(p, C):
    """p of each sign change of C, linearly interpolated in log p."""
    i = np.nonzero(C[:-1] * C[1:] < 0)[0]
    w = C[i] / (C[i] - C[i + 1])
    return 10 ** (np.log10(p[i]) + w * (np.log10(p[i + 1]) - np.log10(p[i])))


def _weighted(curve):
    """(R, sigma_R). y^2 is the measure the Boltzmann equation carries, so the weighted rate is what
    every moment of C integrates; plain |C| overstates the small-y end, which contributes nothing.
    The ratio panels are unweighted -- both y^2 and R_SCALE cancel there."""
    w = R_SCALE * curve["p"] ** 2
    return w * curve["C"], None if curve["C_std"] is None else w * curve["C_std"]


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
    """(curve, samples per momentum point). Not the legend's N_s: BEST's is `neval` times its own
    `vegas_integrals_per_point`, since Vegas' neval is per iteration (nitn=2) and per integrator
    (gain and loss are separate, and 2->3 runs two observed-particle slots on top of that), while
    NBE forms every piece from a single draw -- 4x on 2->2, 8x on 2->3. Even that is not an
    equivalence: BEST integrates with a Gaussian energy delta, NBE with exact 4-momentum
    conservation in one dimension less, and both samplers are adaptive."""
    per_point = float(best["meta"]["vegas_integrals_per_point"]) * float(best["meta"]["neval"])
    # nsamples_drawn, not nsamples: a budget that is not a multiple of collision.nsamples is rounded
    # UP to a whole chunk (_eval_collision), so the requested number the npz is NAMED for can undercount
    # the draw by a chunk -- and sqrt(N)*sigma_bar would inherit the error
    return [(c, float(c["meta"]["nsamples_drawn"])) for c in mc] + [(best, per_point)]


def _legend(ax, analytic_handle, analytic_label, loc="lower left", bbox_to_anchor=None):
    """Legend order = the true rate, then BEST, then NBE's ladder -- neither the plotting order nor
    matplotlib's default. The patch is white and translucent, so on page 1 the curve stays readable
    under the labels instead of the panel being stretched to make room beside it."""
    handles, labels = ax.get_legend_handles_labels()
    order = [len(handles) - 1] + list(range(len(handles) - 1))  # BEST is drawn last
    legend = ax.legend(
        [analytic_handle] + [handles[i] for i in order],
        [analytic_label] + [labels[i] for i in order],
        loc=loc,
        bbox_to_anchor=bbox_to_anchor,
        facecolor="white",
        edgecolor="none",
        framealpha=LEGEND_ALPHA,
        handlelength=0.5,
        handletextpad=0.3,
        labelspacing=0.25,
        borderpad=0.2,
        borderaxespad=0.3,
    )
    legend.set_zorder(10)  # above TRUE_STYLE, which the patch has to dim like everything else


def _save(fig, file):
    fig.subplots_adjust(**MARGINS)
    fig.savefig(file, format="pdf")
    plt.close(fig)


def plot_collision(best, analytic, mc, file, log):
    """Both pages: the rate over R_true and over |Delta R| / R_true, under R itself.

    The two differ only in that top panel. Linear R is the honest one -- it shows the sign and the
    relative size of the three lobes, which is what the reader is after -- so it leads. Log |R| is
    the same data over five decades: it resolves the tails and the sign changes, which the linear
    axis flattens onto the zero line."""
    fig, (ax, ax_ratio, ax_logratio) = plt.subplots(
        3,
        1,
        figsize=PAGE,
        sharex=True,
        height_ratios=HEIGHTS,  # the top panel carries the legend, the ratio panels a band
        gridspec_kw={"hspace": 0.0},  # panels share edges; the locators below keep labels apart
    )
    for curve, style in _series(mc, best):
        R, sigma = _weighted(curve)
        if log:
            # on a log axis a 1-sigma bar spanning zero has no lower end; draw its upper half only
            lower = np.where(sigma < np.abs(R), sigma, 0.0)
            ax.errorbar(curve["p"], np.abs(R), yerr=[lower, sigma], label=curve["label"], **style)
        else:
            ax.errorbar(curve["p"], R, yerr=sigma, label=curve["label"], **style)
        ratio = curve["C"] / analytic["C"]
        ratio_err = curve["C_std"] / np.abs(analytic["C"])
        ax_ratio.errorbar(curve["p"], ratio, yerr=ratio_err, **style)
        dev = np.abs(ratio - 1.0)
        ax_logratio.errorbar(
            curve["p"], dev, yerr=[np.where(ratio_err < dev, ratio_err, 0.0), ratio_err], **style
        )

    # after the markers, which would otherwise bury it
    dense_R, _ = _weighted(analytic["dense"])
    (line,) = ax.plot(analytic["dense"]["p"], np.abs(dense_R) if log else dense_R, **TRUE_STYLE)
    for axis in (ax, ax_ratio, ax_logratio):
        axis.yaxis.set_label_coords(YLABEL_X, 0.5)
    # only on the ratio panels, where R = 0 is why the points scatter; the top panel shows the sign
    # changes itself and a rule there would just be a second way of saying so
    for axis in (ax_ratio, ax_logratio):
        for z in _sign_change(analytic["dense"]["p"], analytic["dense"]["C"]):
            axis.axvline(z, color="0.7", lw=0.5, ls=":", zorder=0)

    ax.set_xscale("log")
    if log:
        ax.set_yscale("log")
        ax.set_ylim(*TOP_YLIM)
        ax.set_ylabel(LOG_YLABEL)
        ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=5))
        # the patch clears every feature: both humps sit above it and the sign-change spikes are cut
        # at its top edge, one point deep -- the same points the old, shallower axis cropped anyway
    else:
        ax.axhline(0.0, color="k", lw=0.5, ls="--")  # a genuine zero, not the reference curve
        ax.set_ylim(*(np.array(LINEAR_YLIM) * np.abs(dense_R).max()))
        ax.set_ylabel(LINEAR_YLABEL)
        ax.set_yticks(LINEAR_YTICKS)  # a locator would label the legend's empty block too
    if log:
        _legend(ax, line, analytic["label"], loc="lower left")
    else:
        # centred in the block below R = 0 that LINEAR_YLIM buys, rather than pinned to its bottom
        zero = -LINEAR_YLIM[0] / (LINEAR_YLIM[1] - LINEAR_YLIM[0])
        _legend(ax, line, analytic["label"], loc="center left", bbox_to_anchor=(0.0, 0.5 * zero))
    ax.text(*PROCESS_NOTE_POS, PROCESS_NOTE, transform=ax.transAxes, ha="left", va="top")
    if best["budget_note"]:  # the budget the entries no longer carry, in the empty bottom-right
        ax.text(
            *BUDGET_NOTE_POS,
            best["budget_note"],
            transform=ax.transAxes,
            ha="right",
            va="bottom",
        )

    # in ratio space the reference IS the true rate, so it keeps the red line rather than a rule
    ax_ratio.axhline(1.0, color=TRUE_STYLE["color"], lw=TRUE_STYLE["lw"], zorder=5)
    ax_ratio.set_ylim(*RATIO_YLIM)
    ax_ratio.set_ylabel(r"$R / R_\mathrm{true}$")
    # ticks are set rather than located: at hspace=0 an edge tick label collides with the
    # neighbouring panel's, and these three sit clear of both edges
    ax_ratio.set_yticks(RATIO_YTICKS)
    for level in RATIO_YTICKS:
        if level != 1.0:  # 1.0 is the red reference above, not a guide
            ax_ratio.axhline(level, **GUIDE_STYLE)

    ax_logratio.set_yscale("log")
    ax_logratio.set_ylim(*DEV_YLIM)
    ax_logratio.set_xlabel(XLABEL)
    ax_logratio.set_ylabel(r"$|\Delta R| / R_\mathrm{true}$")
    ax_logratio.set_yticks(DEV_YTICKS)
    for level in DEV_YTICKS:
        ax_logratio.axhline(level, **GUIDE_STYLE)

    _save(fig, file)


def _moment(y, f):
    """int y^2 f dy -- the measure every physical moment of C carries, so the tail (where |C| is
    1e-11 of its peak) counts for nothing."""
    return np.trapezoid(y**2 * f, y)


def _rms(v):
    return np.sqrt((v**2).mean())


def _sigma_bar(curve):
    """int y^2 sigma_C dy / int y^2 |C| dy: the curve's own MC error on the moment-weighted rate,
    as a fraction of the rate itself. Both numerator and denominator come from the series being
    measured, so this is the one precision number every solver can quote for every process -- 2->3
    has no semi-analytical C_true to normalize by, and 2->2 does not need one.

    The denominator is |C| rather than C because the rate changes sign; that also makes it pick up
    |noise| where C ~ 0, which understates sigma_bar at coarse budgets. Measured against the finest
    NBE curve as a common denominator, the effect is -2.7% relative on the noisiest series here
    (NBE 1e3, sigma_bar = 12.6%) and under 1% on every other, i.e. below the displayed precision.
    On 2->2, where C_true exists, normalizing by it instead moves every entry by <0.6% relative."""
    return _moment(curve["p"], curve["C_std"]) / _moment(curve["p"], np.abs(curve["C"]))


def _pct(x):
    """One digit is enough down to a percent; below it the legend would round the flow's sigma_bar
    into the plain sampler's."""
    return f"{x:.1%}" if x >= 0.01 else f"{x:.2%}"


def _pull_line(mc, best, mask):
    """One line comparing the most precise NBE series with BEST, in units of the two quoted errors
    in quadrature. Needs no reference curve, so it is the same statement on both processes. `mask`
    restricts it to the sizable points, where the two solvers disagreeing would mean something."""
    precise = mc[-1]  # the ladder ends at the most precise NBE series, the flow-sampled one
    pull = (precise["C"][mask] - best["C"][mask]) / np.hypot(
        precise["C_std"][mask], best["C_std"][mask]
    )
    return (
        f"{precise['name']} vs {best['name']}: median pull {np.median(pull):+.2f}, |pull| < 1 for "
        f"{np.mean(np.abs(pull) < 1):.0%}, < 2 for {np.mean(np.abs(pull) < 2):.0%} of points"
    )


def summarize(best, analytic, mc):
    """One row per solver; also appends sigma_bar to each legend label, so call before plotting.

    sigma_bar is `_sigma_bar`, each series' own MC error AT THE BUDGET ACTUALLY RUN, which is what
    compares two solvers; sqrt(N)*sigma_bar removes the budget and compares the sampling schemes
    alone. It quotes no reference, so it is the same number `summarize_2to3` reports.

    The remaining columns are this page's accuracy check, and they DO use the semi-analytical
    C_true -- that is what makes sigma_bar readable as a precision number here and, by extension,
    on 2->3. err/quoted is the sigma_bar functional applied to the actual deviation, over
    sqrt(2/pi) = mean |x| of a unit normal: 1 when the scatter is Gaussian, unbiased and correctly
    sized, growing once a systematic dominates. The two pull columns split each residual, since
    NBE's MC is unbiased for C[f_fit] and not for C_true: a column near 1 is MC-limited, one that
    grows with budget is limited by its own f.
    """
    y, C_true, fit = analytic["p"], analytic["C"], analytic["fit"]
    big = np.abs(C_true) > BIG_C_FRAC * np.abs(C_true).max()
    print(f"2->2  ({big.sum()} of {big.size} points with |C| > {BIG_C_FRAC:.0%} of max)\n")
    print(
        f"{'series':>17} {'N/point':>9} {'sigma_bar':>10} {'sqrt(N)*sb':>11}"
        f" {'err/quoted':>11} {'pull/C_true':>12} {'pull/C_fit':>11} {'med|C/C_true-1|':>16}"
    )
    for curve, n in _budgets(best, mc):
        sb = _sigma_bar(curve)
        honesty = _moment(y, np.abs(curve["C"] - C_true)) / _moment(y, curve["C_std"])
        print(
            f"{curve['name']:>17} {n:9.0e} {sb:10.2%}"
            f" {np.sqrt(n) * sb:11.1f} {honesty / np.sqrt(2 / np.pi):11.2f}"
            f" {_rms((curve['C'][big] - C_true[big]) / curve['C_std'][big]):12.2f}"
            f" {_rms((curve['C'][big] - fit['C'][big]) / curve['C_std'][big]):11.2f}"
            f" {np.median(np.abs(curve['C'][big] / C_true[big] - 1.0)):16.4f}"
        )
        curve["label"] += rf", $\bar\sigma = {_pct(sb)}$".replace("%", r"\%")

    bias = fit["C"][big] / C_true[big] - 1.0
    print(
        f"\nNBE fit error in C, C[f_fit]/C_true - 1: rms {_rms(bias):.2%}, max |.| "
        f"{np.abs(bias).max():.2%} at y = {y[big][np.abs(bias).argmax()]:.3f} "
        f"(pretrain rel L2 = {analytic['meta']['pretrain_rel_l2']:.2e})"
    )
    print(_pull_line(mc, best, big))


def summarize_2to3(best, mc):
    """The same sigma_bar ladder for phi phi <-> phi phi phi -- literally the same function, since
    `_sigma_bar` quotes no reference. What is missing here is only `summarize`'s accuracy check:
    experiments/best/analytic.py implements the Sec IV benchmark for 2->2 alone, so there is no
    C_true to test sigma_bar's unbiasedness against. The pull line below stands in for it, comparing
    the two solvers in units of their own quoted errors, which needs no reference curve."""
    print(f"\n\n2->3  ({len(mc[-1]['p'])} points, no semi-analytical reference)\n")
    print(f"{'series':>17} {'N/point':>9} {'sigma_bar':>10} {'sqrt(N)*sb':>11}")
    for curve, n in _budgets(best, mc):
        sb = _sigma_bar(curve)
        print(f"{curve['name']:>17} {n:9.0e} {sb:10.2%} {np.sqrt(n) * sb:11.1f}")
    big = np.abs(mc[-1]["C"]) > BIG_C_FRAC * np.abs(mc[-1]["C"]).max()
    print(f"\n{_pull_line(mc, best, big)}")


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
            f"{curve['name']:>17} {lo:7.3f} {np.median(ratio):6.3f} {hi:6.3f} "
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
    two3 = load_2to3(args.npz_dir)

    # the tables are the figure's caption: captured verbatim so the txt and the console agree by
    # construction. summarize() also stamps sigma_bar onto the legend labels, so it runs first.
    report = io.StringIO()
    with contextlib.redirect_stdout(report):
        summarize(best, analytic, mc)
        if two3 is None:
            print(
                f"\n\n2->3: no {BASELINE_2TO3_NAME} / {MC_2TO3_GLOB} in {args.npz_dir}. "
                "Run the 2->3 leg of paper/collision_runs.sh."
            )
        else:
            summarize_2to3(*two3)
    print(report.getvalue())

    txt = os.path.join(args.out_dir, TXT_NAME)
    with open(txt, "w") as file:
        file.write(report.getvalue())

    if args.limits:  # a tuning aid for the ylims, not part of the figure's numbers
        report_limits(best, analytic, mc)

    path = os.path.join(args.out_dir, "best_collision.pdf")
    with PdfPages(path) as file:
        plot_collision(best, analytic, mc, file, log=False)
        plot_collision(best, analytic, mc, file, log=True)
    print(f"wrote {path} and {txt}")


if __name__ == "__main__":
    main()
