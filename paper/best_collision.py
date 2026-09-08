"""BEST Fig. 2: plots R = y^2 C[f](y) for NBE vs BEST.
Reads best_collision/, writes best_collision.pdf and best_collision.txt."""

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
from style import (  # noqa: E402
    STACK_HEIGHTS,
    STACK_MARGINS,
    STACK_PAGE,
    save,
    use_house_style,
)

HERE = os.path.dirname(os.path.abspath(__file__))
BASELINE_NAME = "best_baseline.npz"
ANALYTIC_NAME = "beans_collision_analytic.npz"
ANALYTIC_DENSE_NAME = "beans_collision_analytic_dense.npz"
ANALYTIC_FIT_NAME = "beans_collision_analytic_fit.npz"
MC_GLOB = "beans_collision_n*.npz"
MADNIS_GLOB = "beans_collision_madnis_n*.npz"
BASELINE_2TO3_NAME = "best_baseline_2to3.npz"
MC_2TO3_GLOB = "beans_collision_2to3_n*.npz"
MC_2TO3_MADNIS_GLOB = "beans_collision_2to3_madnis_n*.npz"
NBE_PREFIX = "NBE"
MADNIS_PREFIX = "NBE+MadNIS"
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
GRID_RTOL = 1e-12
BIG_C_FRAC = 0.02
TOP_YLIM = (1e-5, 1e1)
LINEAR_YLIM = (-1.29, 1.15)
LINEAR_YTICKS = (-2.0, 0.0, 2.0)
BUDGET_NOTE_POS = (0.98, 0.05)  # axes coordinates
PROCESS_NOTE_POS = (0.03, 0.95)  # axes coordinates
RATIO_YLIM = (0.8, 1.2)
RATIO_YTICKS = (0.9, 1.0, 1.1)
DEV_YLIM = (3e-5, 5e0)
DEV_YTICKS = (1e-3, 1e-1)
GUIDE_STYLE = dict(color="k", lw=0.5, ls="--", zorder=0)
XLABEL = r"$y$"
R_SCALE = 1e3
PROCESS_NOTE = r"$\phi\phi \to \phi\phi$"
LINEAR_YLABEL = r"$R = 10^3 \, y^2 \, \mathcal{C}[f]$"
LOG_YLABEL = r"$|R| = 10^3 \, y^2 \, |\mathcal{C}[f]|$"
YLABEL_X = -0.17  # shared across all three y-labels
NBE_COLORS = ("#8CC5E3", "#0B4F8A")
BEST_COLOR = "#E8820C"
MARKER_SIZE = 3.4
TRUE_STYLE = dict(color="red", lw=1.2, ls="-", zorder=5)
LEGEND_ALPHA = 1.0

FONTSIZE = 15
HEIGHTS, PAGE, MARGINS = STACK_HEIGHTS, STACK_PAGE, STACK_MARGINS
use_house_style(FONTSIZE)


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
    """(stdout name, legend label, budget-only label) for a prefix and budget."""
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
    """Fold a shared budget into one corner note; return None when budgets differ."""
    budgets = {int(best["meta"]["neval"])} | {int(c["meta"]["nsamples"]) for c in mc}
    if len(budgets) > 1:
        return None
    for c in [*mc, best]:
        c["label"] = c["prefix"]
    return best["budget_label"]


def _load_mc(npz_dir, pattern, prefix):
    """Load one sampling mode's curves from npz_dir, sorted by budget."""
    paths = sorted(glob.glob(os.path.join(npz_dir, pattern)))
    if not paths:
        raise FileNotFoundError(f"no {pattern} in {npz_dir}; run paper/collision_runs.sh")
    mc = sorted((load_curve(p, "") for p in paths), key=lambda c: c["meta"]["nsamples"])
    for c in mc:
        c["name"], c["label"], c["budget_label"] = _names(prefix, c["meta"]["nsamples"])
        c["prefix"], c["madnis"] = prefix, prefix == MADNIS_PREFIX
    return mc


def load_all(npz_dir):
    """Load (best, analytic, mc) curves for the 2->2 process."""
    best = load_curve(os.path.join(npz_dir, BASELINE_NAME), "BEST")
    best["name"], best["label"], best["budget_label"] = _names("BEST", best["meta"]["neval"])
    best["prefix"] = "BEST"
    analytic = load_curve(
        os.path.join(npz_dir, ANALYTIC_NAME), "semi-analytical", "semi-analytical"
    )
    analytic["dense"] = load_curve(os.path.join(npz_dir, ANALYTIC_DENSE_NAME), "dense")
    analytic["fit"] = load_curve(os.path.join(npz_dir, ANALYTIC_FIT_NAME), "C[f_fit]")
    mc = _load_mc(npz_dir, MC_GLOB, NBE_PREFIX) + _load_mc(npz_dir, MADNIS_GLOB, MADNIS_PREFIX)
    best["budget_note"] = _fold_common_budget(best, mc)
    return best, analytic, mc


def load_2to3(npz_dir):
    """Load (best, mc) curves for the 2->3 process, or None if not produced."""
    baseline = os.path.join(npz_dir, BASELINE_2TO3_NAME)
    if not os.path.exists(baseline) or not glob.glob(os.path.join(npz_dir, MC_2TO3_GLOB)):
        return None
    best = load_curve(baseline, "BEST")
    best["name"], best["label"], best["budget_label"] = _names("BEST", best["meta"]["neval"])
    best["prefix"] = "BEST"
    plain = _load_mc(npz_dir, MC_2TO3_GLOB, NBE_PREFIX)
    mc = plain + _load_mc(npz_dir, MC_2TO3_MADNIS_GLOB, MADNIS_PREFIX)
    grid = plain[-1]
    for c in mc + [best]:
        if not np.allclose(c["p"], grid["p"], rtol=GRID_RTOL, atol=0.0):
            raise ValueError(f"2->3 grid mismatch: {c['name']} vs {grid['name']}")
    runs = {c["meta"]["run_name"] for c in plain}
    if len(runs) > 1:
        raise ValueError(f"2->3 beans npz files come from different runs: {sorted(runs)}")
    _check_madnis_meta(mc, plain[-1]["meta"], "2->3 ")
    return best, mc


def _check_madnis_meta(mc, reference_meta, tag=""):
    """Check MadNIS curves share MADNIS_META_KEYS with reference_meta."""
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
    """Raise if grids, run names, or MadNIS metadata mismatch between best/analytic/mc."""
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
    dense = analytic["dense"]["p"]  # off-grid by design; only the span needs to agree
    if not np.allclose(dense[[0, -1]], analytic["p"][[0, -1]], rtol=GRID_RTOL, atol=0.0):
        raise ValueError("the dense semi-analytical curve spans a different range than the grid")


def _sign_change(p, C):
    """p of each sign change of C, linearly interpolated in log p."""
    i = np.nonzero(C[:-1] * C[1:] < 0)[0]
    w = C[i] / (C[i] - C[i + 1])
    return 10 ** (np.log10(p[i]) + w * (np.log10(p[i + 1]) - np.log10(p[i])))


def _weighted(curve):
    """Return (R, sigma_R), the y^2-weighted rate and its MC error."""
    w = R_SCALE * curve["p"] ** 2
    return w * curve["C"], None if curve["C_std"] is None else w * curve["C_std"]


def _series(mc, best):
    """(curve, style) pairs in drawing order."""
    styles = [
        (c, dict(fmt="o", ms=MARKER_SIZE, lw=0.6, alpha=0.9, color=NBE_COLORS[i % len(NBE_COLORS)]))
        for i, c in enumerate(mc)
    ]
    best_style = dict(fmt="o", ms=MARKER_SIZE, mfc="none", mew=0.9, lw=0.6, alpha=0.9)
    return styles + [(best, dict(best_style, color=BEST_COLOR))]


def _budgets(best, mc):
    """(curve, samples per momentum point) pairs; BEST and NBE count samples differently."""
    per_point = float(best["meta"]["vegas_integrals_per_point"]) * float(best["meta"]["neval"])
    # use nsamples_drawn, not nsamples: a draw rounds up to a whole chunk
    return [(c, float(c["meta"]["nsamples_drawn"])) for c in mc] + [(best, per_point)]


def _legend(ax, analytic_handle, analytic_label, loc="lower left", bbox_to_anchor=None):
    """Draw a legend ordered as the true rate, then BEST, then NBE's ladder."""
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
    legend.set_zorder(10)  # above TRUE_STYLE


def plot_collision(best, analytic, mc, file, log):
    """Draw one page: R (or |R| on log) over ratio and relative-deviation panels."""
    fig, (ax, ax_ratio, ax_logratio) = plt.subplots(
        3,
        1,
        figsize=PAGE,
        sharex=True,
        height_ratios=HEIGHTS,
        gridspec_kw={"hspace": 0.0},
    )
    for curve, style in _series(mc, best):
        R, sigma = _weighted(curve)
        if log:
            # log axis: draw only the upper half of a bar that would cross zero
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

    dense_R, _ = _weighted(analytic["dense"])
    (line,) = ax.plot(analytic["dense"]["p"], np.abs(dense_R) if log else dense_R, **TRUE_STYLE)
    for axis in (ax, ax_ratio, ax_logratio):
        axis.yaxis.set_label_coords(YLABEL_X, 0.5)
    for axis in (ax_ratio, ax_logratio):
        for z in _sign_change(analytic["dense"]["p"], analytic["dense"]["C"]):
            axis.axvline(z, color="0.7", lw=0.5, ls=":", zorder=0)

    ax.set_xscale("log")
    if log:
        ax.set_yscale("log")
        ax.set_ylim(*TOP_YLIM)
        ax.set_ylabel(LOG_YLABEL)
        ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=5))
    else:
        ax.axhline(0.0, color="k", lw=0.5, ls="--")  # zero line, not the reference curve
        ax.set_ylim(*(np.array(LINEAR_YLIM) * np.abs(dense_R).max()))
        ax.set_ylabel(LINEAR_YLABEL)
        ax.set_yticks(LINEAR_YTICKS)  # explicit; a locator would also label the legend's block
    if log:
        _legend(ax, line, analytic["label"], loc="lower left")
    else:
        zero = -LINEAR_YLIM[0] / (LINEAR_YLIM[1] - LINEAR_YLIM[0])
        _legend(ax, line, analytic["label"], loc="center left", bbox_to_anchor=(0.0, 0.5 * zero))
    ax.text(*PROCESS_NOTE_POS, PROCESS_NOTE, transform=ax.transAxes, ha="left", va="top")
    if best["budget_note"]:
        ax.text(
            *BUDGET_NOTE_POS,
            best["budget_note"],
            transform=ax.transAxes,
            ha="right",
            va="bottom",
        )

    ax_ratio.axhline(1.0, color=TRUE_STYLE["color"], lw=TRUE_STYLE["lw"], zorder=5)
    ax_ratio.set_ylim(*RATIO_YLIM)
    ax_ratio.set_ylabel(r"$R / R_\mathrm{true}$")
    # explicit ticks: at hspace=0, a locator's edge label collides with the next panel
    ax_ratio.set_yticks(RATIO_YTICKS)
    for level in RATIO_YTICKS:
        if level != 1.0:  # 1.0 is the red reference line above
            ax_ratio.axhline(level, **GUIDE_STYLE)

    ax_logratio.set_yscale("log")
    ax_logratio.set_ylim(*DEV_YLIM)
    ax_logratio.set_xlabel(XLABEL)
    ax_logratio.set_ylabel(r"$|\Delta R| / R_\mathrm{true}$")
    ax_logratio.set_yticks(DEV_YTICKS)
    for level in DEV_YTICKS:
        ax_logratio.axhline(level, **GUIDE_STYLE)

    save(fig, file, MARGINS)


def _moment(y, f):
    """int y^2 f dy, the moment weighting used throughout."""
    return np.trapezoid(y**2 * f, y)


def _rms(v):
    return np.sqrt((v**2).mean())


def _sigma_bar(curve):
    """Curve's own MC error on the moment-weighted rate, as a fraction of the rate."""
    return _moment(curve["p"], curve["C_std"]) / _moment(curve["p"], np.abs(curve["C"]))


def _pct(x):
    """Format a fraction as a percent, with extra precision below 1%."""
    return f"{x:.1%}" if x >= 0.01 else f"{x:.2%}"


def _pull_line(mc, best, mask):
    """One line comparing the most precise NBE series against BEST, in pull units."""
    precise = mc[-1]  # most precise series is last
    pull = (precise["C"][mask] - best["C"][mask]) / np.hypot(
        precise["C_std"][mask], best["C_std"][mask]
    )
    return (
        f"{precise['name']} vs {best['name']}: median pull {np.median(pull):+.2f}, |pull| < 1 for "
        f"{np.mean(np.abs(pull) < 1):.0%}, < 2 for {np.mean(np.abs(pull) < 2):.0%} of points"
    )


def summarize(best, analytic, mc):
    """Print one accuracy/precision row per solver and append sigma_bar to each legend label."""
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
    """Print the same sigma_bar ladder for the 2->3 process (no accuracy reference)."""
    print(f"\n\n2->3  ({len(mc[-1]['p'])} points, no semi-analytical reference)\n")
    print(f"{'series':>17} {'N/point':>9} {'sigma_bar':>10} {'sqrt(N)*sb':>11}")
    for curve, n in _budgets(best, mc):
        sb = _sigma_bar(curve)
        print(f"{curve['name']:>17} {n:9.0e} {sb:10.2%} {np.sqrt(n) * sb:11.1f}")
    big = np.abs(mc[-1]["C"]) > BIG_C_FRAC * np.abs(mc[-1]["C"]).max()
    print(f"\n{_pull_line(mc, best, big)}")


def report_limits(best, analytic, mc):
    """Print ratio/deviation quantiles behind RATIO_YLIM and DEV_YLIM (--limits)."""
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
    ap.add_argument("--npz-dir", default=os.path.join(HERE, "best_collision"))
    ap.add_argument("--out-dir", default=HERE)
    ap.add_argument("--limits", action="store_true", help="print the quantiles behind the ylims")
    args = ap.parse_args()

    best, analytic, mc = load_all(args.npz_dir)
    check_consistency(best, analytic, mc)
    two3 = load_2to3(args.npz_dir)

    # summarize() must run first: it stamps sigma_bar onto the legend labels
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

    if args.limits:
        report_limits(best, analytic, mc)

    path = os.path.join(args.out_dir, "best_collision.pdf")
    with PdfPages(path) as file:
        plot_collision(best, analytic, mc, file, log=False)
        plot_collision(best, analytic, mc, file, log=True)
    print(f"wrote {path} and {txt}")


if __name__ == "__main__":
    main()
