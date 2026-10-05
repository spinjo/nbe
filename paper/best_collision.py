"""R = y^2 C[f](y) for phi phi -> phi phi: NBE and NBE+MadNIS vs BEST and the semi-analytical rate.

Reads best_collision/, writes best_collision.pdf (linear and log |R|).
"""

import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.ticker import LogLocator  # noqa: E402
from style import STACK_HEIGHTS, STACK_MARGINS, STACK_PAGE, save, use_house_style  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BASELINE_NAME = "best_baseline.npz"
ANALYTIC_NAME = "beans_collision_analytic.npz"
ANALYTIC_DENSE_NAME = "beans_collision_analytic_dense.npz"
MC_GLOB = "beans_collision_n*.npz"
MADNIS_GLOB = "beans_collision_madnis_n*.npz"
NBE_PREFIX = "NBE"
MADNIS_PREFIX = "NBE+MadNIS"
TOP_YLIM = (1e-5, 1e1)
LINEAR_YLIM = (-1.29, 1.15)
LINEAR_YTICKS = (-2.0, 0.0, 2.0)
BUDGET_NOTE_POS = (0.98, 0.05)
PROCESS_NOTE_POS = (0.03, 0.95)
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
YLABEL_X = -0.17
NBE_COLORS = ("#8CC5E3", "#0B4F8A")
BEST_COLOR = "#E8820C"
MARKER_SIZE = 3.4
TRUE_STYLE = dict(color="red", lw=1.2, ls="-", zorder=5)

FONTSIZE = 15
HEIGHTS, PAGE, MARGINS = STACK_HEIGHTS, STACK_PAGE, STACK_MARGINS
use_house_style(FONTSIZE)


def load_curve(path, label=""):
    d = np.load(path)
    return dict(
        p=d["p"],
        C=d["C"],
        C_std=d["C_std"] if "C_std" in d.files else None,
        meta=json.loads(str(d["meta"])),
        label=label,
    )


def _budget_labels(prefix, budget):
    """(legend label, budget-only label)."""
    k = np.log10(budget)
    power = f"10^{{{int(round(k))}}}" if abs(k - round(k)) < 1e-9 else f"{budget:.3g}"
    return rf"{prefix} $N_\mathrm{{s}} = {power}$", rf"$N_\mathrm{{s}} = {power}$"


def _load_mc(npz_dir, pattern, prefix):
    paths = sorted(glob.glob(os.path.join(npz_dir, pattern)))
    mc = sorted((load_curve(p) for p in paths), key=lambda c: c["meta"]["nsamples"])
    for c in mc:
        c["label"], c["budget_label"] = _budget_labels(prefix, c["meta"]["nsamples"])
        c["prefix"] = prefix
    return mc


def load_all(npz_dir):
    best = load_curve(os.path.join(npz_dir, BASELINE_NAME))
    best["label"], best["budget_label"] = _budget_labels("BEST", best["meta"]["neval"])
    best["prefix"] = "BEST"
    analytic = load_curve(os.path.join(npz_dir, ANALYTIC_NAME), "semi-analytical")
    analytic["dense"] = load_curve(os.path.join(npz_dir, ANALYTIC_DENSE_NAME))
    mc = _load_mc(npz_dir, MC_GLOB, NBE_PREFIX) + _load_mc(npz_dir, MADNIS_GLOB, MADNIS_PREFIX)

    # a budget shared by every series goes into one corner note
    budgets = {int(best["meta"]["neval"])} | {int(c["meta"]["nsamples"]) for c in mc}
    best["budget_note"] = None
    if len(budgets) == 1:
        for c in [*mc, best]:
            c["label"] = c["prefix"]
        best["budget_note"] = best["budget_label"]

    for c in [*mc, best]:
        c["label"] += rf", $\bar\sigma = {_pct(_sigma_bar(c))}$".replace("%", r"\%")
    return best, analytic, mc


def _sigma_bar(curve):
    """MC error on int y^2 C dy, relative to int y^2 |C| dy."""
    y = curve["p"]
    return np.trapezoid(y**2 * curve["C_std"], y) / np.trapezoid(y**2 * np.abs(curve["C"]), y)


def _pct(x):
    return f"{x:.1%}" if x >= 0.01 else f"{x:.2%}"


def _sign_change(p, C):
    """p of each sign change of C, linearly interpolated in log p."""
    i = np.nonzero(C[:-1] * C[1:] < 0)[0]
    w = C[i] / (C[i] - C[i + 1])
    return 10 ** (np.log10(p[i]) + w * (np.log10(p[i + 1]) - np.log10(p[i])))


def _weighted(curve):
    """(R, sigma_R)."""
    w = R_SCALE * curve["p"] ** 2
    return w * curve["C"], None if curve["C_std"] is None else w * curve["C_std"]


def _series(mc, best):
    styles = [
        (c, dict(fmt="o", ms=MARKER_SIZE, lw=0.6, alpha=0.9, color=NBE_COLORS[i % len(NBE_COLORS)]))
        for i, c in enumerate(mc)
    ]
    best_style = dict(fmt="o", ms=MARKER_SIZE, mfc="none", mew=0.9, lw=0.6, alpha=0.9)
    return styles + [(best, dict(best_style, color=BEST_COLOR))]


def _legend(ax, analytic_handle, analytic_label, loc="lower left", bbox_to_anchor=None):
    """True rate, then BEST, then NBE."""
    handles, labels = ax.get_legend_handles_labels()
    order = [len(handles) - 1] + list(range(len(handles) - 1))
    legend = ax.legend(
        [analytic_handle] + [handles[i] for i in order],
        [analytic_label] + [labels[i] for i in order],
        loc=loc,
        bbox_to_anchor=bbox_to_anchor,
        facecolor="white",
        edgecolor="none",
        framealpha=1.0,
        handlelength=0.5,
        handletextpad=0.3,
        labelspacing=0.25,
        borderpad=0.2,
        borderaxespad=0.3,
    )
    legend.set_zorder(10)


def plot_collision(best, analytic, mc, file, log):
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
            # upper half only for a bar that would cross zero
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
        _legend(ax, line, analytic["label"], loc="lower left")
    else:
        ax.axhline(0.0, color="k", lw=0.5, ls="--")
        ax.set_ylim(*(np.array(LINEAR_YLIM) * np.abs(dense_R).max()))
        ax.set_ylabel(LINEAR_YLABEL)
        ax.set_yticks(LINEAR_YTICKS)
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
    ax_ratio.set_yticks(RATIO_YTICKS)
    for level in RATIO_YTICKS:
        if level != 1.0:
            ax_ratio.axhline(level, **GUIDE_STYLE)

    ax_logratio.set_yscale("log")
    ax_logratio.set_ylim(*DEV_YLIM)
    ax_logratio.set_xlabel(XLABEL)
    ax_logratio.set_ylabel(r"$|\Delta R| / R_\mathrm{true}$")
    ax_logratio.set_yticks(DEV_YTICKS)
    for level in DEV_YTICKS:
        ax_logratio.axhline(level, **GUIDE_STYLE)

    save(fig, file, MARGINS)


def main():
    best, analytic, mc = load_all(os.path.join(HERE, "best_collision"))
    with PdfPages(os.path.join(HERE, "best_collision.pdf")) as file:
        plot_collision(best, analytic, mc, file, log=False)
        plot_collision(best, analytic, mc, file, log=True)


if __name__ == "__main__":
    main()
