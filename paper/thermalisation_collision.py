"""R = y^2 C[f](y): NBE and NBE+MadNIS vs BEST, and the NBE sampling variants among themselves.

Reads thermalisation_collision/, writes thermalisation_collision.pdf: phi phi -> phi phi against the
semi-analytical rate and BEST (linear and log |R|), then one page per process in SIDES with the
relative MC error of NBE's events, forward channel only or forward+backward, each without and with
MadNIS (NIS), then one page per process in BEST_SIDES with the relative MC errors of BEST, NBE and
NBE+MadNIS. Side term <n_in>to<n_out> is phi^n_in <-> phi^n_out for the observed phi among the n_in:
gain minus loss, multiplicity n_in; 2to2 is phi phi <-> phi phi itself. The pages with BEST cover
its grid (y <= 20), the other side pages run to y = 100. Every series has N_s = 10^6, BEST as many
evaluations. In thermalisation_collision/, nbe_<process>.npz are NBE's curves, nbe_2to2_y20.npz
those of the first two pages, and reference_best_<process>.npz BEST's.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import LogLocator
from style import STACK_HEIGHTS, STACK_MARGINS, STACK_PAGE, save, use_house_style

HERE = os.path.dirname(os.path.abspath(__file__))
BUDGET_NOTE = r"$N_\mathrm{s} = 10^{6}$"
# (npz tag, legend prefix, color) in legend order: light without MadNIS, dark with it; side pages
# name the events' channels, pages 1-2 the solver next to BEST
VARIANTS = (
    ("plain", "Forward", "#8CC5E3"),
    ("backward", "Forward+backward", "#9ED39A"),
    ("madnis", "Forward+NIS", "#0B4F8A"),
    ("backward_madnis", "Forward+backward+NIS", "#1E6B2E"),
)
PAGE12_VARIANTS = (("plain", "NBE", VARIANTS[0][2]), ("madnis", "NBE+MadNIS", VARIANTS[2][2]))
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
XLABEL = r"$y_1$"
R_SCALE = 1e3
PHI = r"\phi"
LINEAR_YLABEL = r"$R = 10^3 \, y_1^2 \, \mathcal{C}[f]$"
LOG_YLABEL = r"$|R| = 10^3 \, y_1^2 \, |\mathcal{C}[f]|$"
YLABEL_X = -0.17
BEST_COLOR = "#E8820C"
MARKER_SIZE = 3.4
TRUE_STYLE = dict(color="red", lw=1.2, ls="-", zorder=5)

# side-format pages, in page order
SIDES = ("2to2", "3to2", "2to3", "4to2", "3to3", "2to4", "5to2", "4to3", "3to4", "2to5", "5to5")
BEST_SIDES = ("3to2", "2to3", "4to2", "3to3", "2to4", "5to5")
SIDE_HEIGHT = 2 / 3  # page height relative to PAGE, with PAGE's top and bottom pads in inches
SIDE_HEIGHTS = (2.5, 1)
SIDE_YLIM = (-3.6, 1.15)  # x max|R|; the legend sits below every dip (y <= 100 puts dips mid-axis)
SIDE_LEGEND_ZORDER = 1  # under the data (zorder 2), which may cross the legend box
SIDE_LEGEND_POS = (1 - BUDGET_NOTE_POS[0], BUDGET_NOTE_POS[1])  # mirrors the budget note, frameless
# top right: the legend takes the bottom
SIDE_BUDGET_NOTE_POS = (BUDGET_NOTE_POS[0], PROCESS_NOTE_POS[1])
SIDE_MARKER_SIZE = 1.8
NICE_STEPS = (1.0, 2.0, 5.0)
REL_YLIM = (4e-4, 3e-2)  # the NIS curves; the noisiest forward-only points leave the top
REL_YTICKS = (1e-3, 1e-2)
REL_YLABEL = r"$\sigma_R / |R|$"
BEST_REL_YLIM = (3e-4, 1e0)  # BEST_SIDES pages
BEST_REL_YTICKS = (1e-3, 1e-1)

FONTSIZE = 15
HEIGHTS, PAGE, MARGINS = STACK_HEIGHTS, STACK_PAGE, STACK_MARGINS
SIDE_PAGE = (PAGE[0], SIDE_HEIGHT * PAGE[1])
SIDE_MARGINS = dict(
    MARGINS, top=1 - (1 - MARGINS["top"]) / SIDE_HEIGHT, bottom=MARGINS["bottom"] / SIDE_HEIGHT
)
use_house_style(FONTSIZE)


def _sigma_labelled(curve, prefix, color):
    curve["label"] = rf"{prefix}, $\bar\sigma = {_pct(_sigma_bar(curve))}$".replace("%", r"\%")
    curve["color"] = color
    return curve


def load_best(npz_dir, side):
    d = np.load(os.path.join(npz_dir, f"reference_best_{side}.npz"))
    return _sigma_labelled({k: d[k] for k in ("p", "C", "C_std")}, "BEST", BEST_COLOR)


def load_mc(npz_dir, name, variants, p_max=np.inf):
    """NBE's curves of variants up to p_max."""
    d = np.load(os.path.join(npz_dir, f"nbe_{name}.npz"))
    keep = d["p"] <= p_max
    curves = []
    for tag, prefix, color in variants:
        curve = dict(p=d["p"][keep], C=d[f"C_{tag}"][keep], C_std=d[f"C_std_{tag}"][keep])
        curves.append(_sigma_labelled(curve, prefix, color))
    return curves


def load_analytic(npz_dir):
    d = np.load(os.path.join(npz_dir, "nbe_2to2_y20.npz"))
    dense = dict(p=d["p_dense"], C=d["C_analytic_dense"])
    return dict(C=d["C_analytic"], dense=dense, label="semi-analytical")


def _process_note(process):
    """'2to3' -> phi phi -> phi phi phi."""
    n_in, n_out = (int(n) for n in process.split("to"))
    return rf"${PHI * n_in} \to {PHI * n_out}$"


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


def _weighted(curve, key="C"):
    """R, or sigma_R for the key C_std."""
    return R_SCALE * curve["p"] ** 2 * curve[key]


def _symmetric_ticks(ylim):
    """(-t, 0, t) for the largest t in NICE_STEPS x 10^k inside ylim."""
    top = min(-ylim[0], ylim[1])
    k = np.floor(np.log10(top))
    t = max(step * 10**k for step in NICE_STEPS if step * 10**k <= top)
    return (-t, 0.0, t)


def _series(mc, best=None, ms=MARKER_SIZE):
    styles = [(c, dict(fmt="o", ms=ms, lw=0.6, alpha=0.9, color=c["color"])) for c in mc]
    if best is None:
        return styles
    best_style = dict(fmt="o", ms=ms, mfc="none", mew=0.9, lw=0.6, alpha=0.9)
    return styles + [(best, dict(best_style, color=BEST_COLOR))]


def _legend(
    ax,
    analytic_handle=None,
    analytic_label=None,
    loc="lower left",
    bbox_to_anchor=None,
    zorder=10,
    best_first=True,
    borderaxespad=0.3,
    borderpad=0.2,
):
    """True rate (if any), then BEST (the last series, if best_first), then NBE."""
    handles, labels = ax.get_legend_handles_labels()
    if best_first:
        order = [len(handles) - 1] + list(range(len(handles) - 1))
        handles, labels = [handles[i] for i in order], [labels[i] for i in order]
    if analytic_handle is not None:
        handles, labels = [analytic_handle] + handles, [analytic_label] + labels
    legend = ax.legend(
        handles,
        labels,
        loc=loc,
        bbox_to_anchor=bbox_to_anchor,
        facecolor="white",
        edgecolor="none",
        framealpha=1.0,
        handlelength=0.5,
        handletextpad=0.3,
        labelspacing=0.25,
        borderpad=borderpad,
        borderaxespad=borderaxespad,
    )
    legend.set_zorder(zorder)


def _notes(ax, process_note, budget_pos=BUDGET_NOTE_POS, budget_va="bottom"):
    """Process top left, the shared N_s bottom right or at budget_pos."""
    ax.text(*PROCESS_NOTE_POS, process_note, transform=ax.transAxes, ha="left", va="top")
    ax.text(*budget_pos, BUDGET_NOTE, transform=ax.transAxes, ha="right", va=budget_va)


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
        R, sigma = _weighted(curve), _weighted(curve, "C_std")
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

    dense_R = _weighted(analytic["dense"])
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
    _notes(ax, _process_note("2to2"))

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


def plot_side(mc, side, file, best=None):
    """Linear R on top, sigma_R / |R| per point below."""
    fig, (ax, ax_rel) = plt.subplots(
        2,
        1,
        figsize=SIDE_PAGE,
        sharex=True,
        height_ratios=SIDE_HEIGHTS,
        gridspec_kw={"hspace": 0.0},
    )
    for curve, style in _series(mc, best, ms=SIDE_MARKER_SIZE):
        R, sigma = _weighted(curve), _weighted(curve, "C_std")
        ax.errorbar(curve["p"], R, yerr=sigma, label=curve["label"], **style)
        ax_rel.errorbar(curve["p"], curve["C_std"] / np.abs(curve["C"]), **style)

    ref = min(mc, key=_sigma_bar)  # the most precise
    for axis in (ax, ax_rel):
        axis.yaxis.set_label_coords(YLABEL_X, 0.5)
    for z in _sign_change(ref["p"], ref["C"]):
        ax_rel.axvline(z, color="0.7", lw=0.5, ls=":", zorder=0)

    ax.set_xscale("log")
    ax.axhline(0.0, color="k", lw=0.5, ls="--")
    ylim = np.array(SIDE_YLIM) * np.abs(_weighted(ref)).max()
    ax.set_ylim(*ylim)
    ax.set_ylabel(LINEAR_YLABEL)
    ax.set_yticks(_symmetric_ticks(ylim))
    _legend(
        ax,
        loc="lower left",
        bbox_to_anchor=SIDE_LEGEND_POS,
        zorder=SIDE_LEGEND_ZORDER,
        best_first=best is not None,
        borderaxespad=0.0,
        borderpad=0.0,
    )
    if best is None:
        _notes(ax, _process_note(side), SIDE_BUDGET_NOTE_POS, "top")
    else:
        _notes(ax, _process_note(side))

    ax_rel.set_yscale("log")
    ax_rel.set_ylim(*(REL_YLIM if best is None else BEST_REL_YLIM))
    ax_rel.set_xlabel(XLABEL)
    ax_rel.set_ylabel(REL_YLABEL)
    ticks = REL_YTICKS if best is None else BEST_REL_YTICKS
    ax_rel.set_yticks(ticks)
    for level in ticks:
        ax_rel.axhline(level, **GUIDE_STYLE)

    save(fig, file, SIDE_MARGINS)


def main():
    npz_dir = os.path.join(HERE, "thermalisation_collision")
    best, analytic = load_best(npz_dir, "2to2"), load_analytic(npz_dir)
    mc = load_mc(npz_dir, "2to2_y20", PAGE12_VARIANTS)
    with PdfPages(
        os.path.join(HERE, "thermalisation_collision.pdf"), metadata={"CreationDate": None}
    ) as file:
        plot_collision(best, analytic, mc, file, log=False)
        plot_collision(best, analytic, mc, file, log=True)
        for side in SIDES:
            plot_side(load_mc(npz_dir, side, VARIANTS), side, file)
        for side in BEST_SIDES:
            best = load_best(npz_dir, side)
            mc = load_mc(npz_dir, side, PAGE12_VARIANTS, p_max=best["p"][-1])
            plot_side(mc, side, file, best)


if __name__ == "__main__":
    main()
