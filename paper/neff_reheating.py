"""Neutrinos after MeV-scale electromagnetic reheating by a decaying X (m_X = 100 MeV, Gamma_X = 3
H(T_RH)) against the reheating temperature T_RH: arXiv:2609.31833 Setup I, QED and thermal m_e on.
NBE_f (solid) is one conditional march over log T_RH, read off its saved networks
(neff_reheating/eval.py); nuDSMC (red, dashed) and QCBE (green, dotted) are digitised from 2609 Fig.
Setup-I, FortEPiaNO (purple) from arXiv:2501.01369 Fig. 1. 2609 plots T = 0.7 MeV s^1/2 / sqrt(tau);
NBE is drawn at 2609's x for the same tau.
p1: Delta N_eff = N_eff - 3.044 without oscillations, with the variant NBE_f (No nu-nu) (nu-e
processes only, dashed).
p2: with oscillations, nuDSMC with flavour interference in the collisions (author-supplied values,
replacing 2609 v2's curve), and p1's NBE_f line (dotted).
Lower panels: X - NBE_f at the points of X.
Reads neff_reheating/{cond,cond_electron,atao_cond}.npz and
neff_reheating/reference_{2609_setup1,2609_osc_interference,2501_fig1}.csv, writes
neff_reheating.pdf.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter
from style import LEGEND, save, use_house_style

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "neff_reheating")
NAME = "neff_reheating"
COND = {"noosc": "cond", "osc": "atao_cond"}
VARIANT = ("cond_electron", r"NBE$_f$ (No $\nu\nu$)")  # p1's variant run, its label
NBE_Z = 1  # the NBE lines go below every reference
NOOSC_LS = ":"
NOOSC_LABEL = r"NBE$_f$ (No oscillations)"
LINE_TOP = 11.1  # MeV: the lines stop below the axis's hot edge
X_2609 = 0.7000  # MeV s^1/2: 2609's plotted T_RH * sqrt(tau)
HBAR_MEV_S, M_PL_MEV, G_STAR = 6.582119569e-22, 2.435e21, 10.75
NEFF_2609 = 3.044  # 2609: Delta N_eff = N_eff - 3.044


def _t_rh(tau):
    """T_RH [MeV] of lifetime tau [s] by Gamma_X = 3 H(T_RH), g* 10.75, reduced m_pl."""
    return np.sqrt(HBAR_MEV_S / tau * M_PL_MEV / (3 * np.sqrt(G_STAR * np.pi**2 / 90)))


FONTSIZE = 16
FIGSIZE = (5.6, 3.92)
MARGINS = dict(left=0.17, right=0.965, top=0.965, bottom=0.165)
HEIGHTS = (3, 1)
YLABEL_X = -0.16
LW = 1.9
C = "#1f77b4"
VARIANT_LS = (0, (4, 1.6))
REF = {  # 2609's own colours: red nuDSMC, green QCBE, violet QKE (FortEPiaNO)
    "nudsmc": dict(color="#d62728", ls="--", marker="s", ms=3.6, label=r"$\nu$DSMC"),
    "qcbe": dict(color="#2ca02c", ls=":", marker="^", ms=4.2, label="QCBE"),
    "fortepiano": dict(color="#9467bd", ls="-.", marker="v", ms=4.2, label="FortEPiaNO"),
}
REF_LW = 1.2
MARK = dict(mec="white", mew=0.5)
RATIO_LIM = 0.02
T_TICKS = [2, 3, 5, 10]

use_house_style(FONTSIZE)


def _csv(name):
    with open(os.path.join(DATA, f"reference_{name}.csv")) as f:
        lines = [line for line in f if not line.startswith("#")]
    return np.genfromtxt(lines, delimiter=",", names=True, dtype=None, encoding=None)


def _curve(table, panel, curve):
    """(x, y) of one digitised curve, sorted in x; panel None: a table without panels."""
    sel = table["curve"] == curve
    if panel is not None:
        sel &= table["panel"] == panel
    order = np.argsort(table["x"][sel])
    return table["x"][sel][order], table["y"][sel][order]


def _conditional(key, variant=False):
    """The dense line of one conditional run (NBE, or with variant the VARIANT), cut at LINE_TOP."""
    name, label = VARIANT if variant else (COND[key], r"NBE$_f$")
    with np.load(os.path.join(DATA, f"{name}.npz")) as d:
        t, neff = d["t_rh_mev"], d["neff"]
    line = t <= LINE_TOP
    return dict(label=label, t=t[line], neff=neff[line])


def _axes(ylabel, ratio_label):
    fig, (ax, axr) = plt.subplots(
        2, 1, figsize=FIGSIZE, sharex=True, height_ratios=HEIGHTS, gridspec_kw={"hspace": 0.0}
    )
    ax.set_ylabel(ylabel)
    axr.set_ylabel(ratio_label)
    ax.yaxis.set_label_coords(YLABEL_X, 0.5)
    axr.yaxis.set_label_coords(YLABEL_X, 0.5)
    return fig, ax, axr


def _legend(ax, loc, refs, variant_label, noosc):
    """Top to bottom: NBE (no oscillations) if noosc, the references, the variant if any, NBE."""
    handles = [Line2D([], [], color=C, lw=LW, ls=NOOSC_LS, label=NOOSC_LABEL)] if noosc else []
    handles += [Line2D([], [], lw=REF_LW, **MARK, **REF[k]) for k in refs]
    if variant_label is not None:
        handles.append(Line2D([], [], color=C, lw=LW, ls=VARIANT_LS, label=variant_label))
    handles.append(Line2D([], [], color=C, lw=LW, label=r"NBE$_f$"))
    ax.legend(handles=handles, loc=loc, **LEGEND)


def _ref_line(ax, x, y, key, markers):
    st = REF[key]
    kw = dict(color=st["color"], ls=st["ls"], lw=REF_LW, zorder=4 if markers else 2)
    if markers:
        kw.update(marker=st["marker"], ms=st["ms"], **MARK)
    ax.plot(x, y, **kw)


def _on_rows(x_dense, x_points):
    """Indices of the dense rows at the points (2609's x of the same tau)."""
    return np.array([int(np.argmin(np.abs(x_dense / v - 1))) for v in x_points])


def _log_axis(axr, lo, hi, ticks):
    axr.set_xscale("log")
    axr.set_xlim(lo, hi)
    axr.xaxis.set_major_locator(FixedLocator(ticks))
    axr.set_xticklabels([str(t) for t in ticks])
    axr.xaxis.set_minor_formatter(NullFormatter())
    axr.set_xlabel(r"$T_\text{RH}$ [MeV]")


def page_delta_neff(pdf, cond, var, refs, fortepiano, osc=False, noosc=None):
    """Delta N_eff: the NBE line and its variant (var, None: none) against 2609's curves and
    FortEPiaNO; X - NBE line below. refs = {style key: (x, Delta N_eff)} on 2609's x; fortepiano =
    (x, N_eff) on 2609's x; noosc: the no-oscillation NBE line."""
    fig, ax, axr = _axes(r"$\Delta N_\text{eff}$", r"$\Delta$NBE$_f$")
    x_cond = cond["t"] * X_2609 / _t_rh(1.0)
    d_nbe = cond["neff"] - NEFF_2609
    res = {}
    for key, (x, y) in refs.items():
        res[key] = (x, y - d_nbe[_on_rows(x_cond, x)])
        _ref_line(ax, x, y, key, markers=False)
    x, y = fortepiano[0], fortepiano[1] - NEFF_2609
    inl = (x >= x_cond[0]) & (x <= x_cond[-1])
    res["fortepiano"] = (x[inl], y[inl] - np.interp(np.log(x[inl]), np.log(x_cond), d_nbe))
    _ref_line(ax, x, y, "fortepiano", markers=False)
    if noosc is not None:
        d_noosc = noosc["neff"] - NEFF_2609
        ax.plot(x_cond, d_noosc, color=C, lw=LW, ls=NOOSC_LS, zorder=NBE_Z)
    ax.plot(x_cond, d_nbe, color=C, lw=LW, zorder=NBE_Z)
    axr.axhline(0.0, color=C, lw=LW, zorder=NBE_Z)
    axr.set_ylim(-RATIO_LIM, RATIO_LIM)
    if var is not None:
        d_var = var["neff"] - NEFF_2609
        ax.plot(x_cond, d_var, color=C, lw=LW, ls=VARIANT_LS, zorder=NBE_Z)
        axr.plot(x_cond, d_var - d_nbe, color=C, lw=LW, ls=VARIANT_LS, zorder=NBE_Z)
    if noosc is not None:
        axr.plot(x_cond, d_noosc - d_nbe, color=C, lw=LW, ls=NOOSC_LS, zorder=NBE_Z)
    for key in (*refs, "fortepiano"):
        _ref_line(axr, *res[key], key, markers=True)
    var_label = None if var is None else var["label"]
    _legend(ax, "lower right", ("fortepiano", *refs), var_label, noosc is not None)
    ax.text(
        0.04,
        0.93,
        "Oscillations" if osc else "No oscillations",
        transform=ax.transAxes,
        ha="left",
        va="top",
    )
    ax.set_ylim(-3.0, 0.3)
    ax.yaxis.set_major_locator(FixedLocator([-2, -1, 0]))
    axr.yaxis.set_major_locator(FixedLocator([-0.01, 0.0, 0.01]))
    _log_axis(axr, 1.4, 10.6, T_TICKS)
    save(fig, pdf, MARGINS)


def _osc_interference():
    """nuDSMC with oscillations and flavour interference (author-supplied): (x, Delta N_eff)."""
    t = _csv("2609_osc_interference")
    return t["T_RH_MeV"], t["dNeff_interference"]


def main():
    setup1 = _csv("2609_setup1")
    t2501 = _csv("2501_fig1")
    cond, cond_osc = _conditional("noosc"), _conditional("osc")
    var = _conditional("noosc", variant=True)
    fp = {case: _curve(t2501, None, f"fortepiano_{case}") for case in ("noosc", "osc")}
    refs = {key: _curve(setup1, "delta_neff", f"{key}_noosc") for key in ("nudsmc", "qcbe")}
    with PdfPages(os.path.join(HERE, f"{NAME}.pdf"), metadata={"CreationDate": None}) as pdf:
        page_delta_neff(pdf, cond, var, refs, fp["noosc"])
        page_delta_neff(
            pdf, cond_osc, None, {"nudsmc": _osc_interference()}, fp["osc"], osc=True, noosc=cond
        )


if __name__ == "__main__":
    main()
