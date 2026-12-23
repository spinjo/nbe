"""The relative residual of the natural gradient fit at every committed step, one page per row of
the cost table (unconditional runs first, then conditional (C)), the row's runs on its page, as
sqrt(L(theta) / N). L = r^T W r / B is the MC estimate of int dy r^2 / h at the committed theta on a
fresh draw (worst unknown), N = int dy h the abundance of the most abundant species: L / N is the
h-weighted mean of (r / h)^2, the Pearson chi^2 divergence of h from its step target, on a
conditional march its mean over the conditions. It carries the draw's MC noise.
Reads loss/<page>.npz (from loss/eval.py), arrays x, L and N per run, writes loss.pdf.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, MaxNLocator, NullFormatter
from style import GRID_LINE, LEGEND, save, use_house_style

HERE = os.path.dirname(os.path.abspath(__file__))

BLUE, LIGHT_BLUE, INK, GREY = "#1f77b4", "#8CC5E3", "0.3", "0.68"
ORANGE, GREEN, RED = "#ff7f0e", "#2ca02c", "#d62728"
F, MU, MU_T = r"NBE$_f$", r"NBE$_\mu$", r"NBE$_{\mu,T}$"
X_E = r"$x_e = m_e/T$"  # T the photons'
# reheating: T differs between the T_RH rows; a T = 1 at the start, T = 20 MeV
X_A = r"$x = a\,m_e$"
X_N1 = r"$x_{N_1} = m_{N_1}/T$"
X_PSI = r"$x_{\psi_1} = m_{\psi_1}/T$"
X_PHI1 = r"$x_{\phi_1} = m_{\phi_1}/T$"
X_PHI2 = r"$x_{\phi_2} = m_{\phi_2}/T$"
R_PHI2 = 2.0  # semiproduction: x_phi2 = 2 x_phi1, as semiproduction.py
# start -> (colour, f^(N_1) at x_{N_1,0}), vanilla_leptogenesis.py's colours
VL_IC = {"zero": (RED, "0"), "thermal": (BLUE, r"f^{(N_1)}_\mathrm{eq}")}
VL_K = {"k0.1": ("-", "$K = 0.1$"), "k10": ("--", "$K = 10$")}
COND = (
    "thermalisation_cond",
    "neff_alp",
    "neff_reheating",
    "subthreshold_cond",
    "semiproduction_cond",
    "coscattering_cond",
)

LW = 1.0
YLIM = (5e-11, 2.0)
YTICKS = 10.0 ** np.arange(-10, 1, 2)
FONTSIZE = 16
FIGSIZE = (3.73, 2.8)  # 2/3 of the 5.6 in of the other paper/ pages: three in a row
MARGINS = dict(left=0.227, right=0.975, top=0.962, bottom=0.205)
YLABEL_X = -0.203
# madnis.py's legend handles
LEGEND_KW = LEGEND | dict(handlelength=1.2, handletextpad=0.3, borderaxespad=0.3, columnspacing=0.8)
use_house_style(FONTSIZE)


def _handles(pairs, **kw):
    return [Line2D([], [], color=c, label=lab, **kw) for lab, c in pairs]


def _pages():
    """name -> (page label, x label, x scale, [(run, colour, ls)], [(legend handles, ncol), ...]
    stacked without a gap, loc); loc "upper", "lower" left, or None: wherever fewer points sit under
    them."""
    one = lambda key: [(key, BLUE, "-")]  # noqa: E731
    vl = [
        (f"vanilla_f_{ic}_{k}", c, ls)
        for ic, (c, _) in VL_IC.items()
        for k, (ls, _) in VL_K.items()
    ]
    vl_starts = _handles([(rf"$f^{{(N_1)}}(x_{{N_1,0}}) = {s}$", c) for c, s in VL_IC.values()])
    vl_k = [Line2D([], [], color="k", ls=ls, label=lab) for ls, lab in VL_K.values()]
    alp = {  # neff_alp.py's colours
        "alp_e": ("$e$", BLUE),
        "alp_mu": (r"$\mu$", ORANGE),
        "alp_tau": (r"$\tau$", GREEN),
        "alp_photon_t0.1": ("$T_0 = 0.1$ GeV", "#17becf"),
        "alp_photon_t10": ("$T_0 = 10$ GeV", "#e377c2"),
        "alp_photon_t1000": ("$T_0 = 10^3$ GeV", "#d62728"),
    }
    neff = {
        "neff_fast": ("Fast", LIGHT_BLUE),
        "neff_default": ("Default", BLUE),
        "neff_precision": ("Precision", INK),
    }
    rh = {
        "neff_reheating_atao_cond": (r"NBE$_f$ (Oscillations)", BLUE),
        "neff_reheating_cond": (r"NBE$_f$ (No oscillations)", INK),
    }
    lines = lambda spec: [(k, c, "-") for k, (_, c) in spec.items()]  # noqa: E731
    return {
        "bimodal": (
            r"Bimodal $f(y)$",
            r"$x_{\phi_2} = m_{\phi_2}/T$",
            "log",
            [("bimodal_quantum", BLUE, "-"), ("bimodal_boltzmann", INK, "-")],
            [(_handles([("NBE", BLUE), ("NBE (Boltzmann)", INK)]), 1)],
            None,
        ),
        "neff": (
            r"SM $N_\text{eff}$",
            X_E,
            "log",
            lines(neff),
            [(_handles(neff.values()), 1)],
            None,
        ),
        "vanilla_leptogenesis": (
            "Vanilla leptogenesis",
            X_N1,
            "log",
            vl,
            [(vl_starts, 1), (vl_k, 2)],
            None,
        ),
        "cosimp": (
            "Co-SIMP",
            r"$x_\chi = m_\chi/T$",
            "linear",
            [("cosimp_mu", INK, "-"), ("cosimp_muT", ORANGE, "-"), ("cosimp_f", BLUE, "-")],
            [(_handles([(MU, INK), (MU_T, ORANGE), (F, BLUE)]), 1)],
            None,
        ),
        "semiproduction": (
            "Semiproduction",
            X_PHI2,
            "log",
            [
                ("semiproduction_mu", INK, "-"),
                ("semiproduction_muT", ORANGE, "-"),
                ("semiproduction_f", BLUE, "-"),
            ],
            [(_handles([(MU, INK), (MU_T, ORANGE), (F, BLUE)]), 1)],
            None,
        ),
        "coscattering": (
            "Coscattering full",
            X_PSI,
            "log",
            [("coscattering_mu", INK, "-"), ("coscattering_f", BLUE, "-")],
            [(_handles([(MU, INK), (F, BLUE)]), 1)],
            None,
        ),
        "thermalisation_cond": (
            "Scalar thermalisation",
            r"$t$",
            "linear",
            one("thermalisation_2to3_cond"),
            [],
            None,
        ),
        "neff_alp": (
            r"ALP $N_\text{eff}$",
            X_E,
            "log",
            lines(alp),
            [(_handles(alp.values()), 2)],
            "lower",
        ),
        "neff_reheating": ("Reheating", X_A, "log", lines(rh), [(_handles(rh.values()), 1)], None),
        "subthreshold_cond": ("Sub-threshold", X_PHI1, "log", one("subthreshold_cond"), [], None),
        "semiproduction_cond": (
            "Semiproduction",
            X_PHI2,
            "log",
            one("semiproduction_cond"),
            [],
            None,
        ),
        "coscattering_cond": (
            "Coscattering",
            X_PSI,
            "log",
            [("coscattering_cond_mu_boltzmann", GREY, "-"), ("coscattering_cond_f", BLUE, "-")],
            [(_handles([(r"NBE$_\mu$ (Boltzmann)", GREY), (F, BLUE)]), 1)],
            None,
        ),
    }


def _box(fig, ax, artist):
    """The artist's [[x0, y0], [x1, y1]] in axes fractions."""
    fig.canvas.draw()
    return ax.transAxes.inverted().transform(artist.get_window_extent())


def _covered(fig, ax, legs, x, y):
    """How many of the curves' points (data coordinates) sit under the legends."""
    px, py = ax.transAxes.inverted().transform(ax.transData.transform(np.column_stack([x, y]))).T
    n = 0
    for leg in legs:
        (x0, y0), (x1, y1) = _box(fig, ax, leg)
        n += int(((px >= x0) & (px <= x1) & (py >= y0) & (py <= y1)).sum())
    return n


def _stack(fig, ax, groups, where):
    """The legend groups at the upper or lower left, each flush against the one before."""
    legs, first = [], None
    for handles, ncol in groups if where == "upper" else groups[::-1]:
        kw = LEGEND_KW | dict(loc=f"{where} left", ncol=ncol)
        if first is not None:  # the first group's left edge, the previous group's far edge
            edge = _box(fig, ax, legs[-1])[0 if where == "upper" else 1, 1]
            kw |= dict(bbox_to_anchor=(first[0, 0], edge), borderaxespad=0.0)
        leg = ax.legend(handles=handles, **kw)
        ax.add_artist(leg)
        legs.append(leg)
        first = _box(fig, ax, leg) if first is None else first
    return legs


def page(pdf, name, spec):
    label, xlabel, xscale, lines, groups, loc = spec
    d = np.load(os.path.join(HERE, "loss", f"{name}.npz"))
    scale = R_PHI2 if xlabel == X_PHI2 else 1.0
    fig, ax = plt.subplots(figsize=FIGSIZE)
    fig.subplots_adjust(**MARGINS)  # the legend is measured in the final axes
    xs = np.concatenate([scale * d[f"x_{key}"] for key, _, _ in lines])
    eps = {key: np.sqrt(d[f"L_{key}"] / d[f"N_{key}"]) for key, _, _ in lines}
    ys = np.concatenate(list(eps.values()))
    for key, colour, ls in lines:
        ax.plot(scale * d[f"x_{key}"], eps[key], color=colour, ls=ls, lw=LW)
    ax.set(xscale=xscale, yscale="log", xlim=(xs.min(), xs.max()), ylim=YLIM)
    ax.yaxis.set_major_locator(FixedLocator(YTICKS))
    ax.yaxis.set_minor_locator(FixedLocator(YTICKS[:-1] * 10))  # the odd decades
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(xlabel, labelpad=1)
    ax.tick_params(axis="x", pad=2)
    ax.set_ylabel(r"$\sqrt{L/N}$")
    ax.yaxis.set_label_coords(YLABEL_X, 0.5)
    for tick in YTICKS:  # grid lines at the labelled decades
        ax.axhline(tick, zorder=0, **GRID_LINE)
    ax.text(
        0.98,
        0.96,
        label + " (C)" * (name in COND),
        transform=ax.transAxes,
        ha="right",
        va="top",
        bbox=dict(facecolor="white", edgecolor="none", pad=1.0),  # legible over a curve
    )
    if groups:  # upper or lower left, where they cover fewer points
        best = None
        for where in [loc] if loc else ("upper", "lower"):
            legs = _stack(fig, ax, groups, where)
            covered = _covered(fig, ax, legs, xs, ys)
            for leg in legs:
                leg.remove()
            if best is None or covered < best[1]:
                best = (where, covered)
        _stack(fig, ax, groups, best[0])
    if xscale == "linear":  # few ticks, the one at the right edge inside the page
        ax.xaxis.set_major_locator(MaxNLocator(3, steps=[1, 2, 5, 10]))
        fig.canvas.draw()
        for tick in ax.get_xticklabels():
            if np.isclose(tick.get_position()[0], xs.max(), rtol=1e-3):
                tick.set_horizontalalignment("right")
    save(fig, pdf, MARGINS)


def main():
    with PdfPages(os.path.join(HERE, "loss.pdf"), metadata={"CreationDate": None}) as pdf:
        for name, spec in _pages().items():
            page(pdf, name, spec)


if __name__ == "__main__":
    main()
