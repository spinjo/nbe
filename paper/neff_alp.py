"""Delta N_eff of a freeze-in ALP against its coupling (Barbieri et al., arXiv:2602.11100 Fig. 6): p1 against
f_a for the lepton channels (c_l = 1), p2 against g_agamma for Primakoff production at five T_in. NBE
conditional curves (lines: the mean of two seeds, one march each, read off the saved networks at x_end every
0.025 decade), NBE unconditional points (dots: one run per coupling) and the digitised 2602 curves (dashed),
with NBE / Barbieri below; every NBE run on 2602's fixed SM bath (2.8), one source tree. Self-checks: the line
against the dots, each seed and the mean, and the g^2 slope of Primakoff freeze-in. Reads neff_alp/{*.npz,
reference_2602_fig6_*.csv}, writes neff_alp.pdf.
"""

import json
import os

import matplotlib
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator
from scipy.interpolate import CubicSpline
from style import use_house_style

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "neff_alp")
SOURCE = "d79285e466"  # beans_source_hash of every run (test16d)
LEPTONS = ("e", "mu", "tau")
T_IN = ("0.1", "1", "10", "100", "1000")
N_ROWS = 21  # conditional eval rows per curve (the march's readout)
DENSE_STEP = 0.025  # decades between the dense rows, the 21 among them
SEEDS = (0, 1)  # conditional runs per curve; the line is their mean
TOL_MEAN = 0.01  # the line (dense rows) at the dots vs the dots
TOL_SEED = 0.02  # each seed's dense rows, same check (~3 sd of the seed scatter)
SLOPE_TOL = 0.02  # Primakoff freeze-in dN ∝ g^2 at the small-g rows (T_in <= 1 GeV)

# page geometry, fonts and legend layout of paper/equilibrium.py (two panels 3:1, no gap)
FONTSIZE = 16
FIGSIZE = (5.6, 3.92)
MARGINS = dict(left=0.17, right=0.965, top=0.965, bottom=0.165)
HEIGHTS = (3, 1)
YLABEL_X = -0.13
LEGEND = dict(
    frameon=False,
    handlelength=1.6,
    handletextpad=0.4,
    labelspacing=0.25,
    borderpad=0.2,
    borderaxespad=0.6,
)
LW = 1.9
DOT = dict(marker="o", ls="none", ms=4.5, mec="white", mew=0.5)
# the curve colours of 2602 Fig. 6 (matplotlib tab10, read off the vector figures with mutool trace)
LEPTON_COLOUR = {"e": "#1f77b4", "mu": "#ff7f0e", "tau": "#2ca02c"}
TIN_COLOUR = {
    "1000": "#d62728",
    "100": "#9467bd",
    "10": "#e377c2",
    "1": "#bcbd22",
    "0.1": "#17becf",
}
LEPTON_LABEL = {"e": "$e$", "mu": r"$\mu$", "tau": r"$\tau$"}
TIN_LABEL = {
    "1000": r"$10^3$ GeV",
    "100": "100 GeV",
    "10": "10 GeV",
    "1": "1 GeV",
    "0.1": "100 MeV",
}
INK = "0.35"
RATIO_YLIM = (0.8, 2.2)
RATIO_YLIM_PRIM = (0.8, 3.2)

use_house_style(FONTSIZE)  # one size for every label, legends included


def _csv(name):
    with open(os.path.join(DATA, f"reference_{name}.csv")) as f:
        lines = [line for line in f if not line.startswith("#")]
    return np.genfromtxt(lines, delimiter=",", names=True, dtype=None, encoding=None)


def _loglog(x, xp, fp):
    """Cubic spline in log-log, nan outside [xp.min(), xp.max()] (1e-5 slack: the dots sit on the dense
    grid to 3e-6 decades)."""
    x = np.asarray(x, float)
    inside = (x >= xp.min() * (1 - 1e-5)) & (x <= xp.max() * (1 + 1e-5))
    out = 10 ** CubicSpline(np.log10(xp), np.log10(fp))(np.log10(x))
    return np.where(inside, out, np.nan)


def _cond(curve, channel, t_in=None):
    """The curve's conditional runs: (coupling, dN per row and seed) on the 21 march rows and on the dense rows,
    after the checks on what each npz claims (the dense rows reproduce the run's own rows)."""
    coupling, dn, dense, dn_dense = None, [], None, []
    for s in SEEDS:
        with (
            np.load(os.path.join(DATA, f"neff_alp__cond_{curve}_s{s}.npz")) as d,
            np.load(os.path.join(DATA, f"neff_alp__cond_{curve}_s{s}_dense.npz")) as e,
        ):
            meta, meta_e = json.loads(str(d["meta"])), json.loads(str(e["meta"]))
            on = [int(np.argmin(np.abs(e["coupling"] / c - 1))) for c in d["coupling"]]
            ok = (
                meta["beans_source_hash"] == SOURCE
                and meta["channel"] == channel
                and meta["seed"] == s
                and (t_in is None or f"{meta['t_in_gev']:g}" == t_in)
                and d["dneff"].shape[1] == N_ROWS
                and (coupling is None or np.array_equal(d["coupling"], coupling))
                and meta_e["run_name"] == meta["run_name"]
                and np.allclose(np.diff(np.log10(e["coupling"])), DENSE_STEP, rtol=1e-6)
                and (dense is None or np.array_equal(e["coupling"], dense))
                and np.allclose(e["coupling"][on], d["coupling"], rtol=1e-9)
                and np.allclose(e["dneff"][on], d["dneff"][-1], rtol=1e-9)
            )
            if not ok:
                raise SystemExit(f"{curve} s{s}: npz is not the conditional run it should be")
            coupling, dense = d["coupling"], e["coupling"]
            dn.append(d["dneff"][-1])
            dn_dense.append(e["dneff"])
    dn, dn_dense = np.array(dn), np.array(dn_dense)
    print(
        f"{curve}: seed spread per dense row max {100 * np.abs(dn_dense[1] / dn_dense[0] - 1).max():.2f} %"
    )
    return coupling, dn, dense, dn_dense


def _gate(name, x, dns, xb, db):
    """The line (dense rows x, dN per seed dns) read at the dots on its axis against the dots (xb, db): each
    seed within TOL_SEED, their mean within TOL_MEAN."""
    on = np.isfinite(_loglog(xb, x, dns[0]))
    if on.sum() < 2:
        raise SystemExit(f"{name}: fewer than two dots on the conditional axis")
    r_seeds = np.array([_loglog(xb[on], x, v) / db[on] - 1 for v in dns])
    r_mean = _loglog(xb[on], x, dns.mean(0)) / db[on] - 1
    worst_seed, worst_mean = np.abs(r_seeds).max(), np.abs(r_mean).max()
    print(
        f"{name} vs {on.sum()} dots: mean max {100 * worst_mean:.2f} %, seeds max {100 * worst_seed:.2f} %"
    )
    if worst_seed > TOL_SEED or worst_mean > TOL_MEAN:
        raise SystemExit(
            f"{name}: conditional rows off (mean {worst_mean:.4f}, seeds {worst_seed:.4f})"
        )


def _unconditional():
    with np.load(os.path.join(DATA, "neff_alp__unconditional.npz")) as d:
        u = {k: d[k] for k in d.files if k != "meta"}
    if not (u["source"] == SOURCE).all():
        raise SystemExit("unconditional rows from another source tree")
    return u


def _pick(u, channel, t_in=None):
    m = u["channel"] == channel
    if t_in is not None:
        m &= np.isclose(u["t_in_gev"], float(t_in))
    order = np.argsort(u["coupling"][m])
    return u["coupling"][m][order], u["dneff"][m][order]


def _axes():
    fig, (ax, axr) = plt.subplots(
        2, 1, figsize=FIGSIZE, sharex=True, height_ratios=HEIGHTS, gridspec_kw={"hspace": 0.0}
    )
    for a in (ax, axr):
        a.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylabel(r"$\Delta N_\text{eff}$")
    # 1e-2 would sit on the ratio panel's top label
    ax.yaxis.set_major_locator(FixedLocator([0.1, 1.0]))
    axr.axhline(1.0, color=INK, lw=0.8, zorder=0)
    axr.set_ylabel(r"NBE / Ref.")
    ax.yaxis.set_label_coords(YLABEL_X, 0.5)
    axr.yaxis.set_label_coords(YLABEL_X, 0.5)
    return fig, ax, axr


def _style_legend(ax, loc):
    handles = [
        Line2D([], [], color=INK, lw=1.2, ls="--", label="Barbieri et al."),
        Line2D([], [], color=INK, label="NBE", **DOT),
        Line2D([], [], color=INK, lw=LW, label="NBE (conditional)"),
    ]
    return ax.legend(handles=handles, loc=loc, **LEGEND)


def _draw(ax, axr, c, x, dn, xb, db, fx, fy):
    """Conditional curve (line), unconditional points (dots), 2602 (dashed); NBE / 2602 on 2602's range."""
    ax.plot(fx, fy, "--", color=c, lw=1.2, zorder=2)
    ax.plot(x, dn, color=c, lw=LW, zorder=3)
    ax.plot(xb, db, color=c, zorder=4, **DOT)
    on = (x >= fx.min()) & (x <= fx.max())
    axr.plot(x[on], dn[on] / _loglog(x[on], fx, fy), color=c, lw=LW, zorder=3)
    on = (xb >= fx.min()) & (xb <= fx.max())
    axr.plot(xb[on], db[on] / _loglog(xb[on], fx, fy), color=c, zorder=4, **DOT)


def page_leptons(pdf, u):
    fig6 = _csv("2602_fig6_left")  # digitised (vector) 2602 Fig. 6 left
    fig, ax, axr = _axes()
    for ch in LEPTONS:
        c = LEPTON_COLOUR[ch]
        _, _, fa, dns = _cond(ch, ch)
        dn = dns.mean(0)
        fb, db = _pick(u, ch)
        _gate(ch, fa, dns, fb, db)
        sel = fig6["curve"] == ch
        fx, fy = 10 ** fig6["log10_fa_gev"][sel], 10 ** fig6["log10_delta_neff"][sel]
        _draw(ax, axr, c, fa, dn, fb, db, fx, fy)
        ax.plot([], [], color=c, lw=LW, label=LEPTON_LABEL[ch])
    ax.set_xlim(1e3, 1e8)
    ax.set_ylim(1e-2, 4)
    leg = ax.legend(loc="upper right", **LEGEND)
    ax.add_artist(leg)
    _style_legend(ax, "lower left")
    axr.set_ylim(*RATIO_YLIM)
    axr.set_xlabel(r"$f_a$ [GeV]")
    fig.subplots_adjust(**MARGINS)
    pdf.savefig(fig)
    plt.close(fig)


def page_primakoff(pdf, u):
    # digitised (vector) 2602 Fig. 6 right, leptons + quarks above 1 GeV
    fig6 = _csv("2602_fig6_right")
    fig, ax, axr = _axes()
    for t in T_IN[::-1]:  # 2602's legend order, hot to cold
        c = TIN_COLOUR[t]
        g_rows, dn_rows, g, dns = _cond(f"prim_t{t}", "primakoff", t)
        dn = dns.mean(0)
        slope = np.polyfit(np.log(g_rows[:3]), np.log(dn_rows.mean(0)[:3]), 1)[0]  # 0.35 decade
        if float(t) <= 1 and abs(slope - 2) > SLOPE_TOL:  # above, the small-g rows near thermal
            raise SystemExit(f"T_in {t}: freeze-in slope at small g {slope:.3f}, not 2")
        gb, db = _pick(u, "primakoff", t_in=t)
        _gate(f"T_in {t}", g, dns, gb, db)
        sel = fig6["curve"] == f"tin_{t}"
        fx, fy = 10 ** fig6["log10_g_gev"][sel], 10 ** fig6["log10_delta_neff"][sel]
        _draw(ax, axr, c, g, dn, gb, db, fx, fy)
        ax.plot([], [], color=c, lw=LW, label=rf"$T_\text{{in}} = $ {TIN_LABEL[t]}")
    ax.set_xlim(1e-10, 1e-6)
    ax.set_ylim(1e-2, 1.5)
    # line styles: the page-1 legend (the pages pair as 2602 Fig. 6 left/right)
    ax.legend(loc="upper left", **LEGEND)
    axr.set_ylim(*RATIO_YLIM_PRIM)
    axr.set_xlabel(r"$g_{a\gamma}$ [GeV$^{-1}$]")
    fig.subplots_adjust(**MARGINS)
    pdf.savefig(fig)
    plt.close(fig)


def main():
    u = _unconditional()
    with PdfPages(os.path.join(HERE, "neff_alp.pdf"), metadata={"CreationDate": None}) as pdf:
        page_leptons(pdf, u)
        page_primakoff(pdf, u)


if __name__ == "__main__":
    main()
