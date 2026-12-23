"""Electrophilic Co-SIMP, chi chi e <-> chibar e (Smirnov, Beacom 2002.04038), at M = 150 keV,
<sigma v^2>_0 = 7.786e16 GeV^-5, kappa_self = 1.

p1: Y_chi(z), z = x_chi = m_chi/T: the paper's Eq. (1) at its constant <sigma v^2> (own solution),
NBE_mu, NBE_mu,T and NBE_f; lower panel Y_chi / Y_chi,NBE_f.
p2: y^3 f_chi(y) of p1's three runs at SPECTRA_Z (colour per z, line style per solver).
Reads cosimp/{f,muT,mu,spectra}.npz and cosimp/reference_moment.csv, writes cosimp.pdf.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator
from style import LEGEND, grid, save, use_house_style

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "cosimp")
NAME = "cosimp"
CURVES = ("mu", "muT", "f")  # = the npz names
Z_LIM, Y_LIM = (8.0, 60.0), (1e-6, 3e-3)
Z_TICKS = (8, 10, 20, 30, 40, 60)
LOWER_LIM, LOWER_TICKS = (0.13, 1.6), (0.2, 0.5, 1.0)
SPECTRA_Z = (10.0, 14.0, 20.0, 60.0)  # freeze-out onset, steepest, late, frozen with the products
Q_LIM, S_LIM = (0.5, 200.0), (1e-9, 10.0)
S_TICKS = (1e-9, 1e-6, 1e-3, 1.0)
CMAP = "viridis"

FONTSIZE = 16
FIGSIZE = (5.6, 3.92)
MARGINS = dict(left=0.17, right=0.965, top=0.965, bottom=0.165)
HEIGHTS = (3, 1)
YLABEL_X = -0.13
LW, REF_LW = 1.9, 1.4
C = "#1f77b4"
ORANGE = "#ff7f0e"
INK = "0.35"
STYLE = {  # legend order
    "paper": dict(color=ORANGE, lw=REF_LW, ls="--", label=r"Smirnov \& Beacom"),
    "mu": dict(color=INK, lw=REF_LW, ls=":", label=r"NBE$_\mu$"),
    "muT": dict(color=INK, lw=REF_LW, ls="-.", label=r"NBE$_{\mu,T}$"),
    "f": dict(color=C, lw=LW, ls="-", label=r"NBE$_f$"),
}

use_house_style(FONTSIZE)


def _kw(key):
    return {k: v for k, v in STYLE[key].items() if k != "label"}


def loglog(x0, y0, x):
    """y0(x0) at x, linear in log-log."""
    return np.exp(np.interp(np.log(x), np.log(x0), np.log(y0)))


def load_run(curve):
    d = np.load(os.path.join(DATA, f"{curve}.npz"))
    return d["z"], d["Y"]


def load_reference():
    """Own solution of Eq. (1) (cosimp/reference_moment.py)."""
    path = os.path.join(DATA, "reference_moment.csv")
    with open(path) as fh:
        head = [ln for ln in fh if ln.startswith("#")]
    names = head[-1].lstrip("# ").strip().split(",")
    return dict(zip(names, np.loadtxt(path, delimiter=",").T, strict=True))


def z_axis(ax):
    ax.set_xscale("log")
    ax.set_xlim(*Z_LIM)
    ax.xaxis.set_major_locator(FixedLocator(Z_TICKS))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{t:g}" for t in Z_TICKS])


def two_panels():
    """Upper panel and the Y / Y_NBE_f panel below it, no gap."""
    fig, (ax, axr) = plt.subplots(
        2, 1, figsize=FIGSIZE, sharex=True, height_ratios=HEIGHTS, gridspec_kw={"hspace": 0.0}
    )
    axr.set_yscale("log")
    axr.axhline(1.0, **_kw("f"), zorder=5)
    axr.set_ylim(*LOWER_LIM)
    axr.yaxis.set_major_locator(FixedLocator(LOWER_TICKS))
    axr.yaxis.set_minor_locator(NullLocator())
    grid(axr, "y")
    axr.set_yticklabels([f"{t:g}" for t in LOWER_TICKS])
    axr.set_ylabel(r"$Y_\chi\,/\,Y_{\chi,{\rm NBE}_f}$")
    return fig, ax, axr


def save_two_panels(pdf, fig, ax, axr):
    # upper panel: no tick label on its bottom edge, where it would sit on the lower panel's top one
    lo, hi = ax.get_ylim()
    ax.set_yticks([t for t in ax.get_yticks() if lo * (1 + 1e-9) < t <= hi * (1 + 1e-9)])
    ax.set_ylim(lo, hi)
    for a in (ax, axr):
        a.yaxis.set_label_coords(YLABEL_X, 0.5)
    save(fig, pdf, MARGINS)


def page_yield(pdf, ref, runs):
    fig, ax, axr = two_panels()
    curves = {
        "paper": (ref["z"], ref["Y_eq1_const"], 6),
        "mu": (*runs["mu"], 3),
        "muT": (*runs["muT"], 3),
    }
    for key, (x, y, zo) in curves.items():
        ax.plot(x, y, **_kw(key), zorder=zo)
    ax.plot(*runs["f"], **_kw("f"), zorder=4)
    ax.set_yscale("log")
    ax.set_ylim(*Y_LIM)
    ax.set_ylabel(r"$Y_\chi(x_\chi)$")
    ax.legend(handles=[Line2D([], [], **v) for v in STYLE.values()], loc="upper right", **LEGEND)
    zn, yn = runs["f"]
    for key, (x, y, zo) in curves.items():
        axr.plot(x, y / loglog(zn, yn, x), **_kw(key), zorder=zo)
    axr.set_xlabel(r"$x_\chi = m_\chi/T$")
    z_axis(axr)
    save_two_panels(pdf, fig, ax, axr)


def load_spectra():
    """y^3 f per solver at SPECTRA_Z from the spectra npz of p1's runs."""
    d = np.load(os.path.join(DATA, "spectra.npz"))
    q = d["y"]
    out = {}
    for z in SPECTRA_Z:
        i = list(d["z"]).index(z)
        out[z] = {curve: q**3 * d[curve][i] for curve in CURVES}
    return q, out


def page_spectra(pdf, q, spectra):
    fig, ax = plt.subplots(figsize=FIGSIZE)
    cmap = plt.get_cmap(CMAP)
    colours = {z: cmap(0.85 * k / (len(SPECTRA_Z) - 1)) for k, z in enumerate(SPECTRA_Z)}
    for z, dens in spectra.items():
        for curve in CURVES:
            kw = {**_kw(curve), "color": colours[z]}
            ax.plot(q, dens[curve], **kw, zorder=3 if curve == "f" else 2)
    ax.set(xscale="log", yscale="log", xlim=Q_LIM, ylim=S_LIM)
    ax.set_xlabel(r"$y$")
    ax.set_ylabel(r"$y^3 f^{(\chi)}(y)$")
    ax.yaxis.set_label_coords(YLABEL_X, 0.5)
    ax.yaxis.set_major_locator(FixedLocator(S_TICKS))
    ax.yaxis.set_minor_locator(NullLocator())
    styles = [Line2D([], [], **{**_kw(c), "color": "k"}, label=STYLE[c]["label"]) for c in CURVES]
    zs = [Line2D([], [], color=colours[z], lw=LW, label=f"$x_\\chi = {z:g}$") for z in SPECTRA_Z]
    ax.add_artist(ax.legend(handles=zs, loc="upper right", **LEGEND))
    ax.legend(handles=styles, loc="upper left", **LEGEND)
    save(fig, pdf, MARGINS)


def main():
    runs = {k: load_run(k) for k in CURVES}
    with PdfPages(os.path.join(HERE, f"{NAME}.pdf"), metadata={"CreationDate": None}) as pdf:
        page_yield(pdf, load_reference(), runs)
        page_spectra(pdf, *load_spectra())


if __name__ == "__main__":
    main()
