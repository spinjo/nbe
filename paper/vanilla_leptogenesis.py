"""Vanilla N1 leptogenesis in 2605.16540's setup (decays + Delta L = 1 top scatterings), six pages.
Pages 1-2: |N_B-L|(z) at K = 0.1 and 10 after 2605 Fig. 5, NBE_f, NBE_mu and ULYSSES v3.0.2, both
starts. Pages 3-4: f_N1(z, y) at K = 0.1 from f_N1(z0) = 0. Pages 5-6: the conditional marches over
K, the final efficiency kappa_f and the Davidson-Ibarra bound M1_min (the conditional runs read off
their saved states every 0.01 decade, vanilla_leptogenesis/eval.py).
Reads vanilla_leptogenesis/, writes vanilla_leptogenesis.pdf.
"""

import csv
import os
import re

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, LogLocator, NullFormatter
from style import LEGEND, grid, save, use_house_style

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "vanilla_leptogenesis")
PANELS = (  # K, reference file tag, label
    (0.1, "k0p1", "Weak washout"),
    (10.0, "k10", "Strong washout"),
)
METHODS = {"NBE_f": "f", "NBE_mu": "mu"}  # method -> file tag
RUN_FILE = "{kind}_{ic}_k{K:g}.npz"
COND_FILE = "cond_{kind}_{ic}.npz"
U302_FIG5 = {
    "zero": "reference_ulysses302_cases2_fig5_{tag}.csv",
    "thermal": "reference_ulysses302_cases2_fig5_thermal_{tag}.csv",
}
U302_KAPPA = "reference_ulysses302_kappa.csv"
NBE_EPS = 1e-6  # the nbe runs' epsilon; N_B-L is linear in it

Z_LIM = (1e-2, 20.0)
Y_LIM = (3e-13, 4e-4)
Y_TICKS = (1e-12, 1e-10, 1e-8, 1e-6)
X_TICKS = (1e-2, 1e-1, 1.0, 1e1)
RATIO_FLOOR = {"k0p1": 3e-15, "k10": 3e-13}  # X / NBE_f - 1 shown where both |N_B-L| exceed it
RATIO_LIM = (-0.7, 0.35)
RATIO_TICKS = (-0.6, -0.3, 0.0, 0.3)
FLIP_MASK = 0.25  # the ratio is hidden around a sign flip below this fraction of the segment's peak

IC_LABEL = {
    "zero": r"$f^{(N_1)}(x_{N_1,0}) = 0$",
    "thermal": r"$f^{(N_1)}(x_{N_1,0}) = f^{(N_1)}_\mathrm{eq}$",
}
IC_COLOR = {"zero": "#d62728", "thermal": "#1f77b4"}

K_LIM = (0.1, 10.0)
K_TICKS = (0.1, 1.0, 10.0)
K_LABEL = r"$K = \Gamma_{N_1}/H(T = m_{N_1})$"
KAPPA_LIM = (1e-2, 1.3)
KAPPA_TICKS = (1e-1, 1.0)
DKAPPA_LIM = (-0.03, 0.11)
DKAPPA_TICKS = (0.0, 0.05, 0.1)
# Davidson-Ibarra: eta_B = (a_sph / f) N_B-L, eps_DI = 3 M1 m_atm / (16 pi v^2) at m_1 = 0
ETA_B = 6.12e-10
SPH = (28 / 79) * (86 / 2387)
M_ATM = 0.0501
EPS_DI_PER_GEV = 3 * M_ATM * 1e-9 / (16 * np.pi * 174.0**2)
M1_LIM = (7e8, 1.1e11)
M1_TICKS = (1e9, 1e10, 1e11)

SPEC_K = 0.1
Y_READ = np.geomspace(0.03, 40.0, 25)
SPEC_Z = (0.1, 1.0, 3.0, 10.0)
SPEC_LABEL = rf"$K = {SPEC_K:g}$" "\n" r"$f^{(N_1)}(x_{N_1,0}) = 0$"
SPEC_Y_LIM = (0.1, 40.0)
SPEC_G_LIM = (0.0, 1.1)
SPEC_C0, SPEC_C1 = 0.12, 0.85
MAP_Y_LIM = (0.3, 40.0)
MAP_G_MAX = 0.9
MAP_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "white_turbo", ["white", *plt.get_cmap("turbo")(np.linspace(0.1, 0.9, 8))]
)
MAP_AX, MAP_CAX = (0.15, 0.165, 0.64, 0.80), (0.81, 0.165, 0.03, 0.80)

FONTSIZE = 16
FIGSIZE = (5.6, 3.92)
MARGINS = dict(left=0.195, right=0.965, top=0.965, bottom=0.165)
HEIGHTS = (3, 1)
YLABEL_X = -0.2
LW = 1.9
EQ = dict(ls=":", lw=1.9)
REF = dict(ls="--", lw=1.4)
U_LINE = dict(ls="--", lw=1.4, marker="s", ms=4.0, mec="white", mew=0.5)
X_LABEL = r"$x_{N_1} = m_{N_1}/T$"
Y_LABEL = r"$|N_{B-L}|$"
RATIO_LABEL = r"$\delta_\mathrm{rel}$"

use_house_style(FONTSIZE)


def _csv(name, dtype=float):
    with open(os.path.join(DATA, name)) as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    return {key: np.array([r[key] for r in rows], dtype=dtype) for key in rows[0]}


def _header_eps(name):
    with open(os.path.join(DATA, name)) as f:
        return float(re.search(r"eps = (\S+),", f.readline())[1])


def _loglog(z, n, at):
    """|n| log-log interpolated at z = at; an exact 0 in n reads as 0 next to it."""
    with np.errstate(divide="ignore"):
        return np.exp(np.interp(np.log(at), np.log(z), np.log(np.abs(n))))


def _within(K, lo, hi):
    return (K >= lo * (1 - 1e-9)) & (K <= hi * (1 + 1e-9))


def load_nbe(method, ic, K, eps):
    """(z, N_B-L at epsilon eps) of one unconditional nbe run."""
    path = os.path.join(DATA, RUN_FILE.format(kind=METHODS[method], ic=ic, K=K))
    with np.load(path) as run:
        return run["z"], run["N_BL"] * eps / NBE_EPS


def load_u302():
    """{(K tag, start): (z, N_B-L)} of the ULYSSES v3.0.2 runs, and their epsilon."""
    out = {}
    for _, tag, _ in PANELS:
        for ic, pattern in U302_FIG5.items():
            name = pattern.format(tag=tag)
            r = _csv(name)
            out[tag, ic] = (r["z"], r["N_BL"])
    return out, _header_eps(name)


def load_kappa():
    """{start: (K, kappa_f)} of the ULYSSES v3.0.2 table."""
    t = _csv(U302_KAPPA, str)
    out = {}
    for ic in IC_COLOR:
        sel = t["ic"] == ic
        K, eps, bl = (t[c][sel].astype(float) for c in ("K", "eps", "N_BL"))
        out[ic] = (K, 4.0 / 3.0 * bl / eps)
    return out


def load_cond():
    """{(method, start): (K, kappa_f)} of the conditional marches' dense readout on K_LIM."""
    out = {}
    for method, kind in METHODS.items():
        for ic in IC_COLOR:
            with np.load(os.path.join(DATA, COND_FILE.format(kind=kind, ic=ic))) as run:
                K, bl = run["K"], run["N_BL"]
            drawn = _within(K, *K_LIM)
            out[method, ic] = (K[drawn], 4.0 / 3.0 * bl[drawn] / NBE_EPS)
    return out


def load_spectra():
    """{method: (z, f_N on Y_READ)} of the two weak-washout runs from f_N1(z0) = 0."""
    out = {}
    for method, kind in METHODS.items():
        path = os.path.join(DATA, RUN_FILE.format(kind=kind, ic="zero", K=SPEC_K))
        with np.load(path) as run:
            out[method] = (run["z"], run["f_N"])
    return out


def flip_mask(n):
    """True between the peaks around the sign flip where |n| is below FLIP_MASK of its segment's
    peak."""
    i_peak = int(np.argmax(n))
    i_flip = i_peak + int(np.argmin(n[i_peak:]))
    i_post = i_flip + int(np.argmax(n[i_flip:]))
    seg_peak = np.where(np.arange(n.size) < i_flip, n[i_peak], n[i_post])
    near = (np.arange(n.size) > i_peak) & (np.arange(n.size) < i_post)
    return near & (n < FLIP_MASK * seg_peak)


def ratio(nbe, ref, ic, floor):
    """(z, |X|/|NBE_f| - 1) at X's points; nan below the floor, before NBE_f's first step and, for
    the zero start, around and between the two curves' sign flips."""
    zb, nb = nbe[0], np.abs(nbe[1])
    zr, nr = ref[0], np.abs(ref[1])
    sel = (zr >= zb[1]) & (zr <= zb[-1])
    zr, nr = zr[sel], nr[sel]
    at = _loglog(zb[1:], nb[1:], zr)
    with np.errstate(divide="ignore"):
        res = nr / at - 1.0
    hide = (nr < floor) | (at < floor)
    if ic == "zero":
        z_flip = [zr[int(np.argmax(n)) + int(np.argmin(n[int(np.argmax(n)) :]))] for n in (nr, at)]
        hide |= flip_mask(nr) | flip_mask(at) | ((zr >= min(z_flip)) & (zr <= max(z_flip)))
    res[hide] = np.nan
    return zr, res


def method_handles(names, ulysses=REF):
    style = {
        "NBE_mu": dict(EQ, color="k", label=r"NBE$_\mu$"),
        "ULYSSES": dict(ulysses, color="k", label="ULYSSES"),
        "NBE_f": dict(color="k", lw=LW, label=r"NBE$_f$"),
    }
    return [Line2D([], [], **style[name]) for name in names]


def ic_handles():
    return [Line2D([], [], color=IC_COLOR[ic], lw=LW, label=IC_LABEL[ic]) for ic in IC_COLOR]


def page(pdf, K, tag, label, curves):
    """Pages 1-2: |N_B-L|(z) of NBE_f, NBE_mu and ULYSSES for both starts; below X/NBE_f - 1."""
    fig, (ax, axr) = plt.subplots(
        2, 1, figsize=FIGSIZE, sharex=True, height_ratios=HEIGHTS, gridspec_kw={"hspace": 0.0}
    )
    for ic, (nbe, eq, ref) in curves.items():
        color = IC_COLOR[ic]
        ax.plot(nbe[0][1:], np.abs(nbe[1][1:]), color=color, lw=LW, zorder=2)  # z0: N_B-L = 0
        ax.plot(eq[0][1:], np.abs(eq[1][1:]), color=color, zorder=2, **EQ)
        ax.plot(ref[0], np.abs(ref[1]), zorder=3, **dict(REF, color=color))
        for style, curve in ((REF, ref), (EQ, eq)):
            axr.plot(*ratio(nbe, curve, ic, RATIO_FLOOR[tag]), zorder=4, **dict(style, color=color))
    axr.axhline(0.0, color="k", lw=0.8, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(*Y_LIM)
    ax.yaxis.set_major_locator(FixedLocator(Y_TICKS))
    ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=(1.0,), numticks=40))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel(Y_LABEL)
    ax.text(
        0.965,
        0.06,
        f"{label}\n($K = {K:g}$)",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        linespacing=1.3,
    )
    methods = method_handles(("NBE_mu", "ULYSSES", "NBE_f"))
    ax.add_artist(ax.legend(handles=methods, loc="upper left", **LEGEND))
    ax.legend(handles=ic_handles(), loc="upper right", **LEGEND)
    axr.set_ylim(*RATIO_LIM)
    axr.yaxis.set_major_locator(FixedLocator(RATIO_TICKS))
    axr.set_ylabel(RATIO_LABEL)
    for a in (ax, axr):
        a.yaxis.set_label_coords(YLABEL_X, 0.5)
    axr.set_xscale("log")
    axr.set_xlim(*Z_LIM)
    axr.xaxis.set_major_locator(FixedLocator(X_TICKS))
    axr.xaxis.set_minor_formatter(NullFormatter())
    axr.set_xlabel(X_LABEL)
    save(fig, pdf, MARGINS)


def _at_k(K, v, at):
    """v at the readout points K nearest to at."""
    return v[np.abs(np.log(K)[None, :] - np.log(at)[:, None]).argmin(axis=1)]


def page_k(
    pdf, cond, transform, y_lim, y_ticks, ylabel, legend_locs, ulysses=None, ylabel_x=YLABEL_X
):
    """Pages 5-6: transform(kappa_f) of the conditional readout against K for both starts; with
    ulysses {start: (K, kappa_f)}, its curve and below X / NBE_f - 1 at the same start."""
    if ulysses is not None:
        fig, (ax, axr) = plt.subplots(
            2, 1, figsize=FIGSIZE, sharex=True, height_ratios=HEIGHTS, gridspec_kw={"hspace": 0.0}
        )
        axr.axhline(0.0, color="k", lw=0.8, zorder=1)
        axes = (ax, axr)
    else:
        fig, ax = plt.subplots(figsize=FIGSIZE)
        axes = (ax,)
    for ic, color in IC_COLOR.items():
        K = cond["NBE_f", ic][0]
        y = {method: transform(cond[method, ic][1]) for method in METHODS}
        if ulysses is not None:
            Ku, yu = ulysses[ic][0], transform(ulysses[ic][1])
            ax.plot(Ku, yu, color=color, zorder=3, **U_LINE)
            m = _within(Ku, K[0], K[-1])
        ax.plot(K, y["NBE_f"], color=color, lw=LW, zorder=5)
        ax.plot(K, y["NBE_mu"], color=color, zorder=4, **EQ)
        if ulysses is not None:
            axr.plot(K, y["NBE_mu"] / y["NBE_f"] - 1, color=color, zorder=4, **EQ)
            r_u = yu[m] / _at_k(K, y["NBE_f"], Ku[m]) - 1
            axr.plot(Ku[m], r_u, color=color, zorder=3, **U_LINE)
    ax.set_yscale("log")
    ax.set_ylim(*y_lim)
    ax.yaxis.set_major_locator(FixedLocator(y_ticks))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel(ylabel)
    ax.add_artist(ax.legend(handles=ic_handles(), loc=legend_locs[0], **LEGEND))
    names = ("NBE_mu", "NBE_f") if ulysses is None else ("NBE_mu", "ULYSSES", "NBE_f")
    ax.legend(handles=method_handles(names, U_LINE), loc=legend_locs[1], **LEGEND)
    if ulysses is not None:
        axr.set_ylim(*DKAPPA_LIM)
        axr.yaxis.set_major_locator(FixedLocator(DKAPPA_TICKS))
        axr.set_ylabel(RATIO_LABEL)
    for a in axes:
        a.yaxis.set_label_coords(ylabel_x, 0.5)
        grid(a)
    axes[-1].set_xscale("log")
    axes[-1].set_xlim(*K_LIM)
    axes[-1].xaxis.set_major_locator(FixedLocator(K_TICKS))
    axes[-1].xaxis.set_minor_formatter(NullFormatter())
    axes[-1].set_xlabel(K_LABEL)
    save(fig, pdf, MARGINS)


def m1_min(kappa):
    """The Davidson-Ibarra lower bound on M1 [GeV] for an efficiency kappa_f."""
    return ETA_B / (SPH * EPS_DI_PER_GEV * 0.75 * kappa)


def _f_eq(z, y):
    return 1.0 / (np.exp(np.hypot(z, y)) + 1.0)


def _at_z(run, z):
    """f_N on Y_READ at z: ln f linear in ln z between the two commits around it."""
    zs, f = run
    lz = np.log(zs)
    i = int(np.clip(np.searchsorted(lz, np.log(z)), 1, len(lz) - 1))
    w = (np.log(z) - lz[i - 1]) / (lz[i] - lz[i - 1])
    return np.exp((1 - w) * np.log(f[i - 1]) + w * np.log(f[i]))


def _shape(z, f_nodes, y):
    """Normalised y^3 f at y (int dln y = 1): ln(f/f_eq) linear in ln y between the nodes, times
    f_eq."""
    f = np.exp(np.interp(np.log(y), np.log(Y_READ), np.log(f_nodes / _f_eq(z, Y_READ)))) * _f_eq(
        z, y
    )
    g = y**3 * f
    return g / np.trapezoid(g, np.log(y))


def _mean_y(g, y):
    return np.trapezoid(g * y, np.log(y), axis=-1) / np.trapezoid(g, np.log(y), axis=-1)


def page_spectra(pdf, spectra, y):
    """Page 3: normalised y^3 f_N1(y) at SPEC_Z, NBE_f solid, NBE_mu dotted."""
    fig, ax = plt.subplots(figsize=FIGSIZE)
    cmap = plt.get_cmap("viridis")
    colours = {
        z: cmap(SPEC_C0 + (SPEC_C1 - SPEC_C0) * k / (len(SPEC_Z) - 1)) for k, z in enumerate(SPEC_Z)
    }
    for z in SPEC_Z:
        g = {method: _shape(z, _at_z(run, z), y) for method, run in spectra.items()}
        ax.plot(y, g["NBE_mu"], color=colours[z], zorder=2, **EQ)
        ax.plot(y, g["NBE_f"], color=colours[z], lw=LW, zorder=3)
    ax.set(xscale="log", xlim=SPEC_Y_LIM, ylim=SPEC_G_LIM)
    ax.set_xlabel(r"$y$")
    ax.set_ylabel(r"Normalised $y^3 f^{(N_1)}(y)$")
    ax.yaxis.set_label_coords(YLABEL_X, 0.5)
    styles = method_handles(("NBE_mu", "NBE_f"))
    zs = [Line2D([], [], color=colours[z], lw=LW, label=f"$x_{{N_1}} = {z:g}$") for z in SPEC_Z]
    ax.legend(handles=styles + zs, loc="upper left", **LEGEND)
    ax.text(0.96, 0.95, SPEC_LABEL, transform=ax.transAxes, ha="right", va="top")
    save(fig, pdf, MARGINS)


def page_map(pdf, spectra, y):
    """Page 4: NBE_f's normalised y^3 f_N1 over (z, y); the mean y of NBE_f and of NBE_mu."""
    zs, f = spectra["NBE_f"]
    g = np.array([_shape(z, fz, y) for z, fz in zip(zs, f, strict=True)])
    ze, fe = spectra["NBE_mu"]
    g_eq = np.array([_shape(z, fz, y) for z, fz in zip(ze, fe, strict=True)])
    fig = plt.figure(figsize=FIGSIZE)
    ax, cax = fig.add_axes(MAP_AX), fig.add_axes(MAP_CAX)
    mesh = ax.pcolormesh(
        zs, y, g.T, cmap=MAP_CMAP, vmin=0.0, vmax=MAP_G_MAX, shading="gouraud", rasterized=True
    )
    ax.plot(zs, _mean_y(g, y), color="k", lw=LW, label=r"NBE$_f$ $\langle y\rangle$")
    ax.plot(ze, _mean_y(g_eq, y), color="k", label=r"NBE$_\mu$ $\langle y\rangle$", **EQ)
    ax.set(xscale="log", yscale="log", xlim=Z_LIM, ylim=MAP_Y_LIM)
    ax.xaxis.set_major_locator(FixedLocator(X_TICKS))
    ax.set_xlabel(X_LABEL)
    ax.set_ylabel(r"$y$")
    handles, labels = ax.get_legend_handles_labels()  # NBE_mu on top, as on pages 1-3
    ax.legend(handles[::-1], labels[::-1], loc="upper left", **LEGEND)
    ax.text(0.96, 0.95, SPEC_LABEL, transform=ax.transAxes, ha="right", va="top")
    fig.colorbar(mesh, cax=cax, label=r"Normalised $y^3 f^{(N_1)}(y)$")
    save(fig, pdf, MARGINS)


def main():
    u302, eps = load_u302()
    with PdfPages(
        os.path.join(HERE, "vanilla_leptogenesis.pdf"), metadata={"CreationDate": None}
    ) as pdf:
        for K, tag, label in PANELS:
            curves = {
                ic: (load_nbe("NBE_f", ic, K, eps), load_nbe("NBE_mu", ic, K, eps), u302[tag, ic])
                for ic in IC_COLOR
            }
            page(pdf, K, tag, label, curves)
        spectra, y = load_spectra(), np.geomspace(*Y_READ[[0, -1]], 600)
        page_spectra(pdf, spectra, y)
        page_map(pdf, spectra, y)
        cond = load_cond()
        page_k(
            pdf, cond, lambda k: k, KAPPA_LIM, KAPPA_TICKS, r"$\kappa_\mathrm{f}$",
            ("lower left", "upper right"), ulysses=load_kappa(),
        )  # fmt: skip
        page_k(
            pdf, cond, m1_min, M1_LIM, M1_TICKS, r"$m_{N_1}^{\mathrm{min}}$ [GeV]",
            # the stacked m_N1^min label clears the page edge
            ("upper left", "upper right"), ylabel_x=-0.17,
        )  # fmt: skip


if __name__ == "__main__":
    main()
