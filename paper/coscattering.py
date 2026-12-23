"""Coscattering in singlet-triplet dark matter (Brümmer, arXiv:1910.01549, Fig. 3 left): Y_psi1(x)
at M = 500 GeV, m = 490 GeV, theta = 1.22e-6 in the paper's counting (nbe runs theta / sqrt 2 in
correct spin counting, the rate the paper computed). NBE_mu = psi1 in kinetic equilibrium at the
bath temperature, NBE_f = f_psi1 learned; (Boltzmann) runs on Maxwell-Boltzmann SM legs, the
statistics of Brümmer and micrOMEGAs; the others run full quantum statistics.
p1 "simple" (Brümmer's processes): Brümmer (digitised; he solves for f_psi1), NBE_mu, NBE_f
(Boltzmann) and NBE_f; lower panel (X - NBE_f) / NBE_f.
p2 "full" (micrOMEGAs' STFM inputs): micrOMEGAs 7.1.1, NBE_mu (Boltzmann), NBE_mu, NBE_f (simple)
(p1's NBE_f, thin; upper panel only, it sits ~ +100 % off) and NBE_f; lower panel as p1.
p3: psi1's spectrum y^3 f(y) of p2's runs normalised to unit area in ln y at SPECTRA_X,
NBE_mu (Boltzmann) (dash-dotted) and NBE_f (solid), one colour per x. y (p3, p4) is the comoving
momentum a p with a T = 1 at the runs' start, T = m: y = tau p/T, tau = a T > 1 once g_*s has
dropped.
p4: psi1's collision operator y^3 C[f](y) / (H n) of the same runs (coscattering/eval_gpu.py),
one panel and scale per x, n = int dy y^2 f as on p3: the area under a curve over ln y is d ln(n) /
d ln(a).
p5, p6: fields over (m, Delta m) from one conditional plane march per variant
(coscattering/eval.py), hatched where not computed below micrOMEGAs' coannihilation edge, white
above it. p5: theta where NBE_f gives Omega h^2 = 0.12;
p6: Omega_NBE_f / Omega_NBE_mu (Boltzmann) on that contour. Grey dashed contours at CONTOURS.
Reads coscattering/{<run>, spectra, <run>_collision, cond_<run>}.npz and
coscattering/reference_{fig3_full,scan,mo_edge}.csv, writes coscattering.pdf.
"""

import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredText
from scipy.interpolate import CubicSpline, RectBivariateSpline
from scipy.optimize import brentq
from style import LEGEND, grid, save, use_house_style

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "coscattering")
NAME = "coscattering"
RUNS = {  # p1 curve -> npz
    "eq_mu_simple": "simplified_mu",
    "learned_simple_mb": "simplified_f_boltzmann",
    "learned_simple": "simplified_f",
}
FIG3_RUNS = dict(eq_mu_mb="mu_boltzmann", eq_mu="mu", learned="f")  # p2-p6 curve -> npz
FIG3_ROW = "row_fig3"  # p2: micrOMEGAs' row at p1's point
X_LIM, Y_LIM = (5.0, 400.0), (1e-13, 1e-3)
SPECTRA_X = (10.0, 30.0, 100.0, 300.0)  # p3: before, at and after kinetic decoupling
Q_LIM, S_LIM = (1.0, 100.0), (0.0, 1.3)
C_PANELS = {  # p4: x -> (y range, ticks, corner of the x label)
    10.0: ((-14.5, 1.7), (-5, 0), "bottom"),
    30.0: ((-14.5, 1.7), (-5, 0), "bottom"),
    100.0: ((-0.17, 0.13), (0, 0.1), "bottom"),
    300.0: ((-0.003, 0.021), (0, 0.01), "top"),
}
C_LABEL_PAD = (0.025, 3)  # the x label from its corner: axes fraction, points
CMAP = "viridis"
LOWER_LIM, LOWER_TICKS = (-0.55, 0.1), (-0.4, -0.2, 0.0)
OMEGA_OBS = 0.12
OMEGA_PER_GEV_Y = 2.7420e8  # micrOMEGAs' Omega h^2 / (m Y_tot)
RATIO_LO, RATIO_HI = 1.0, 2.0  # 1 = the limit towards coannihilation
RATIO_LEVELS = (1.2, 1.4, 1.6, 1.8)
THETA_CLIM, RATIO_CLIM = (3e-7, 1e-5), (RATIO_LO, RATIO_HI)
CONTOURS = dict(p5=(5e-7, 1e-6, 2e-6, 5e-6), p6=RATIO_LEVELS)
CONTOUR = dict(colors="0.5", linestyles="--", linewidths=1.1)
M_SHOW = (200.0, 1000.0)  # p5, p6 x range; the padding rows beyond it absorb the box-edge error
DM_LIM_PLANE = (1.0, 35.0)  # from the box's lowest Delta m
EDGE_LABEL_M = 365.0
CORNER_PAD = 0.35  # p5, p6: the corner text to the axes [font sizes]
FINE = 161  # bicubic in (log m, v) per axis
PLANE_AX = (0.15, 0.165, 0.62, 0.80)  # axes (figure fractions)
PLANE_CAX = (0.79, 0.165, 0.03, 0.80)  # colour bar

FONTSIZE = 16
FIGSIZE = (5.6, 3.92)
MARGINS = dict(left=0.17, right=0.965, top=0.965, bottom=0.165)
HEIGHTS = (3, 1)
YLABEL_X = -0.13
SETUP_LABEL = dict(x=0.04, y=0.06, ha="left", va="bottom", fontsize=FONTSIZE)
LW, REF_LW = 1.9, 1.4
C = "#1f77b4"
ORANGE = "#ff7f0e"
INK = "0.35"
STYLE = {  # legend order
    "brummer": dict(color=ORANGE, lw=REF_LW, ls="--", label=r"Br\"ummer"),
    "mo": dict(color=ORANGE, lw=REF_LW, ls="--", label="micrOMEGAs"),
    "eq_mu_mb": dict(color=INK, lw=REF_LW, ls="-.", label=r"NBE$_\mu$ (Boltzmann)"),
    "eq_mu": dict(color=INK, lw=REF_LW, ls=":", label=r"NBE$_\mu$"),
    "learned_mb": dict(color=C, lw=REF_LW, ls="-.", label=r"NBE$_f$ (Boltzmann)"),
    "learned": dict(color=C, lw=LW, ls="-", label=r"NBE$_f$"),
    "learned_simple": dict(color=C, lw=REF_LW, ls="-", alpha=0.4, label=r"NBE$_f$ (Simplified)"),
}

use_house_style(FONTSIZE)


def _kw(key):
    return {k: v for k, v in STYLE[key].items() if k != "label"}


def _csv(name):
    """The non-comment lines of a reference csv, header first."""
    with open(os.path.join(DATA, name)) as f:
        return [ln for ln in f if not ln.startswith("#")]


def _brummer():
    body = _csv("reference_fig3_full.csv")
    d = dict(zip(body[0].strip().split(","), np.loadtxt(body[1:], delimiter=",").T, strict=True))
    return d["x"], d["Y_chi_full"]  # the source's chi = psi1


def _mo_fig3():
    """micrOMEGAs' Y_psi1 on its own x nodes at FIG3_ROW (Y_tot - Y_psi2)."""
    rows = [ln.strip().split(",") for ln in _csv("reference_scan.csv")[1:]]
    r = np.array([[float(v) for v in row[4:]] for row in rows if row[0] == FIG3_ROW])
    ypsi1 = r[:, 1] - r[:, 2]
    ok = np.isfinite(ypsi1)
    return r[ok, 0], ypsi1[ok]


def _npz(run):
    """(x, Y_psi1) of a run's yields."""
    d = np.load(os.path.join(DATA, f"{run}.npz"))
    return d["x"], d["Y"]


def _interp(x, y, xs):
    """y(xs), ln y linear in ln x between the run's readouts."""
    return np.exp(np.interp(np.log(xs), np.log(x), np.log(y)))


def _upper(ax, ylabel, setup):
    ax.set(xscale="log", yscale="log", xlim=X_LIM, ylim=Y_LIM)
    ax.set_ylabel(ylabel)
    ax.text(s=setup, transform=ax.transAxes, **SETUP_LABEL)


def _nbe_lower(axr, curves, xn, yn):
    """(X - NBE_f) / NBE_f on axr for curves {key: (x, y, zorder)} on the shown x range."""
    axr.axhline(0.0, **_kw("learned"), zorder=5)
    for key, (x, y, z) in curves.items():
        sel = (x >= X_LIM[0]) & (x <= X_LIM[1])
        axr.plot(x[sel], y[sel] / _interp(xn, yn, x[sel]) - 1, **_kw(key), zorder=z)
    axr.set_ylim(*LOWER_LIM)
    axr.set_yticks(LOWER_TICKS)
    grid(axr, "y")
    axr.set_ylabel(r"$\delta_\mathrm{rel}$")
    axr.set_xlabel(r"$x_{\psi_1} = m_{\psi_1}/T$")


def _finish(fig, axes, pdf):
    # upper panel: no tick label on its bottom edge, where it would sit on the lower panel's top one
    if len(axes) == 2:
        ax = axes[0]
        lo, hi = ax.get_ylim()
        ax.set_yticks([t for t in ax.get_yticks() if lo * (1 + 1e-9) < t <= hi * (1 + 1e-9)])
        ax.set_ylim(lo, hi)
    for a in axes:
        a.yaxis.set_label_coords(YLABEL_X, 0.5)
    save(fig, pdf, MARGINS)


def page(pdf, runs, brummer):
    """p1, simple (Brümmer); lower panel vs NBE_f."""
    fig, (ax, axr) = plt.subplots(
        2, 1, figsize=FIGSIZE, sharex=True, height_ratios=HEIGHTS, gridspec_kw={"hspace": 0.0}
    )
    curves = {
        "eq_mu": (*runs["eq_mu_simple"], 3),
        "learned_mb": (*runs["learned_simple_mb"], 3),
        "brummer": (*brummer, 6),
    }
    for key, (x, y, z) in curves.items():
        ax.plot(x, y, **_kw(key), zorder=z)
    ax.plot(*runs["learned_simple"], **_kw("learned"), zorder=4)
    _upper(ax, r"$Y_{\psi_1}(x_{\psi_1})$", "Simplified")
    keys = ("brummer", "eq_mu", "learned_mb", "learned")
    ax.legend(handles=[Line2D([], [], **STYLE[k]) for k in keys], loc="upper right", **LEGEND)
    _nbe_lower(axr, curves, *runs["learned_simple"])
    _finish(fig, (ax, axr), pdf)


def page_mo(pdf, fig3, mo, learned_simple):
    """p2, full (micrOMEGAs); lower panel vs NBE_f."""
    fig, (ax, axr) = plt.subplots(
        2, 1, figsize=FIGSIZE, sharex=True, height_ratios=HEIGHTS, gridspec_kw={"hspace": 0.0}
    )
    curves = {"eq_mu_mb": (*fig3["eq_mu_mb"], 3), "eq_mu": (*fig3["eq_mu"], 3), "mo": (*mo, 6)}
    for key, (x, y, z) in curves.items():
        ax.plot(x, y, **_kw(key), zorder=z)
    ax.plot(*learned_simple, **_kw("learned_simple"), zorder=2)
    ax.plot(*fig3["learned"], **_kw("learned"), zorder=4)
    _upper(ax, r"$Y_{\psi_1}(x_{\psi_1})$", "Full")
    keys = ("mo", "eq_mu_mb", "eq_mu", "learned_simple", "learned")
    ax.legend(handles=[Line2D([], [], **STYLE[k]) for k in keys], loc="upper right", **LEGEND)
    _nbe_lower(axr, curves, *fig3["learned"])
    _finish(fig, (ax, axr), pdf)


def _spectra():
    """{x: (y, NBE_f, NBE_mu (Boltzmann))} spectra y^3 f normalised to unit area in ln y."""
    d = np.load(os.path.join(DATA, "spectra.npz"))
    out = {}
    for x in SPECTRA_X:
        i = list(d["x"]).index(x)
        y = d["y"][i]
        out[x] = (
            y,
            *(y**3 * d[k][i] / np.trapezoid(y * y * d[k][i], y) for k in ("f", "mu_boltzmann")),
        )
    return out


def _x_colours():
    """p3, p4: one colour per x."""
    cmap = plt.get_cmap(CMAP)
    return {x: cmap(0.85 * k / (len(SPECTRA_X) - 1)) for k, x in enumerate(SPECTRA_X)}


def _variant_handles():
    """p3, p4: the variants of p2 in black."""
    return [Line2D([], [], **(STYLE[k] | dict(color="k"))) for k in ("eq_mu_mb", "learned")]


def page_spectra(pdf, spectra):
    fig, ax = plt.subplots(figsize=FIGSIZE)
    colours = _x_colours()
    for x, (y, g_learned, g_eq_mu) in spectra.items():
        ax.plot(y, g_eq_mu, **(_kw("eq_mu_mb") | dict(color=colours[x])), zorder=2)
        ax.plot(y, g_learned, color=colours[x], lw=LW, ls="-", zorder=3)
    ax.set(xscale="log", xlim=Q_LIM, ylim=S_LIM)
    ax.set_xlabel(r"$y$")
    ax.set_ylabel(r"Normalised $y^3 f^{(\psi_1)}(y)$")
    ax.yaxis.set_label_coords(YLABEL_X, 0.5)
    blank = Line2D([], [], lw=0, label=" ")
    styles = _variant_handles()
    xs = [
        Line2D([], [], color=colours[x], lw=LW, label=f"$x_{{\\psi_1}} = {x:g}$") for x in SPECTRA_X
    ]
    ax.legend(
        handles=xs + styles + [blank] * (len(xs) - len(styles)),
        ncol=2,
        loc="upper left",
        columnspacing=1.2,
        **LEGEND,
    )
    save(fig, pdf, MARGINS)


def _collision(run):
    """(x, y, y^3 C / (H n) per x) of a p2 run."""
    d = np.load(os.path.join(DATA, f"{run}_collision.npz"))
    y = d["y"]
    return d["x"], y, y**3 * d["c_over_h"] / np.trapezoid(y**2 * d["f"], y, axis=-1)[:, None]


def page_collision(pdf, eq_mu_mb, learned):
    fig, axes = plt.subplots(
        len(C_PANELS), 1, figsize=FIGSIZE, sharex=True, gridspec_kw={"hspace": 0.0}
    )
    colours = _x_colours()
    for ax, (x, (ylim, ticks, corner)) in zip(axes, C_PANELS.items(), strict=True):
        ax.axhline(0.0, color="0.7", lw=0.8, zorder=1)
        for key, (xs, y, r) in (("eq_mu_mb", eq_mu_mb), ("learned", learned)):
            ax.plot(y, r[list(xs).index(x)], **(_kw(key) | dict(color=colours[x])), zorder=3)
        ax.set(xscale="log", xlim=Q_LIM, ylim=ylim)
        ax.set_yticks(ticks, [f"${t:g}$" for t in ticks])
        top = corner == "top"
        ax.annotate(
            f"$x_{{\\psi_1}} = {x:g}$",
            (C_LABEL_PAD[0], float(top)),
            (0, C_LABEL_PAD[1] * (-1 if top else 1)),
            xycoords="axes fraction",
            textcoords="offset points",
            ha="left",
            va=corner,
        )
    axes[0].legend(
        handles=_variant_handles(),
        loc="lower right",
        **(LEGEND | dict(borderpad=0.0, borderaxespad=0.15, labelspacing=0.05)),
    )
    axes[0].set_ylabel(r"Normalised $y^3\, \mathcal{C}[f^{(\psi_1)}](y)$")
    axes[0].yaxis.set_label_coords(YLABEL_X, 0.5 - (len(C_PANELS) - 1) / 2)  # centred on the four
    axes[-1].set_xlabel(r"$y$")
    save(fig, pdf, MARGINS)


def _plane_run(run):
    """A conditional run's end-of-march field (m, dm, u, theta, Omega) as (n_lm, n_v, n_u)
    arrays."""
    d = np.load(os.path.join(DATA, f"cond_{run}.npz"))
    shape = d["Y"].shape
    f = dict(
        m=np.broadcast_to(d["m"][:, None, None], shape),
        dm=np.broadcast_to(d["dm"][:, :, None], shape),
        u=np.broadcast_to(d["u"], shape),
        theta=d["theta"],
    )
    return f | dict(omega=OMEGA_PER_GEV_Y * f["m"] * d["Y"])


def _contour(f):
    """per (lm, v) column: u_S where Omega = 0.12 (cubic in u; nan: no crossing in the box), ln
    theta there."""
    nl, nv, _ = f["m"].shape
    uc, lt = np.full((nl, nv), np.nan), np.full((nl, nv), np.nan)
    for i in range(nl):
        for j in range(nv):
            u = f["u"][i, j]
            g = CubicSpline(u, np.log(f["omega"][i, j] / OMEGA_OBS))
            if g(u[0]) * g(u[-1]) < 0:
                uc[i, j] = brentq(g, u[0], u[-1])
                lt[i, j] = CubicSpline(u, np.log(f["theta"][i, j]))(uc[i, j])
    return uc, lt


def _fine(f, z):
    """one box's per-column z bicubic in (lm, v) on the shown m range x the box's Delta m range at
    each m; (m, dm, z), columns without a crossing masked."""
    lmf = np.linspace(*np.log10(M_SHOW), FINE)
    lm, v = np.log10(f["m"][:, 0, 0]), np.linspace(0.0, 1.0, f["m"].shape[1])
    ok = np.isfinite(z)
    zs = RectBivariateSpline(lm, v, np.where(ok, z, np.nanmean(z)))
    okf = RectBivariateSpline(lm, v, ok.astype(float), kx=1, ky=1)
    lo, hi = (CubicSpline(lm, f["dm"][:, j, 0])(lmf) for j in (0, -1))
    vf = np.linspace(0.0, 1.0, FINE)
    dmf = lo[:, None] + vf[None, :] * (hi - lo)[:, None]  # (FINE lm, FINE v)
    lmc, vc = np.broadcast_to(lmf[:, None], dmf.shape), np.broadcast_to(vf[None, :], dmf.shape)
    return (
        np.repeat(10.0 ** lmf[:, None], FINE, 1),
        dmf,
        np.ma.masked_where(okf.ev(lmc, vc) < 0.5, zs.ev(lmc, vc)),
    )


def _text_along(ax, x, y, text, k, offset=4.0):
    """text centred above the curve (x, y) at node k, each letter on the curve shifted offset points
    along its normal and turned with it (positions found on screen, placed in data units)."""
    fig = ax.figure
    r = fig.canvas.get_renderer()
    p = ax.transData.transform(np.c_[x, y])
    d = np.gradient(p, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    p = p + offset * fig.dpi / 72 * np.c_[-d[:, 1], d[:, 0]]
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    w = [
        ax.text(0, 0, c, color=INK).get_window_extent(r).width
        for c in text.replace(" ", "\N{NO-BREAK SPACE}")
    ]
    for t in ax.texts[-len(text) :]:
        t.remove()
    at = s[k] - sum(w) / 2 + np.cumsum(w) - np.array(w) / 2
    px, py = np.interp(at, s, p[:, 0]), np.interp(at, s, p[:, 1])
    ang = np.degrees(np.arctan2(np.interp(at, s, d[:, 1]), np.interp(at, s, d[:, 0])))
    for c, xy, a in zip(text, ax.transData.inverted().transform(np.c_[px, py]), ang, strict=True):
        ax.text(
            *xy,
            c,
            rotation=a,
            rotation_mode="anchor",
            ha="center",
            va="baseline",
            color=INK,
            zorder=5,
        )


def _plane(pdf, name, f, z, norm, label, corner=None):
    """one box's field continuous in (m, Delta m) over the computed m and Delta m range, hatched
    below micrOMEGAs' coannihilation edge where not computed, white above it (no theta gives 0.12);
    colour bar right; corner text top left, legend-placed."""
    fig = plt.figure(figsize=FIGSIZE)
    ax, cax = fig.add_axes(PLANE_AX), fig.add_axes(PLANE_CAX)
    e = np.loadtxt(_csv("reference_mo_edge.csv")[1:], delimiter=",")
    me = np.geomspace(*M_SHOW, 200)
    edge = CubicSpline(np.log(e[:, 0]), e[:, 1])(np.log(me))
    ax.fill_between(
        me,
        DM_LIM_PLANE[0],
        edge,
        facecolor="none",
        edgecolor="0.8",
        hatch="////",
        linewidth=0.0,
        zorder=0,
    )
    ax.plot(me, edge, color=INK, lw=1.0, zorder=3)
    mf, dmf, zf = _fine(f, z)
    mesh = ax.pcolormesh(
        mf, dmf, np.exp(zf), cmap=CMAP, norm=norm, shading="gouraud", zorder=1, rasterized=True
    )
    ax.contour(mf, dmf, np.exp(zf), CONTOURS[name], zorder=2, **CONTOUR)
    fig.colorbar(mesh, cax=cax).set_label(label)
    for level in CONTOURS[name]:
        cax.axhline(
            level, color=CONTOUR["colors"], ls=CONTOUR["linestyles"], lw=CONTOUR["linewidths"]
        )
    ax.set(xlim=M_SHOW, ylim=DM_LIM_PLANE)
    _text_along(ax, me, edge, "Coannihilation", int(np.argmin(np.abs(me - EDGE_LABEL_M))))
    if corner:  # closer to the corner than a legend, clear of the text along the edge
        ax.add_artist(
            AnchoredText(
                corner,
                loc="upper left",
                frameon=False,
                pad=0.0,
                borderpad=CORNER_PAD,
                prop=dict(size=FONTSIZE),
            )
        )
    ax.set_xlabel(r"$m_{\psi_1}$ [GeV]")
    ax.set_ylabel(r"$\Delta m_{21}$ [GeV]")
    ax.yaxis.set_label_coords(YLABEL_X, 0.5)
    save(fig, pdf, MARGINS)


def page_theta_crit(pdf, planes):
    """p5: theta of NBE_f's 0.12 contour."""
    fa = planes["learned"]
    _, lt = _contour(fa)
    _plane(
        pdf,
        "p5",
        fa,
        lt,
        matplotlib.colors.LogNorm(*THETA_CLIM),
        r"$\theta_\psi\ (\Omega_c h^2 = 0.12)$",
        STYLE["learned"]["label"],
    )


def page_ratio(pdf, planes):
    """p6: Omega_NBE_f / Omega_NBE_mu (Boltzmann) on NBE_f's 0.12 contour per (lm, v) column (both
    on the same rows)."""
    fa, fc = planes["learned"], planes["eq_mu_mb"]
    uc, _ = _contour(fa)
    lr = np.full(uc.shape, np.nan)
    for i, j in zip(*np.nonzero(np.isfinite(uc)), strict=True):
        lr[i, j] = CubicSpline(fc["u"][i, j], np.log(fa["omega"][i, j] / fc["omega"][i, j]))(
            uc[i, j]
        )
    _plane(
        pdf,
        "p6",
        fa,
        lr,
        matplotlib.colors.Normalize(*RATIO_CLIM),
        r"$(\Omega_c h^2)_{\mathrm{NBE}_f} / "
        r"(\Omega_c h^2)_{\mathrm{NBE}_\mu\,\mathrm{(Boltzmann)}}$",
        r"$\theta_\psi$ such that $(\Omega_c h^2)_{\mathrm{NBE}_f} = 0.12$",
    )


def main():
    runs = {k: _npz(run) for k, run in RUNS.items()}
    fig3 = {k: _npz(run) for k, run in FIG3_RUNS.items()}
    planes = {k: _plane_run(run) for k, run in FIG3_RUNS.items() if k != "eq_mu"}
    with PdfPages(os.path.join(HERE, f"{NAME}.pdf"), metadata={"CreationDate": None}) as pdf:
        page(pdf, runs, _brummer())
        page_mo(pdf, fig3, _mo_fig3(), runs["learned_simple"])
        page_spectra(pdf, _spectra())
        page_collision(pdf, *(_collision(FIG3_RUNS[k]) for k in ("eq_mu_mb", "learned")))
        page_theta_crit(pdf, planes)
        page_ratio(pdf, planes)


if __name__ == "__main__":
    main()
