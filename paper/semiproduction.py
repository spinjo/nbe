"""Semiproduction freeze-in: NBE against Bringmann et al. 2103.16572 (real scalars,
constant |M|^2).

Page 1: Fig. 3's middle curve (m_phi1 1 GeV, m_phi2 2 GeV, lambda_tr 5.0e-7, lambda_fi 5.53e-14),
Y_phi1 against x_phi2 = m_phi2/T: Bringmann et al. (orange, dashed); NBE_mu (Boltzmann phi2) (light,
dotted), the paper's number-density equation; then nbe's Bose phi2: NBE_mu (dotted), NBE_mu,T
(dash-dot) and NBE_f (blue, solid). Lower panel Y / Y_NBE_f.
Page 2: phi1's spectrum (1/n) dn/d ln y at x_phi2 = SPECTRA_X (one colour each) for p1's
three Bose phi2 solvers. NBE_f from its trajectory;
NBE_mu and NBE_mu,T are fixed by their readouts, so they are rebuilt from p1's npz: Bose f at the
bath T with the fugacity of Y, and at (T_phi1, mu) from (Y, P/n). y (pages 2, 3) is the comoving
momentum a p with a T = 1 at the runs' start, T = 2 TeV: y = tau p/T, tau = a T > 1 once g_*s has
dropped.
Page 3: page 2 without the normalisation, y^3 f_phi1(y) on a log axis, at x_phi2 = SPECTRA_X_P3
(page 2's plus 0.1).
Page 4: Bringmann et al. Fig. 5 (m_phi1 x lambda_tr; phi2 a Higgs-portal scalar at m_h/2, lambda_fi
per point for Omega_phi1 0.096), the regions recomputed with NBE (Bose phi2) from one conditional
march over (log10 m_phi1, u = log10 lambda_tr - log10 m_phi1 / 2) (semiproduction/eval.py) and drawn
in the paper's style: freeze-in (G = ln(Y / Y_fi) < ln 2), exponential growth, SM SM -> phi2 phi1
phi1 phi1 dominant, and the CMB lifetime region from our Gamma_phi1 (hatched: tau_phi1 < 0.8e24 s).
The paper's own lines dotted.
Reads semiproduction/{f,muT,mu,mu_boltzmann,spectra,cond}.npz and
semiproduction/reference_{bringmann_fig3,bringmann_fig5,gamma_chi_fig5}.csv, writes
semiproduction.pdf.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import LineCollection
from matplotlib.colors import hsv_to_rgb, rgb_to_hsv
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from matplotlib.transforms import offset_copy
from scipy.optimize import brentq
from style import LEGEND, grid, save, use_house_style

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "semiproduction")
R_PHI2 = 2.0  # x_phi2 = 2 x
M_PHI1_GEV = 1.0
RUNS = ("f", "muT", "mu", "mu_boltzmann")  # page 1's npz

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
    "bringmann": dict(color=ORANGE, lw=REF_LW, ls="--", label="Bringmann et al."),
    "eq_mu_mb": dict(
        color=INK, lw=REF_LW, ls=":", alpha=0.45, label=r"NBE$_\mu$ (Boltzmann $\phi_2$)"
    ),
    "eq_mu": dict(color=INK, lw=REF_LW, ls=":", label=r"NBE$_\mu$"),
    "eq_muT": dict(color=INK, lw=REF_LW, ls="-.", label=r"NBE$_{\mu,T}$"),
    "learned": dict(color=C, lw=LW, ls="-", label=r"NBE$_f$"),
}
B_XLIM, B_YLIM, B_LOWER, B_TICKS = (1e-3, 20.0), (1e-20, 1e2), (1e-7, 10.0), (1e-6, 1e-3, 1.0)

use_house_style(FONTSIZE)


def _kw(key):
    return {k: v for k, v in STYLE[key].items() if k != "label"}


def load_run(key):
    d = np.load(os.path.join(DATA, f"{key}.npz"))
    return {k: d[k] for k in d.files}


def load_csv(name):
    path = os.path.join(DATA, f"reference_{name}.csv")
    with open(path) as fh:
        head = next(ln for ln in fh if not ln.startswith("#")).strip().split(",")
    tab = np.genfromtxt(path, delimiter=",", comments="#", skip_header=1)
    return {h: tab[:, j] for j, h in enumerate(head)}


def loglog(x0, y0, x):
    """y0(x0) at x, linear in log-log."""
    return 10 ** np.interp(np.log10(x), np.log10(x0), np.log10(y0))


def lower(axr, curves, xn, yn, xlim, lim, ticks):
    """Y / Y_NBE_f (log) for curves {key: (x, y, zorder)} on the shown x range."""
    axr.set_yscale("log")
    axr.axhline(1.0, **_kw("learned"), zorder=5)
    for key, (x, y, z) in curves.items():
        sel = (x >= xlim[0]) & (x <= xlim[1])
        axr.plot(x[sel], y[sel] / loglog(xn, yn, x[sel]), **_kw(key), zorder=z)
    axr.set_ylim(*lim)
    axr.set_yticks(ticks)
    grid(axr, "y")
    axr.minorticks_off()
    axr.set_ylabel(r"$Y_{\phi_1}\,/\,Y_{\phi_1,{\rm NBE}_f}$")


def finish(fig, ax, axr, pdf):
    # upper panel: no tick label on its bottom edge, where it would sit on the lower panel's top one
    lo, hi = ax.get_ylim()
    ax.set_yticks([t for t in ax.get_yticks() if lo * (1 + 1e-9) < t <= hi * (1 + 1e-9)])
    ax.set_ylim(lo, hi)
    for a in (ax, axr):
        a.yaxis.set_label_coords(YLABEL_X, 0.5)
    save(fig, pdf, MARGINS)


def two_panels():
    fig, (ax, axr) = plt.subplots(
        2, 1, figsize=FIGSIZE, sharex=True, height_ratios=HEIGHTS, gridspec_kw={"hspace": 0.0}
    )
    ax.set(xscale="log", yscale="log")
    return fig, ax, axr


def page_bringmann(pdf):
    ref = load_csv("bringmann_fig3")  # log10 Y columns, x_phi2 axis
    m = np.isfinite(ref["log10_Y_50"])  # the middle curve
    xp, yp = 10 ** ref["log10_x_psi"][m], 10 ** ref["log10_Y_50"][m]
    runs = {k: load_run(k) for k in RUNS}
    xy = {k: (R_PHI2 * r["x"], r["Y"]) for k, r in runs.items()}
    fig, ax, axr = two_panels()
    curves = {  # NBE_mu (Boltzmann phi2) above the paper's dashed curve, which it lies on
        "eq_mu_mb": (*xy["mu_boltzmann"], 7),
        "bringmann": (xp, yp, 6),
        "eq_mu": (*xy["mu"], 3),
        "eq_muT": (*xy["muT"], 2),
    }
    for key, (x, y, z) in curves.items():
        ax.plot(x, y, **_kw(key), zorder=z)
    ax.plot(*xy["f"], **_kw("learned"), zorder=4)
    ax.set(xlim=B_XLIM, ylim=B_YLIM)
    ax.set_ylabel(r"$Y_{\phi_1}$")
    ax.legend(handles=[Line2D([], [], **v) for v in STYLE.values()], loc="upper left", **LEGEND)
    lower(axr, curves, *xy["f"], B_XLIM, B_LOWER, B_TICKS)
    axr.set_xlabel(r"$x_{\phi_2} = m_{\phi_2}/T$")
    finish(fig, ax, axr, pdf)
    return runs


# pages 2, 3: phi1's spectra
SPECTRA_X = (0.01, 1.0, 10.0)  # x_phi2: freeze-in, steepest growth, frozen
SPECTRA_X_P3 = (0.01, 0.1, 1.0, 10.0)
S_YLIM, S_XLIM = (0.0, 1.0), (0.03, 60.0)
S3_YLIM = (1e-18, 1e6)  # p3: y^3 f itself, log; headroom for the legends


def bose_n_p(x, lnz, r, q):
    """n/T^3 and P/T^4 (per dof) of f = 1/(e^{E/(r T)} / z - 1), E/T = sqrt(q^2 + x^2), on the grid
    q = p/T."""
    e = np.sqrt(q * q + x * x)
    f = 1.0 / np.expm1(e / r - lnz)
    return (
        np.trapezoid(q * q * f, q) / (2 * np.pi**2),
        np.trapezoid(q**4 / (3 * e) * f, q) / (2 * np.pi**2),
        f,
    )


def bose_fugacity(x, r, n, q):
    """ln z with n/T^3 = n for the Bose shape at T_phi1 = r T (z < e^{x/r}, dilute here)."""
    return brentq(
        lambda lnz: np.log(bose_n_p(x, lnz, r, q)[0] / n), -400.0, x / r - 1e-9, xtol=1e-12
    )


def equilibrium_spectrum(x, n, pn, q, learn_t):
    """f of an equilibrium-shape run from its readouts n/T^3 and P/(n T). NBE_mu: Bose at the bath
    T, z from n; NBE_mu,T: Bose at its own T_phi1 = r T and z, both from (n, P/n)."""

    def pn_of(r):
        nn, pp, f = bose_n_p(x, bose_fugacity(x, r, n, q), r, q)
        return pp / nn, f

    r = (
        brentq(lambda lr: np.log(pn_of(np.exp(lr))[0] / pn), np.log(0.05), np.log(10.0), xtol=1e-12)
        if learn_t
        else 0.0
    )
    return pn_of(np.exp(r))[1]


def load_spectra(runs):
    """{x_phi2: y}, {x_phi2: {curve: (1/n) dn/d ln y}} and {x_phi2: {curve: y^3 f}}: NBE_f from the
    spectra npz, NBE_mu and NBE_mu,T rebuilt from p1's npz (Y, T_dm) at the spectra's x_phys and
    s/T^3."""
    d = load_run("spectra")
    q = d["q"]  # p/T
    ys, out, raw = {}, {}, {}
    for x_phi2 in sorted(set(SPECTRA_X) | set(SPECTRA_X_P3)):
        i = list(d["x_phi2"]).index(x_phi2)
        x, st3 = float(d["x"][i]), float(d["s_over_t3"][i])
        ys[x_phi2] = y = d["y"][i]
        f_learned = d["f"][i]
        out[x_phi2] = {"learned": y**3 * f_learned / np.trapezoid(y * y * f_learned, y)}
        raw[x_phi2] = {"learned": y**3 * f_learned}
        for curve, key, learn_t in (("eq_mu", "mu", False), ("eq_muT", "muT", True)):
            r = runs[key]
            n = loglog(r["x"], r["Y"], x) * st3  # phi1 has one dof
            pn = loglog(r["x"], r["T"], x) * x / M_PHI1_GEV  # P/(n T), T = m_phi1 / x
            f = equilibrium_spectrum(x, n, pn, q, learn_t)
            out[x_phi2][curve] = q**3 * f / (2 * np.pi**2) / n
            raw[x_phi2][curve] = y**3 * f
    return ys, out, raw


def page_spectra(
    pdf,
    ys,
    spectra,
    xs,
    ylim=S_YLIM,
    ylabel=r"Normalised $y^3 f^{(\phi_1)}(y)$",
    ylog=False,
    stacked=True,
):
    """Spectra at the x_phi2 values xs; legends stacked upper left (style above x_phi2), or x_phi2
    upper left and style upper right."""
    fig, ax = plt.subplots(figsize=FIGSIZE)
    cmap = plt.get_cmap("viridis")  # x is a magnitude: one sequential map, its darkest tone dropped
    colours = {x: cmap(0.85 * (k + 1) / len(xs)) for k, x in enumerate(xs)}
    zorder = {"eq_mu": 2, "eq_muT": 2.5, "learned": 3}
    for x_phi2 in xs:
        dens = spectra[x_phi2]
        for curve, key in (("eq_mu", "eq_mu"), ("eq_muT", "eq_muT"), ("learned", "learned")):
            ax.plot(
                ys[x_phi2],
                dens[curve],
                **{**_kw(key), "color": colours[x_phi2]},
                zorder=zorder[curve],
            )
    ax.set(xscale="log", xlim=S_XLIM, ylim=ylim, yscale="log" if ylog else "linear")
    ax.set_xlabel(r"$y$")
    ax.set_ylabel(ylabel)
    ax.yaxis.set_label_coords(YLABEL_X, 0.5)
    styles = [
        Line2D([], [], **{**_kw(k), "color": "k"}, label=STYLE[k]["label"])
        for k in ("eq_mu", "eq_muT", "learned")
    ]
    handles_x = [
        Line2D([], [], color=colours[x], lw=LW, label=f"$x_{{\\phi_2}} = {x:g}$") for x in xs
    ]
    fig.subplots_adjust(**MARGINS)
    if stacked:
        leg = ax.legend(handles=styles, loc="upper left", **LEGEND)
        ax.add_artist(leg)
        fig.canvas.draw()
        x0, y0 = ax.transAxes.inverted().transform(leg.get_frame().get_window_extent().p0)
        ax.legend(
            handles=handles_x,
            loc="upper left",
            bbox_to_anchor=(x0, y0),
            **{**LEGEND, "borderaxespad": 0.0},
        )
    else:
        ax.add_artist(ax.legend(handles=styles, loc="upper right", **LEGEND))
        ax.legend(handles=handles_x, loc="upper left", **LEGEND)
    save(fig, pdf, MARGINS)


# page 4: Bringmann et al. Fig. 5
OMEGA_PER_Y = 2.744e8  # the paper's Omega h^2 per (m_phi1/GeV) Y
LAM_HPHI2 = 3.9e-4
# SM SM -> phi2 phi1 phi1 phi1 dominates for lambda_fi < C_EDGE lambda_tr
C_EDGE = LAM_HPHI2 / (3 * (4 * np.pi) ** 2)
F5 = dict(  # target Omega h^2, the paper's frame and axes width [pt]
    omega=0.096,
    xlim=(10**1.7924, 1e4),
    ylim=(10**-6.301, 1e-5),
    axes_w_pt=265.6,
)
F5_FIGSIZE = (5.6, 5.0)
F5_MARGINS = dict(left=0.175, right=0.965, top=0.965, bottom=0.135)
# (region, text, line, log10 m_phi1 at the text's start, side); "tau" = the lower branch
F5_LINE_LABELS = [
    ("teal", "Freeze-in", "teal", 1.85, "below"),
    ("blue", "Growth", "teal", 1.91, "above"),
    ("light", "SM SM$'$ $\\to\\phi_1\\phi_1\\phi_1\\phi_2$", "edge", 1.92, "above"),
    ("salmon", "CMB", "tau", 3.58, "above"),
]
F5_CORNER = (
    r"$m_{\phi_2} = m_h/2$"
    + "\n"
    + r"$\Omega_{\phi_1} = 0.8\,\Omega_c$"
    + "\n"
    + r"$\Omega_{\phi_2} = 0.2\,\Omega_c$"
)
LINE_GAP_PT = 3.0  # text box to its line [pt]
# a label = its region's hue, this saturation and value (the fills are pale: the paper's colours
# darkened alone read grey)
LABEL_SV = dict(teal=(0.75, 0.5), blue=(0.75, 0.5), light=(0.5, 0.62), salmon=(0.75, 0.55))
LABEL_PAD_PT = 0.6 * FONTSIZE  # the corner text to the frame [pt]
TAU_CMB = 0.8e24  # [s]: Slatyer
HBAR_GEV_S = 6.582119569e-25
YPAD = (-7.0, -4.0)  # region polygons reach past the frame [log10 lambda_tr]
TEAL5, BLUE5, SALMON, HATCH5 = (  # the paper's colours
    (0.4549, 0.6745, 0.6471),
    (0.4706, 0.6314, 0.7137),
    (0.9451, 0.5686, 0.4941),
    (0.9608, 0.6941, 0.6392),
)
PAPER_DASH = (5.55, 2.4)  # the paper's G = ln 2 dash [pt]
PAPER_DOTS = dict(lw=1.5, ls=(0, (0.05, 2.2)), dash_capstyle="round", zorder=5)
PAPER_DOT_SHADE = 0.75  # the paper's lines: its colours x this
NUM_FREEZE_IN = 11  # lowest u rows of the npz, 0.2 dex, that fix the freeze-in limit
COND_DU = 0.002  # [dex] the fine u grid of the march's curves
G_FLOOR = 0.01  # ln G from the first row above which every G > G_FLOOR (below: the 10^(2u) law)


def load_cond():
    """The (lm, u) march: log10 m per mesh row (nl,), u nodes (nu,), G (nl, nu) and ln lambda_fi0
    (nl,). Dilute (Y = lambda_fi^2 F): per lm the freeze-in F0 from the bottom rows by the
    small-coupling law ln F = ln F0 + A 10^(2u); G = ln(F / F0), lambda_fi0 = sqrt(Omega /
    (OMEGA_PER_Y m F0))."""
    d = load_run("cond")
    lm, u = d["lm"], d["u"]
    lnF = np.log(d["Y"] / d["lambda_fi"] ** 2)
    X = np.column_stack((np.ones(NUM_FREEZE_IN), 10.0 ** (2 * u[:NUM_FREEZE_IN])))
    (lnF0, _), *_ = np.linalg.lstsq(X, lnF[:, :NUM_FREEZE_IN].T, rcond=None)
    lfi0 = np.sqrt(F5["omega"] / (OMEGA_PER_Y * 10**lm * np.exp(lnF0)))
    return lm, u, lnF - lnF0[:, None], np.log(lfi0)


class Plane:
    """lambda_fi(Omega) over (m_phi1, lambda_tr) from the (lm, u) march. Per mesh row on a fine u
    grid: ln G linear in u between the rows above G_FLOOR, below them the small-coupling law G ~
    10^(2u); between the rows G and ln lambda_fi0 linear in log10 m; lambda_fi = lambda_fi0
    exp(-G/2), log10 lambda_tr = u + log10 m / 2."""

    def __init__(self):
        self.lm, u, G, self.ln_l0 = load_cond()
        self.u = np.arange(-10.0 - self.lm[-1] / 2, u[-1] + 1e-9, COND_DU)
        self.G = np.empty((self.lm.size, self.u.size))
        for i in range(self.lm.size):
            low = np.nonzero(G[i] <= G_FLOOR)[0]  # the freeze-in rows: G within the row noise of 0
            j = int(low[-1]) + 1 if low.size else 0
            g = np.exp(np.interp(self.u, u[j:], np.log(G[i, j:])))
            law = G[i, j] * 10 ** (2 * (self.u - u[j]))  # through row j
            self.G[i] = np.where(self.u < u[j], law, g)
        self.span = (np.log10(F5["xlim"][0]), np.log10(F5["xlim"][1]))

    def curves(self, logm):
        """(log10 lambda_tr, G, ln lambda_fi(Omega)) at log10 m_phi1."""
        i = int(np.clip(np.searchsorted(self.lm, logm) - 1, 0, self.lm.size - 2))
        w = (logm - self.lm[i]) / (self.lm[i + 1] - self.lm[i])
        g = (1 - w) * self.G[i] + w * self.G[i + 1]
        ln_l0 = (1 - w) * self.ln_l0[i] + w * self.ln_l0[i + 1]
        return self.u + logm / 2, g, ln_l0 - g / 2


def paper_csv():
    """{element: [subpath (log10 m_phi1, log10 lambda_tr) arrays]} of reference_bringmann_fig5.csv,
    in the paper's order."""
    out = {}
    for ln in open(os.path.join(DATA, "reference_bringmann_fig5.csv")):
        if ln.startswith("#") or ln.startswith("element,"):
            continue
        el, sub, x, y = ln.strip().split(",")
        out.setdefault(el, {}).setdefault(int(sub), []).append((float(x), float(y)))
    return {el: [np.array(v) for _, v in sorted(s.items())] for el, s in out.items()}


def smsm_edge(paper):
    """The lower edge of the paper's light-blue region (SM SM -> phi2 phi1 phi1 phi1): the fill's
    path after its right side."""
    poly = paper["fill_smsm"][0]
    return poly[np.flatnonzero(poly[:, 0] > 5.03)[-1] :]


def solve_line(lt, f):
    """log10 lambda_tr where f (monotone on the grid) crosses 0."""
    s = np.sign(f[-1] - f[0])
    return float(np.interp(0.0, s * f, lt)) if s * f[0] < 0 < s * f[-1] else np.nan


def fig5_lines(pl, logms):
    """log10 lambda_tr of G = ln 2 (freeze-in | exponential growth) and of the SM SM edge
    (lambda_fi(Omega) = C_EDGE lambda_tr) at each log10 m_phi1."""
    teal, edge = [], []
    for lm in logms:
        lt, g, lf = pl.curves(lm)
        teal.append(solve_line(lt, g - np.log(2)))
        edge.append(solve_line(lt, lf - np.log(C_EDGE) - lt * np.log(10)))
    return np.array(teal), np.array(edge)


def gamma_phi1_table():
    """(log10 m_phi1, f [GeV]) of reference_gamma_chi_fig5.csv: Gamma_phi1 = f(m) lambda_tr^2
    lambda_fi^2, with our HDECAY Gamma_h; f = 0 where phi1 is stable (m_phi1 <= m_phi2)."""
    rows = [
        ln.split(",")
        for ln in open(os.path.join(DATA, "reference_gamma_chi_fig5.csv"))
        if ln[0].isdigit()
    ]
    return np.array(rows, dtype=float).T


def h_cmb(table, lm, tau0):
    """ln(lambda_tr lambda_fi) on the contour tau_phi1 = tau0 at log10 m_phi1 (inf where phi1 is
    stable): sqrt(hbar / (tau0 f)), ln f linear in log10 m between the table's masses."""
    lmf, f = table
    ok = f > 0
    if lm < lmf[ok][0]:
        return np.inf
    return 0.5 * (np.log(HBAR_GEV_S / tau0) - np.interp(lm, lmf[ok], np.log(f[ok])))


def tau_band(pl, table, tau0, step=0.002):
    """The NBE region with tau_phi1 below tau0: at each m_phi1, the lambda_tr where lambda_tr
    lambda_fi exceeds the contour product of our Gamma_phi1 (h_cmb). Returns the closed polygon
    (log10 m, log10 lambda_tr) from its tip (where the NBE's largest product reaches the contour;
    bisection) to the last run mass."""

    def at(lm):
        lt, _, lf = pl.curves(lm)
        hb = lt * np.log(10) + lf
        return lt, hb, hb.max() - h_cmb(table, lm, tau0)

    lms = np.arange(pl.span[0], pl.span[1] + 1e-9, step)
    i = int(np.argmax(np.array([at(lm)[2] for lm in lms]) > 0))
    a, b = lms[i - 1], lms[i]
    for _ in range(40):
        a, b = (a, (a + b) / 2) if at((a + b) / 2)[2] > 0 else ((a + b) / 2, b)
    x = np.r_[b, lms[i:]]
    lo, up = [], []
    for lm in x:
        lt, hb, _ = at(lm)
        h = h_cmb(table, lm, tau0)
        j = int(np.argmax(hb))
        lo.append(np.interp(h, hb[: j + 1], lt[: j + 1]))
        up.append(np.interp(h, hb[j:][::-1], lt[j:][::-1]) if h >= hb[-1] else YPAD[1])
    return np.r_[np.column_stack((x, lo)), np.column_stack((x, up))[::-1]]


def stripes(ax, patch, colour, scale, zorder):
    """The paper's hatch: its 72 pt tile, 45 deg stripes 8-8.5 pt wide every 17 pt, scaled with the
    axes; clipped."""
    w, h = ax.figure.get_size_inches()
    step = 24.0 * scale / 72  # intercept step [in] of y = x + c, i.e. 17 pt apart
    lc = LineCollection(
        [[(0, c), (w, c + w)] for c in np.arange(-(w + h), w + h, step)],
        colors=[colour],
        linewidths=8.0 * scale,
        transform=ax.figure.dpi_scale_trans,
        zorder=zorder,
        capstyle="butt",
    )
    ax.add_collection(lc, autolim=False)
    lc.set_clip_path(patch)


def line_label(fig, ax, text, xy, x0, side, colour):
    """text along the polyline xy (log10 m, log10 lambda_tr), starting at log10 m = x0, rotated to
    the chord of the line over the text's width and moved off it to `side` until its box is
    LINE_GAP_PT from the line's farthest point under it."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    probe = ax.text(0, 0, text, fontsize=FONTSIZE)
    w = probe.get_window_extent(r).width  # [px]
    probe.remove()
    d = ax.transData.transform(10 ** np.asarray(xy))
    a = np.array([np.interp(x0, xy[:, 0], d[:, 0]), np.interp(x0, xy[:, 0], d[:, 1])])
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(d, axis=0).T))]
    s0 = np.interp(a[0], d[:, 0], s)
    # the line's point one text width on
    b = np.array([np.interp(s0 + w, s, d[:, 0]), np.interp(s0 + w, s, d[:, 1])])
    u = (b - a) / np.hypot(*(b - a))
    n = np.array([-u[1], u[0]])  # u rotated by +90 deg: "above"
    sgn = 1.0 if side == "above" else -1.0
    under = (d - a) @ u
    # the line's normal offsets under the text
    near = (d - a)[(under > -0.05 * w) & (under < 1.05 * w)] @ n
    # [px], the box's near edge to the anchor
    off = sgn * (sgn * near).max() + sgn * LINE_GAP_PT * fig.dpi / 72
    at = offset_copy(
        ax.transData, fig, x=off * n[0] * 72 / fig.dpi, y=off * n[1] * 72 / fig.dpi, units="points"
    )
    ax.text(
        *(10 ** np.array([x0, np.interp(x0, xy[:, 0], xy[:, 1])])),
        text,
        transform=at,
        color=colour,
        zorder=8,
        rotation=float(np.degrees(np.arctan2(u[1], u[0]))),
        rotation_mode="anchor",
        ha="left",
        va="bottom" if side == "above" else "top",
    )


def page_fig5(pdf):
    paper = paper_csv()
    pl = Plane()
    f, ax = plt.subplots(figsize=F5_FIGSIZE)
    f.subplots_adjust(**F5_MARGINS)
    ax.set(xscale="log", yscale="log", xlim=F5["xlim"], ylim=F5["ylim"])
    scale = ax.get_window_extent().width / f.dpi * 72 / F5["axes_w_pt"]  # our pt per paper pt
    # NBE regions, the paper's order: freeze-in, exponential growth, G = ln 2 (dashed), SM SM ->
    # phi2 phi1 phi1 phi1, CMB
    lms = np.linspace(*np.log10(F5["xlim"]), 443)
    teal, edge = fig5_lines(pl, lms)

    def between(lower, upper):
        return 10 ** np.r_[np.column_stack((lms, lower)), np.column_stack((lms, upper))[::-1]]

    lo, hi = np.full_like(lms, YPAD[0]), np.full_like(lms, YPAD[1])
    for z, (xy, fc) in enumerate(((between(lo, teal), TEAL5), (between(teal, hi), BLUE5))):
        ax.add_patch(Polygon(xy, closed=True, fc=fc, alpha=0.7, lw=0, zorder=1.0 + 0.01 * z))
    dash = (0, tuple(d * scale / REF_LW for d in PAPER_DASH))
    ax.plot(10**lms, 10**teal, color=TEAL5, lw=REF_LW, ls=dash, zorder=1.02)
    ax.add_patch(Polygon(between(edge, hi), closed=True, fc="white", alpha=0.7, lw=0, zorder=1.03))
    band = tau_band(pl, gamma_phi1_table(), TAU_CMB)
    patch = Polygon(10**band, closed=True, fc="none", ec="none", zorder=1.04)
    ax.add_patch(patch)
    stripes(ax, patch, HATCH5, scale, 1.04)
    ax.plot(*(10 ** np.r_[band, band[:1]]).T, color=SALMON, lw=REF_LW, zorder=1.06)
    for xy, colour in (
        (paper["line_g_ln2"][0], TEAL5),
        (smsm_edge(paper), BLUE5),
        (paper["line_tau_1"][0], SALMON),
    ):
        ax.plot(*(10**xy).T, color=tuple(PAPER_DOT_SHADE * c for c in colour), **PAPER_DOTS)
    ax.set_xlabel(r"$m_{\phi_1}$ [GeV]")
    ax.set_ylabel(r"$\lambda_{\rm tr}$")
    region_colour = {"teal": TEAL5, "blue": BLUE5, "light": BLUE5, "salmon": SALMON}
    label_lines = {
        "teal": np.column_stack((lms, teal)),
        "edge": np.column_stack((lms, edge)),
        "tau": band[: len(band) // 2],  # the CMB contour's lower branch
    }
    for region, text, line, x0, side in F5_LINE_LABELS:
        colour = hsv_to_rgb((rgb_to_hsv(region_colour[region])[0], *LABEL_SV[region]))
        line_label(f, ax, text, label_lines[line], x0, side, colour)
    at = offset_copy(ax.transAxes, f, x=LABEL_PAD_PT, y=-LABEL_PAD_PT, units="points")
    ax.text(
        0, 1, F5_CORNER, ha="left", va="top", transform=at, color=INK, zorder=8, linespacing=1.1
    )
    save(f, pdf, F5_MARGINS)


def main():
    with PdfPages(os.path.join(HERE, "semiproduction.pdf"), metadata={"CreationDate": None}) as pdf:
        runs = page_bringmann(pdf)
        ys, spectra, raw = load_spectra(runs)
        page_spectra(pdf, ys, spectra, SPECTRA_X)
        page_spectra(
            pdf,
            ys,
            raw,
            SPECTRA_X_P3,
            ylim=S3_YLIM,
            ylabel=r"$y^3 f^{(\phi_1)}(y)$",
            ylog=True,
            stacked=False,
        )
        page_fig5(pdf)


if __name__ == "__main__":
    main()
