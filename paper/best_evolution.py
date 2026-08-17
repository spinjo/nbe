"""BEST Fig. 4 (bottom right): the 2<->3 cannibal's number and energy density vs time, one curve per
coupling, against the exact asymptote.

|M|^2 = coupling^2 is a flat rate factor and H = 0, so lambda is exactly the time rescale
t -> lambda^2 t: the curves are one master curve read at different speeds, and a single conditional
network produces all of them. The bottom panel is that statement as a meter: n on the rescaled clock
over the lambda = 1 arm, which is exactly 1 if the conditioning is exact, and needs no reference run
of any kind. It shares the middle panel's scale, so the collapse error and the energy leak can be
read against each other. Neither dashed level is fitted: 2<->3 conserves energy
(rho/rho0 = 1) and drives mu to 0, so the endpoint temperature, and with it n/n0, follows from
e_BE(T) = e0 alone.

Reads this directory's best_evolution.npz (a run's plots_0/coupling.npz, see experiments/best/
plots.py::_plot_coupling) and writes best_evolution.pdf.

Unlike the other paper figures this one has no run script: it needs a full coupling-conditional 2<->3
march at production budget, which is a cluster job (see README.md). Produce and use it with
  venv/bin/python run.py --config-name=best_2to3_rho exp_type=best_2to3 seed=0
  cp runs/<scan>/<run>/plots_0/coupling.npz paper/best_evolution.npz
Run: venv/bin/python paper/best_evolution.py
     venv/bin/python paper/best_evolution.py --npz runs/<scan>/<run>/plots_0/coupling.npz
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from scipy.integrate import quad  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
NPZ_NAME = "best_evolution.npz"
F0 = dict(p0=3.0, w=2.0)  # BEST examples/2to3m1.py::init_f, hard-coded there too
Y_MAX = 200.0  # y^2*f0 is below 1e-38 of the peak here; an infinite limit only overflows the exp
QUAD = dict(limit=400, epsabs=1e-13, epsrel=1e-13)
# The endpoint this script's quadrature must reproduce, derived independently at m = 1 (n0 =
# 2.632069, e0 = 18.417377, both in the 1/2pi^2 measure). Checked at run time rather than in the
# test suite, so this file stands alone: a drift in F0, Y_MAX or the measure moves the paper's
# reference line and must not pass silently.
FIG4_ENDPOINT = dict(T=2.746628, n_over_n0=0.900272)
ENDPOINT_TOL = 1e-6

# a sequential map: the couplings are a ladder, not unrelated series. Blue because best_collision.py
# sets its own ladder in one blue hue, and the two figures are read side by side.
CMAP = "Blues"
CMAP_RANGE = (0.42, 0.95)  # below 0.42 the tint is too pale for a 1.3 pt line on white
REFERENCE_STYLE = dict(color="k", lw=0.8, ls="--", zorder=0)
# best_collision.py's guide rules: the labelled ticks of the short panels, drawn. Lighter than
# REFERENCE_STYLE on purpose -- an exact level and a tick are not the same statement.
GUIDE_STYLE = dict(color="k", lw=0.5, ls="--", zorder=0)
N_YLIM = (0.893, 1.007)  # the curves run from 1 to the asymptote; anything wider is dead space
N_YREF = (0.90, 0.95, 1.00)
# the lower two panels are both fluctuations about 1 at the 1e-3 level, and share a scale so that
# the energy leak and the collapse error can be read against each other
UNIT_YLIM = (0.998, 1.002)
UNIT_YREF = (0.999, 1.000, 1.001)
N_XTICKS = 5  # 0, 5000, ... 20000 at the shipped t_max
N_YLABEL = r"$n / n_{t=0}$"
E_YLABEL = r"$\rho / \rho_{t=0}$"
COLLAPSE_YLABEL = r"$n / n_{\lambda=1}$"
RESCALED_NOTE = r"$t \to \lambda^2 t$"  # the bottom panel's abscissa, on the shared ticks
LW = 1.3
YLABEL_X = -0.17  # best_collision.py's, so the two figures' y-labels sit on the same line
HEIGHTS = (2.6, 1, 1)  # best_collision.py's panel ratios, so the two figures line up side by side

# House style, shared with equilibrium.py / best_collision.py. Needs a LaTeX install with
# mathdesign/Charter; no fallback on purpose, since a silent font substitution would produce a
# figure that no longer matches the rest of the paper.
FONTSIZE = 15
# best_collision.py's PAGE/MARGINS verbatim, so this figure lines up with its page 1 side by side
PAGE = (5.5, 4.55)
MARGINS = dict(left=0.185, right=0.98, top=0.96, bottom=0.15)
matplotlib.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": "Charter",
        "text.usetex": True,
        "text.latex.preamble": (r"\usepackage[bitstream-charter]{mathdesign} \usepackage{amsmath}"),
        "font.size": FONTSIZE,
        "axes.titlesize": FONTSIZE,
        "axes.labelsize": FONTSIZE,
        "xtick.labelsize": FONTSIZE,
        "ytick.labelsize": FONTSIZE,
        "legend.fontsize": FONTSIZE,
        "figure.titlesize": FONTSIZE,
        "savefig.dpi": 300,
        "lines.markeredgewidth": 0.8,
        "xtick.major.size": 4,
        "ytick.major.size": 4,
    }
)


# --- the exact asymptote ------------------------------------------------------------------------


def _moment(f, mass, power):
    """(1/2pi^2) * int y^2 E^power f(y) dy -- power 0 is the number density, 1 the energy density."""

    def integrand(y):
        return y * y * np.sqrt(y * y + mass * mass) ** power * f(y)

    return quad(integrand, 0.0, Y_MAX, **QUAD)[0] / (2 * np.pi**2)


def f0(y):
    return 1.0 / (1.0 + np.exp((y - F0["p0"]) / F0["w"]))


def _bose(T, mass):
    # the exponent overflows while brentq probes small T; y^2*f is zero there either way
    return lambda y: 1.0 / np.expm1(np.minimum(np.sqrt(y * y + mass * mass) / T, 700.0))


def asymptote(mass):
    """The t -> inf endpoint of the cannibal, from the initial condition alone: phi phi <-> phi phi phi
    equilibrates chemically (mu = 0) but conserves energy, so T follows from e_BE(T) = e0 and the
    number density is then fixed. No solver output enters."""
    n0, e0 = _moment(f0, mass, 0), _moment(f0, mass, 1)
    T = brentq(lambda T: _moment(_bose(T, mass), mass, 1) - e0, 0.1, 100.0, xtol=1e-14)
    exact = dict(n0=n0, e0=e0, T=T, n_over_n0=_moment(_bose(T, mass), mass, 0) / n0)
    if mass == 1.0:
        for key, want in FIG4_ENDPOINT.items():
            if abs(exact[key] - want) > ENDPOINT_TOL:
                raise SystemExit(f"asymptote {key} = {exact[key]:.6f}, expected {want:.6f}")
    return exact


# --- loading ------------------------------------------------------------------------------------


def load(path):
    d = np.load(path)
    data = dict(
        meta=json.loads(str(d["meta"])),
        couplings=d["couplings"],
        lam2=d["lam2"],
        t=d["t"],
        n=d["n_over_n0"],
        e=d["e_over_e0"],
        n0=d["n0"],
        e0=d["e0"],
    )
    data["exact"] = asymptote(data["meta"]["mass"])
    return data


def check_consistency(data):
    """The dashed line is a 2<->3 statement (2->2 conserves the number density and ends at mu > 0),
    and the panel needs more than one coupling to be worth drawing."""
    meta = data["meta"]
    if "2to3" not in meta["exp_type"]:
        raise SystemExit(f"exp_type={meta['exp_type']!r}: the mu=0 asymptote only holds for 2<->3")
    n_lam = len(data["couplings"])
    if n_lam < 2:
        raise SystemExit(f"{n_lam} coupling(s): needs a run with evaluation.num_couplings > 1")
    for key in ("n", "e"):
        if data[key].shape != (len(data["t"]), n_lam):
            raise SystemExit(f"{key}: shape {data[key].shape} is not (n_steps, {n_lam})")
    # the collapse panel divides by exactly this factor, so it is not allowed to be a coincidence
    if not np.allclose(data["lam2"], data["couplings"] ** 2, rtol=1e-12, atol=0.0):
        raise SystemExit("lam2 is not couplings^2: the rate factor and the clock disagree")
    # and it is read against the lambda = 1 arm, which the grid has to contain rather than approach
    if np.abs(data["lam2"] - 1.0).min() > 1e-12:
        raise SystemExit("no lambda = 1 in the grid: the collapse panel has nothing to divide by")


def _collapse(data, k):
    """(lambda^2 t, n_k / n_{lambda=1}) -- the exact rescaling read as a ratio, so a perfect fit is
    flat at 1. Cut at t_max: past it the reference arm has no samples and np.interp silently clamps
    to its last one, which would draw a drift that is the interpolation's and not the model's."""
    t, ref = data["t"], int(np.argmin(np.abs(data["lam2"] - 1.0)))
    x = data["lam2"][k] * t
    on = x <= t[-1]
    return x[on], data["n"][on, k] / np.interp(x[on], t, data["n"][:, ref])


def summarize(data):
    """Console table behind the figure. The IC row is the honest size of the pretrain mismatch: the
    dashed line is anchored on the analytic f0, the curves on the network's fit to it."""
    exact, meta = data["exact"], data["meta"]
    budget = f"Ns={meta['batchsize']} x {meta['nsamples']} x {meta['accumulate_nsamples']}"
    print(f"{meta['exp_name']} seed {meta['seed']}, w={meta['log_coupling_width']} dec, {budget}")
    print(f"exact endpoint: T={exact['T']:.6f}  n/n0={exact['n_over_n0']:.6f} (mu=0, e conserved)")
    print(f"analytic IC:    n0={exact['n0']:.6f}  e0={exact['e0']:.6f}")
    print(
        f"{'lambda':>8} {'n0 fit':>9} {'e0 fit':>9} {'n/n0 end':>9} {'vs exact':>9} "
        f"{'max|e/e0-1|':>12} {'max|collapse-1|':>16}"
    )
    for k, lam in enumerate(data["couplings"]):
        print(
            f"{lam:>8.4g} {data['n0'][k]:>9.5f} {data['e0'][k]:>9.4f} "
            f"{data['n'][-1, k]:>9.5f} {data['n'][-1, k] - exact['n_over_n0']:>+9.2e} "
            f"{np.abs(data['e'][:, k] - 1.0).max():>12.2e} "
            f"{np.abs(_collapse(data, k)[1] - 1.0).max():>16.2e}"
        )


# --- the figure ---------------------------------------------------------------------------------


def _colors(n):
    lo, hi = CMAP_RANGE
    return [plt.get_cmap(CMAP)(lo + (hi - lo) * i / max(n - 1, 1)) for i in range(n)]


def _save(fig, file):
    fig.subplots_adjust(**MARGINS)
    fig.savefig(file, format="pdf")
    plt.close(fig)


def plot_evolution(data, file):
    fig, (ax_n, ax_e, ax_c) = plt.subplots(
        3,
        1,
        figsize=PAGE,
        sharex=True,
        height_ratios=HEIGHTS,
        gridspec_kw={"hspace": 0.0},
    )
    t_max = float(data["meta"]["t_max"])
    t, n_end = data["t"], data["exact"]["n_over_n0"]
    for k, color in enumerate(_colors(len(data["couplings"]))):
        label = rf"$\lambda = {data['couplings'][k]:.2f}$"
        ax_n.plot(t, data["n"][:, k], color=color, lw=LW, label=label)
        ax_e.plot(t, data["e"][:, k], color=color, lw=LW)
        ax_c.plot(*_collapse(data, k), color=color, lw=LW)
    # the exact levels: rho/rho0 = 1 because 2<->3 conserves energy, n/n0 because mu -> 0 at that
    # energy, and the collapse is exact. Behind the curves -- they are what the figure is about.
    for axis, level in ((ax_n, n_end), (ax_e, 1.0), (ax_c, 1.0)):
        axis.axhline(level, **REFERENCE_STYLE)

    ax_n.set_ylim(*N_YLIM)
    ax_n.set_yticks(N_YREF)
    ax_n.set_ylabel(N_YLABEL)
    for axis, ylabel in ((ax_e, E_YLABEL), (ax_c, COLLAPSE_YLABEL)):
        axis.set_ylim(*UNIT_YLIM)
        axis.set_yticks(UNIT_YREF)
        axis.set_ylabel(ylabel)
        # the +-1e-3 ticks as rules too: a panel this short leaves no room to walk a wiggle back to
        # its axis, and these two are the scale the whole panel is about
        for level in UNIT_YREF:
            if level != 1.0:  # 1.0 is the exact level drawn above, not a guide
                axis.axhline(level, **GUIDE_STYLE)
    # the abscissa is the only thing that differs, and it reads on the same ticks, so it is a note
    # rather than an axis of its own -- which is what lets all three panels share one clock. Bottom
    # LEFT: every curve starts pinned at 1, so that corner is the one the data never enters.
    ax_c.text(0.02, 0.08, RESCALED_NOTE, transform=ax_c.transAxes, ha="left", va="bottom")

    ax_c.set_xlim(0.0, t_max)
    ax_c.set_xlabel(r"$t$")
    ax_c.set_xticks(np.linspace(0.0, t_max, N_XTICKS))
    # the last tick sits on the axes edge, where a centred five-digit label runs off the page
    ax_c.get_xticklabels()[-1].set_horizontalalignment("right")
    for axis in (ax_n, ax_e, ax_c):
        axis.yaxis.set_label_coords(YLABEL_X, 0.5)

    # the colour ladder is the only thing a reader cannot infer, and the band above the relaxed
    # curves is the one place on the page wide enough to name it
    ax_n.legend(
        loc="upper right",
        frameon=False,
        handlelength=1.2,
        handletextpad=0.4,
        labelspacing=0.2,
        borderpad=0.2,
        borderaxespad=0.6,
    )
    _save(fig, file)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=os.path.join(HERE, NPZ_NAME))
    ap.add_argument("--out-dir", default=HERE)
    args = ap.parse_args()

    data = load(args.npz)
    check_consistency(data)
    summarize(data)

    path = os.path.join(args.out_dir, "best_evolution.pdf")
    with PdfPages(path) as file:
        plot_evolution(data, file)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
