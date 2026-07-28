"""BEST Fig. 4 (bottom right): the 2<->3 cannibal's number and energy density vs time, one curve per
coupling, against the exact asymptote.

|M|^2 = coupling^2 is a flat rate factor and H = 0, so lambda is exactly the time rescale
t -> lambda^2 t: the curves are one master curve read at different speeds, and a single conditional
network produces all of them. Neither dashed level is fitted -- 2<->3 conserves energy (E/E0 = 1)
and drives mu to 0, so the endpoint temperature, and with it N/N0, follows from e_BE(T) = e0 alone.

Reads this directory's best_evolution.npz (a run's plots_0/coupling.npz, see experiments/best/
plots.py::_plot_coupling) and writes best_evolution.pdf.
Produce the input with a coupling-conditional 2<->3 run, e.g.
  venv/bin/python run.py --config-name=best_2to3_rho exp_type=best_2to3 seed=0
then copy runs/best_2to3_rho/<run>/plots_0/coupling.npz here as best_evolution.npz.
Run: venv/bin/python paper/best_evolution.py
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

CMAP = "viridis"  # a sequential map: the couplings are a ladder, not unrelated series
CMAP_RANGE = (0.0, 0.88)  # stop short of viridis' pale yellow, which does not read on white
N_STYLE = dict(ls="-")
E_STYLE = dict(ls="--")
REFERENCE_STYLE = dict(color="k", lw=0.8, ls="--", zorder=0)
YLIM = (0.88, 1.035)
YREF = (0.90, 0.95, 1.00)
N_XTICKS = 6  # 0, 4000, ... 20000 at the shipped t_max
LW = 1.3
YLABEL_X = -0.17  # best_collision.py's, so the two figures' y-labels sit on the same line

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


def summarize(data):
    """Console table behind the figure. The IC row is the honest size of the pretrain mismatch: the
    dashed line is anchored on the analytic f0, the curves on the network's fit to it."""
    exact, meta = data["exact"], data["meta"]
    budget = f"Ns={meta['batchsize']} x {meta['nsamples']} x {meta['accumulate_nsamples']}"
    print(f"{meta['exp_name']} seed {meta['seed']}, w={meta['log_coupling_width']} dec, {budget}")
    print(f"exact endpoint: T={exact['T']:.6f}  n/n0={exact['n_over_n0']:.6f} (mu=0, e conserved)")
    print(f"analytic IC:    n0={exact['n0']:.6f}  e0={exact['e0']:.6f}")
    head = ("lambda", "n0 fit", "e0 fit", "n/n0 end", "vs exact", "max|e/e0-1|")
    print(f"{head[0]:>8} {head[1]:>9} {head[2]:>9} {head[3]:>9} {head[4]:>9} {head[5]:>12}")
    for k, lam in enumerate(data["couplings"]):
        print(
            f"{lam:>8.4g} {data['n0'][k]:>9.5f} {data['e0'][k]:>9.4f} "
            f"{data['n'][-1, k]:>9.5f} {data['n'][-1, k] - exact['n_over_n0']:>+9.2e} "
            f"{np.abs(data['e'][:, k] - 1.0).max():>12.2e}"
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
    fig, ax = plt.subplots(figsize=PAGE)
    t_max = float(data["meta"]["t_max"])
    t = data["t"]
    for k, color in enumerate(_colors(len(data["couplings"]))):
        ax.plot(t, data["n"][:, k], color=color, lw=LW, **N_STYLE)
        ax.plot(t, data["e"][:, k], color=color, lw=LW, **E_STYLE)
    # the two exact levels: E/E0 = 1 because 2<->3 conserves energy, N/N0 because mu -> 0 at that
    # energy. Behind the curves -- they are what the figure is about.
    for level in (1.0, data["exact"]["n_over_n0"]):
        ax.axhline(level, **REFERENCE_STYLE)

    ax.set_xlim(0.0, t_max)
    ax.set_ylim(*YLIM)
    ax.set_xlabel(r"$t$")
    ax.set_ylabel("density / initial")
    ax.set_yticks(YREF)
    ax.yaxis.set_label_coords(YLABEL_X, 0.5)
    ax.set_xticks(np.linspace(0.0, t_max, N_XTICKS))
    # the last tick sits on the axes edge, where a centred five-digit label runs off the page
    ax.get_xticklabels()[-1].set_horizontalalignment("right")
    # only the two line styles get a key; the colour ladder is the coupling, which the caption names
    # and no reader reads off a curve. It goes on the right, in the band the N and E families leave
    # empty once the fast arms have relaxed.
    for label, style in ((r"$N / N_0$", N_STYLE), (r"$E / E_0$", E_STYLE)):
        ax.plot([], [], color="0.35", lw=LW, label=label, **style)
    ax.legend(
        loc="center right",
        frameon=False,
        handlelength=1.8,
        handletextpad=0.4,
        labelspacing=0.25,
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
