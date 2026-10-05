"""phi phi <-> phi phi phi thermalisation over a grid of couplings lambda: n/n0, rho/rho0 and the
collapse under t -> lambda^2 t. Reads best_evolution/, writes best_evolution.pdf.
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from scipy.integrate import quad  # noqa: E402
from scipy.optimize import brentq  # noqa: E402
from style import STACK_HEIGHTS, STACK_MARGINS, STACK_PAGE, save, use_house_style  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
F0 = dict(p0=3.0, w=2.0)  # BEST examples/2to3m1.py::init_f
Y_MAX = 200.0
QUAD = dict(limit=400, epsabs=1e-13, epsrel=1e-13)

CMAP = "Blues"
CMAP_RANGE = (0.42, 0.95)
REFERENCE_STYLE = dict(color="k", lw=0.8, ls="--", zorder=0)
GUIDE_STYLE = dict(color="k", lw=0.5, ls="--", zorder=0)
N_YLIM = (0.893, 1.007)
N_YREF = (0.90, 0.95, 1.00)
UNIT_YLIM = (0.998, 1.002)
UNIT_YREF = (0.999, 1.000, 1.001)
N_XTICKS = 5
N_YLABEL = r"$n / n_{t=0}$"
E_YLABEL = r"$\rho / \rho_{t=0}$"
COLLAPSE_YLABEL = r"$n / n_{\lambda=1}$"
RESCALED_NOTE = r"$t \to \lambda^2 t$"
LW = 1.3
YLABEL_X = -0.17

FONTSIZE = 15
HEIGHTS, PAGE, MARGINS = STACK_HEIGHTS, STACK_PAGE, STACK_MARGINS
use_house_style(FONTSIZE)


def _moment(f, mass, power):
    """(1/2pi^2) int y^2 E^power f(y) dy."""

    def integrand(y):
        return y * y * np.sqrt(y * y + mass * mass) ** power * f(y)

    return quad(integrand, 0.0, Y_MAX, **QUAD)[0] / (2 * np.pi**2)


def f0(y):
    return 1.0 / (1.0 + np.exp((y - F0["p0"]) / F0["w"]))


def _bose(T, mass):
    # clamped: brentq probes small T, where the unclamped exponent overflows
    return lambda y: 1.0 / np.expm1(np.minimum(np.sqrt(y * y + mass * mass) / T, 700.0))


def asymptote(mass):
    """n/n0 at t -> inf: Bose-Einstein at mu = 0 with the initial energy density."""
    n0, e0 = _moment(f0, mass, 0), _moment(f0, mass, 1)
    T = brentq(lambda T: _moment(_bose(T, mass), mass, 1) - e0, 0.1, 100.0, xtol=1e-14)
    return _moment(_bose(T, mass), mass, 0) / n0


def load(path):
    d = np.load(path)
    meta = json.loads(str(d["meta"]))
    return dict(
        meta=meta,
        couplings=d["couplings"],
        lam2=d["lam2"],
        t=d["t"],
        n=d["n_over_n0"],
        e=d["e_over_e0"],
        n_end=asymptote(meta["mass"]),
    )


def _collapse(data, k):
    """(lambda^2 t, n_k / n_{lambda=1}), cut at t_max."""
    t, ref = data["t"], int(np.argmin(np.abs(data["lam2"] - 1.0)))
    x = data["lam2"][k] * t
    on = x <= t[-1]
    return x[on], data["n"][on, k] / np.interp(x[on], t, data["n"][:, ref])


def _colors(n):
    lo, hi = CMAP_RANGE
    return [plt.get_cmap(CMAP)(lo + (hi - lo) * i / max(n - 1, 1)) for i in range(n)]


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
    t, n_end = data["t"], data["n_end"]
    for k, color in enumerate(_colors(len(data["couplings"]))):
        label = rf"$\lambda = {data['couplings'][k]:.2f}$"
        ax_n.plot(t, data["n"][:, k], color=color, lw=LW, label=label)
        ax_e.plot(t, data["e"][:, k], color=color, lw=LW)
        ax_c.plot(*_collapse(data, k), color=color, lw=LW)
    for axis, level in ((ax_n, n_end), (ax_e, 1.0), (ax_c, 1.0)):
        axis.axhline(level, **REFERENCE_STYLE)

    ax_n.set_ylim(*N_YLIM)
    ax_n.set_yticks(N_YREF)
    ax_n.set_ylabel(N_YLABEL)
    for axis, ylabel in ((ax_e, E_YLABEL), (ax_c, COLLAPSE_YLABEL)):
        axis.set_ylim(*UNIT_YLIM)
        axis.set_yticks(UNIT_YREF)
        axis.set_ylabel(ylabel)
        for level in UNIT_YREF:
            if level != 1.0:
                axis.axhline(level, **GUIDE_STYLE)
    ax_c.text(0.02, 0.02, RESCALED_NOTE, transform=ax_c.transAxes, ha="left", va="baseline")

    ax_c.set_xlim(0.0, t_max)
    ax_c.set_xlabel(r"$t$")
    ax_c.set_xticks(np.linspace(0.0, t_max, N_XTICKS))
    ax_c.get_xticklabels()[-1].set_horizontalalignment("right")
    for axis in (ax_n, ax_e, ax_c):
        axis.yaxis.set_label_coords(YLABEL_X, 0.5)

    ax_n.legend(
        loc="upper right",
        frameon=False,
        handlelength=1.2,
        handletextpad=0.4,
        labelspacing=0.2,
        borderpad=0.2,
        borderaxespad=0.6,
    )
    save(fig, file, MARGINS)


def main():
    data = load(os.path.join(HERE, "best_evolution", "best_evolution.npz"))
    with PdfPages(os.path.join(HERE, "best_evolution.pdf")) as file:
        plot_evolution(data, file)


if __name__ == "__main__":
    main()
