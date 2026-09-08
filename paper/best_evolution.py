"""BEST Fig. 4 evolution/collapse plot; reads best_evolution/, writes best_evolution.pdf."""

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
from style import STACK_HEIGHTS, STACK_MARGINS, STACK_PAGE, save, use_house_style  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
NPZ_NAME = "best_evolution.npz"
F0 = dict(p0=3.0, w=2.0)  # BEST examples/2to3m1.py::init_f, hard-coded there too
Y_MAX = 200.0
QUAD = dict(limit=400, epsabs=1e-13, epsrel=1e-13)
FIG4_ENDPOINT = dict(T=2.746628, n_over_n0=0.900272)
ENDPOINT_TOL = 1e-6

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
    """(1/2pi^2) * int y^2 E^power f(y) dy; power 0 is the number density, 1 the energy density."""

    def integrand(y):
        return y * y * np.sqrt(y * y + mass * mass) ** power * f(y)

    return quad(integrand, 0.0, Y_MAX, **QUAD)[0] / (2 * np.pi**2)


def f0(y):
    return 1.0 / (1.0 + np.exp((y - F0["p0"]) / F0["w"]))


def _bose(T, mass):
    # clamped: brentq probes small T, where the unclamped exponent overflows
    return lambda y: 1.0 / np.expm1(np.minimum(np.sqrt(y * y + mass * mass) / T, 700.0))


def asymptote(mass):
    """The t -> inf endpoint of the cannibal: e_BE(T) = e0 fixes T (mu=0), then n0/n follow."""
    n0, e0 = _moment(f0, mass, 0), _moment(f0, mass, 1)
    T = brentq(lambda T: _moment(_bose(T, mass), mass, 1) - e0, 0.1, 100.0, xtol=1e-14)
    exact = dict(n0=n0, e0=e0, T=T, n_over_n0=_moment(_bose(T, mass), mass, 0) / n0)
    if mass == 1.0:
        for key, want in FIG4_ENDPOINT.items():
            if abs(exact[key] - want) > ENDPOINT_TOL:
                raise SystemExit(f"asymptote {key} = {exact[key]:.6f}, expected {want:.6f}")
    return exact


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
    """Fails loudly if the npz isn't a multi-coupling 2<->3 run with a lambda=1 arm."""
    meta = data["meta"]
    if "2to3" not in meta["exp_type"]:
        raise SystemExit(f"exp_type={meta['exp_type']!r}: the mu=0 asymptote only holds for 2<->3")
    n_lam = len(data["couplings"])
    if n_lam < 2:
        raise SystemExit(f"{n_lam} coupling(s): needs a run with evaluation.num_couplings > 1")
    for key in ("n", "e"):
        if data[key].shape != (len(data["t"]), n_lam):
            raise SystemExit(f"{key}: shape {data[key].shape} is not (n_steps, {n_lam})")
    if not np.allclose(data["lam2"], data["couplings"] ** 2, rtol=1e-12, atol=0.0):
        raise SystemExit("lam2 is not couplings^2: the rate factor and the clock disagree")
    if np.abs(data["lam2"] - 1.0).min() > 1e-12:
        raise SystemExit("no lambda = 1 in the grid: the collapse panel has nothing to divide by")


def _collapse(data, k):
    """(lambda^2 t, n_k / n_{lambda=1}); cut at t_max so np.interp can't clamp past the ref arm."""
    t, ref = data["t"], int(np.argmin(np.abs(data["lam2"] - 1.0)))
    x = data["lam2"][k] * t
    on = x <= t[-1]
    return x[on], data["n"][on, k] / np.interp(x[on], t, data["n"][:, ref])


def summarize(data):
    """Prints the console table backing the figure."""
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
    t, n_end = data["t"], data["exact"]["n_over_n0"]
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
    ax_c.text(0.02, 0.08, RESCALED_NOTE, transform=ax_c.transAxes, ha="left", va="bottom")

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
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=os.path.join(HERE, "best_evolution", NPZ_NAME))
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
