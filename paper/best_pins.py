"""Moment-pin ablation on the BEST marches, n/n0 and rho/rho0 with and without the number and energy
pins, one page per process (2<->2, 2<->3). Reads best_pins/, writes best_pins.pdf; --install first
collects best_pins/ from the telemetry of runs/best_pins/<process>_<arm>.
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from style import STACK_MARGINS, STACK_PAGE, save, use_house_style  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
NPZ_DIR = os.path.join(HERE, "best_pins")

RUNS = "runs/best_pins"
PROCESSES = ("2to2", "2to3")
# (arm, label, color)
ARMS = (
    ("pin_off", r"$\psi = ()$ (naive)", "#6BAFD6"),
    ("pin_E", r"$\psi = (E)$", "#0B4F8A"),
    ("pin_N", r"$\psi = (1)$", "#E8820C"),
    ("pin_NE", r"$\psi = (1, E)$ (default)", "#7F2704"),
)
TAGS = {"2to2": r"$\phi\phi \leftrightarrow \phi\phi$ only", "2to3": "all processes"}
N_EXACT_2TO3 = 0.900272  # n/n0 at t -> inf, see best_evolution.py

REFERENCE_STYLE = dict(color="k", lw=0.8, ls="--", zorder=0)
GUIDE_STYLE = dict(color="k", lw=0.5, ls="--", zorder=0)
E_AXIS = dict(ylim=(0.9985, 1.0015), yticks=(0.999, 1.0, 1.001), guides=(0.999, 1.001))
HEIGHTS = (2.6, 1)
# 2to2 n panel on the rho panel's scale, the extra range is legend and tag space
_E_LO, _E_HI = E_AXIS["ylim"]
N_AXIS = {
    "2to2": dict(E_AXIS, ylim=(_E_LO, _E_LO + HEIGHTS[0] / HEIGHTS[1] * (_E_HI - _E_LO))),
    "2to3": dict(ylim=(0.893, 1.02), yticks=(0.90, 0.95, 1.00), guides=()),  # top room for the tag
}
N_YLABEL = r"$n / n_{t=0}$"
E_YLABEL = r"$\rho / \rho_{t=0}$"
N_XTICKS = 5
LW = 1.3
YLABEL_X = -0.17

FONTSIZE = 15
PAGE, MARGINS = STACK_PAGE, STACK_MARGINS
use_house_style(FONTSIZE)


def install():
    """One npz per process from the arms' telemetry, with the t = 0 fit as the normalisation."""
    os.makedirs(NPZ_DIR, exist_ok=True)
    for process in PROCESSES:
        out = {}
        for arm, *_ in ARMS:
            tel = np.load(os.path.join(RUNS, f"{process}_{arm}", "plots_0", "telemetry.npz"))
            out[f"{arm}/t"] = np.concatenate([[0.0], tel["clock"]])
            out[f"{arm}/n"] = np.concatenate([[1.0], tel["step/n_over_n0"]])
            out[f"{arm}/e"] = np.concatenate([[1.0], tel["step/e_over_e0"]])
        np.savez(os.path.join(NPZ_DIR, f"{process}.npz"), **out)


def load():
    data = {}
    for process in PROCESSES:
        d = np.load(os.path.join(NPZ_DIR, f"{process}.npz"))
        data[process] = {arm: {k: d[f"{arm}/{k}"] for k in "tne"} for arm, *_ in ARMS}
    return data


def _axis(ax, spec, ylabel):
    ax.set_ylim(*spec["ylim"])
    ax.set_yticks(spec["yticks"])
    ax.ticklabel_format(axis="y", useOffset=False)
    ax.set_ylabel(ylabel)
    ax.yaxis.set_label_coords(YLABEL_X, 0.5)
    for level in spec["guides"]:
        ax.axhline(level, **GUIDE_STYLE)


def plot_process(process, arms, file):
    fig, (ax_n, ax_e) = plt.subplots(
        2, 1, figsize=PAGE, sharex=True, height_ratios=HEIGHTS, gridspec_kw={"hspace": 0.0}
    )
    for arm, label, color in ARMS:
        a = arms[arm]
        ax_n.plot(a["t"], a["n"], color=color, lw=LW, label=label)
        ax_e.plot(a["t"], a["e"], color=color, lw=LW)
    ax_n.axhline(N_EXACT_2TO3 if process == "2to3" else 1.0, **REFERENCE_STYLE)
    ax_e.axhline(1.0, **REFERENCE_STYLE)
    _axis(ax_n, N_AXIS[process], N_YLABEL)
    _axis(ax_e, E_AXIS, E_YLABEL)

    t_max = float(arms[ARMS[0][0]]["t"][-1])
    ax_e.set_xlim(0.0, t_max)
    ax_e.set_xlabel(r"$t$")
    ax_e.set_xticks(np.linspace(0.0, t_max, N_XTICKS))
    ax_e.get_xticklabels()[-1].set_horizontalalignment("right")

    ax_n.text(0.04, 0.95, TAGS[process], transform=ax_n.transAxes, ha="left", va="top")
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
    ap.add_argument("--install", action="store_true")
    if ap.parse_args().install:
        install()
    with PdfPages(os.path.join(HERE, "best_pins.pdf")) as file:
        for process, arms in load().items():
            plot_process(process, arms, file)


if __name__ == "__main__":
    main()
