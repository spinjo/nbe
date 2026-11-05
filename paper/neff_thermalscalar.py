"""N_eff over the (m_phi, r) plane of the thermal-scalar scenario from one amortised march, against
the measured N_eff band. Reads neff_thermalscalar/neff_thermalscalar.npz, writes
neff_thermalscalar.pdf.
"""

import os

import matplotlib
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import FixedFormatter, FixedLocator
from style import page, use_house_style

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

NEFF_OBS, NEFF_OBS_ERR = 2.81, 0.12
NEFF_SM = 3.044
CB_RANGE = (1.5, NEFF_SM)
R_AXIS_MIN = 2.0

COLD_FLOOR = "#B87F52"
COLD = "#E9A867"
COLD_NEAR = "#F4CDA6"
COLD_EDGE = "#FAE4CD"
BAND_EDGE, BAND_CORE = "#B2DDC5", "#3D996B"
HOT_EDGE = "#CBDFF0"
HOT = "#6D9EC6"
EDGE_SOFT = 0.015
CB_TICK = 0.5
CB_MIN_GAP = 0.12

XLABEL = r"$m_\phi$ [MeV]"
YLABEL = r"$r = m_{A'}/m_\phi$"

# set in one row with neff_evolution.py
FONTSIZE = 15
BLOCK_W = 4.07
GUTTER = (0.65, 0.33)  # right gutter holds the colorbar labels
YLABEL_IN = 0.42


PAGE, MARGINS = page(BLOCK_W, GUTTER)

use_house_style(FONTSIZE, legend_fontsize=FONTSIZE - 2)


def _traffic(vmin, vmax):
    """Colormap in N_eff units: orange below, green on, blue above the measured band."""
    lo, hi = NEFF_OBS - NEFF_OBS_ERR, NEFF_OBS + NEFF_OBS_ERR
    half = 0.5 * EDGE_SOFT
    nodes = [
        (vmin, COLD_FLOOR),
        (vmin + 0.45 * (lo - vmin), COLD),
        (lo - 0.35, COLD_NEAR),
        (lo - half, COLD_EDGE),
        (lo + half, BAND_EDGE),
        (NEFF_OBS, BAND_CORE),
        (hi - half, BAND_EDGE),
        (hi + half, HOT_EDGE),
        (vmax, HOT),
    ]
    stops = [(v - vmin) / (vmax - vmin) for v, _ in nodes]
    colors = [c for _, c in nodes]
    return LinearSegmentedColormap.from_list("neff", list(zip(stops, colors, strict=True)))


def load(path):
    """{(m_phi, r): N_eff} over the plane."""
    d = np.load(path)
    return {
        (round(float(a), 6), round(float(b), 6)): float(c)
        for a, b, c in zip(d["m_phi"], d["r"], d["neff"], strict=True)
    }


def as_surface(points):
    ms = sorted({m for m, _ in points})
    rs = sorted({r for _, r in points})
    z = np.array([[points[(m, r)] for r in rs] for m in ms])
    return np.array(ms), np.array(rs), z


def round_levels(vmin, vmax):
    """CB_TICK multiples strictly inside (vmin, vmax)."""
    first = np.ceil(vmin / CB_TICK + 1e-9) * CB_TICK
    return [float(v) for v in np.arange(first, vmax, CB_TICK) if vmin < v < vmax]


def cb_ticks(lo, hi):
    """Colorbar tick values/labels: the floor, the measurement, and non-crowding round levels."""
    named = [lo, NEFF_OBS]
    rounds = [v for v in round_levels(lo, hi) if all(abs(v - s) > CB_MIN_GAP for s in named)]
    values = sorted([*named, *rounds])
    return values, [f"{v:g}" if v in named else f"{v:.1f}" for v in values]


def rules(ax, ms, rs, z):
    """Contours: round levels dashed, the 1 sigma edges dot-dashed, the measurement solid."""
    lo, hi = NEFF_OBS - NEFF_OBS_ERR, NEFF_OBS + NEFF_OBS_ERR
    style = (
        (round_levels(z.min(), z.max()), 0.8, "--", 2),
        ([lo, hi], 1.0, "-.", 3),
        ([NEFF_OBS], 1.8, "-", 4),
    )
    for levels, lw, dash, zorder in style:
        if levels:
            ax.contour(
                ms,
                rs,
                z.T,
                levels=levels,
                colors="k",
                linewidths=lw,
                linestyles=dash,
                zorder=zorder,
            )


def place_ylabel(fig, ax):
    """Place the y-label YLABEL_IN inches left of the axes; call after subplots_adjust."""
    width_in = ax.get_position().width * fig.get_size_inches()[0]
    ax.get_yaxis().set_label_coords(-YLABEL_IN / width_in, 0.5)


def axes_style(ax, ms, rs):
    """Axis styling: log mass, r from R_AXIS_MIN."""
    ax.set_xscale("log")
    ax.set_xlim(ms[0], ms[-1])
    ax.set_ylim(R_AXIS_MIN, rs[-1])
    ax.set_yticks(np.arange(R_AXIS_MIN, rs[-1] + 1e-9, 0.1))
    ax.set_xlabel(XLABEL)
    ax.set_ylabel(YLABEL)
    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks([2, 3, 5, 10, 20])


def draw(surface, pdf):
    ms, rs, z = as_surface(surface)

    fig, ax = plt.subplots(figsize=PAGE)
    vmin, vmax = CB_RANGE
    norm = Normalize(vmin=vmin, vmax=vmax)
    mesh = ax.pcolormesh(
        ms,
        rs,
        z.T,
        cmap=_traffic(vmin, vmax),
        norm=norm,
        shading="nearest",
        rasterized=True,
        zorder=0,
    )
    rules(ax, ms, rs, z)

    cb = fig.colorbar(mesh, ax=ax, pad=0.02)
    cb.set_label(r"$N_\mathrm{eff}$")
    values, labels = cb_ticks(vmin, vmax)
    cb.ax.yaxis.set_major_locator(FixedLocator(values))
    cb.ax.yaxis.set_major_formatter(FixedFormatter(labels))
    for levels, lw, dash in (
        (round_levels(vmin, vmax), 0.8, "--"),
        ([NEFF_OBS - NEFF_OBS_ERR, NEFF_OBS + NEFF_OBS_ERR], 1.0, "-."),
        ([NEFF_OBS], 1.8, "-"),
    ):
        for level in levels:
            cb.ax.axhline(level, color="k", lw=lw, ls=dash)

    axes_style(ax, ms, rs)
    fig.subplots_adjust(**MARGINS)
    place_ylabel(fig, ax)
    pdf.savefig(fig)
    plt.close(fig)


def main():
    with PdfPages(os.path.join(HERE, "neff_thermalscalar.pdf")) as pdf:
        draw(load(os.path.join(HERE, "neff_thermalscalar", "neff_thermalscalar.npz")), pdf)


if __name__ == "__main__":
    main()
