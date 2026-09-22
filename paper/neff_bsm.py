"""N_eff over the (m_phi, r) plane of BSM scenario iia; reads neff_bsm/, writes neff_bsm.pdf.

The surface is ONE amortized march, regridded (../REPRODUCE.md section 7), drawn over its own
condition prior's mass range. No seed spread is drawn: the plane's error is its amortization gap
against per-point marches (up to ~1.5e-3), which a seed ensemble does not see.

Run: venv/bin/python paper/neff_bsm.py"""

import argparse
import glob
import json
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
MARK_MAX = 200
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

# set in one row with neff_evolution.py, so the shared page geometry comes from style.py
# bbox_inches="tight" is banned here
FONTSIZE = 15
BLOCK_W = 4.07
GUTTER = (0.65, 0.33)  # right gutter is required: colorbar labels extend past BLOCK_W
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
    assert all(b > a for a, b in zip(stops, stops[1:], strict=False)), (
        f"nodes out of order: {stops}"
    )
    colors = [c for _, c in nodes]
    return LinearSegmentedColormap.from_list("neff", list(zip(stops, colors, strict=True)))


def load(npz_dir):
    """The one full-window amortized (m_phi, r) plane in npz_dir: {(m, r): N_eff} and its prior's
    mass range m_phi * 10**(+-log_mass_width)."""
    planes = []
    for f in sorted(glob.glob(os.path.join(npz_dir, "*.npz"))):
        d = np.load(f, allow_pickle=True)
        m = json.loads(str(d["meta"]))
        if not m.get("bsm_enabled") or m.get("neutrino_fd") or m["march_incomplete"]:
            continue
        if m["logx_max"] < 4.0 or "neff_by_mass" not in d.files or not m.get("bsm_r_bounds"):
            continue
        planes.append((f, d, m))
    if len(planes) != 1:
        raise SystemExit(
            f"{npz_dir} holds {len(planes)} full-window BSM planes, the figure draws exactly one: "
            "see ../REPRODUCE.md section 7"
        )
    _, d, m = planes[0]
    points = {
        (round(float(a), 6), round(float(b), 6)): float(c)
        for a, b, c in zip(d["m_phi"], d["r_by_point"], d["neff_by_mass"], strict=True)
    }
    w = float(m["bsm_log_mass_width"])
    return points, (m["bsm_m_phi"] * 10**-w, m["bsm_m_phi"] * 10**w)


def as_surface(points):
    """Build the (m_phi, r) -> N_eff surface."""
    ms = sorted({m for m, _ in points})
    rs = sorted({r for _, r in points})
    assert len(points) == len(ms) * len(rs), f"grid is not rectangular: {len(points)} points"
    z = np.array([[points[(m, r)] for r in rs] for m in ms])
    return np.array(ms), np.array(rs), z


def clip_mass(points, limit):
    """Drop eval points with m_phi outside `limit`, with 1e-6 relative slack for the prior's own
    endpoints (e.g. 0.999999995 / 20.0000001)."""
    lo, hi = limit
    kept = {
        k: v
        for k, v in points.items()
        if (lo is None or k[0] >= lo * (1 - 1e-6)) and (hi is None or k[0] <= hi * (1 + 1e-6))
    }
    assert kept, f"the mass limit {limit} keeps no eval point"
    return kept, len(points) - len(kept)


def resolution(ms, rs, z):
    """Largest N_eff step between neighbouring eval points, per axis."""
    return float(np.abs(np.diff(z, axis=0)).max()), float(np.abs(np.diff(z, axis=1)).max())


def crossings(ms, rs, z, level):
    """m_phi where each r column crosses `level`, by log-mass interpolation."""
    out = []
    for j, r in enumerate(rs):
        col = z[:, j]
        i = int(np.argmin(np.abs(col - level)))
        i = min(max(i - (col[i] > level), 0), len(col) - 2)
        t = (level - col[i]) / (col[i + 1] - col[i])
        out.append((r, 10 ** (np.log10(ms[i]) + t * (np.log10(ms[i + 1]) - np.log10(ms[i])))))
    return out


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
    """Draw dashed/dot-dashed/solid contours for round levels, 1 sigma edges, and measurement."""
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
    # nearest shading only -- gouraud would interpolate between points, misrepresenting the data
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

    if len(ms) * len(rs) <= MARK_MAX:
        pts = np.array([(m, r) for m in ms for r in rs])
        ax.plot(
            pts[:, 0],
            pts[:, 1],
            "o",
            ms=3.0,
            mfc="none",
            mec="0.2",
            mew=0.7,
            clip_on=False,  # the r rows sit ON the axis limits
            zorder=4,
        )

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
    return ms, rs, z


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--npz-dir", default=os.path.join(HERE, "neff_bsm"))
    p.add_argument("--out-dir", default=HERE)
    p.add_argument(
        "--mass-limit",
        type=float,
        nargs=2,
        default=None,
        metavar=("LO", "HI"),
        help="m_phi [MeV] the surface is drawn over; default: the march's condition prior",
    )
    args = p.parse_args()

    surface, prior = load(args.npz_dir)
    limit = prior if args.mass_limit is None else tuple(args.mass_limit)
    surface, dropped = clip_mass(surface, limit)
    print(f"m_phi in [{limit[0]:.6g}, {limit[1]:.6g}] MeV: {dropped} eval points dropped")
    path = os.path.join(args.out_dir, "neff_bsm.pdf")
    with PdfPages(path) as pdf:
        ms, rs, z = draw(surface, pdf)

    d_mass, d_r = resolution(ms, rs, z)
    print(f"eval grid: {len(ms)} masses x {len(rs)} r values")
    print(f"largest N_eff step between neighbours: {d_mass:.4f} in mass, {d_r:.4f} in r")
    for level, tag in (
        (NEFF_OBS + NEFF_OBS_ERR, "+1s"),
        (NEFF_OBS, "obs"),
        (NEFF_OBS - NEFF_OBS_ERR, "-1s"),
    ):
        if not z.min() < level < z.max():
            print(f"  N_eff = {level:.2f} ({tag:>3s}) is off the surface, no crossing")
            continue
        cols = crossings(ms, rs, z, level)
        shown = [cols[k] for k in sorted({0, len(cols) // 2, len(cols) - 1})]
        print(
            f"  N_eff = {level:.2f} ({tag:>3s}) at m_phi = "
            + ", ".join(f"{m:6.2f} (r={r:.4g})" for r, m in shown)
        )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
