"""N_eff over the (m_phi, r) plane of BSM scenario iia; reads neff_bsm/, writes neff_bsm.pdf.

Run: venv/bin/python paper/neff_bsm.py --prior 0,0"""

import argparse
import glob
import json
import os

import matplotlib
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.ticker import FixedFormatter, FixedLocator
from style import page, use_house_style

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

NEFF_OBS, NEFF_OBS_ERR = 2.81, 0.12
NEFF_SM = 3.044
CB_RANGE = (1.5, NEFF_SM)
MARK_MAX = 200
MASS_LIMIT = (1.08874973, 20.0)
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

STD_LEVELS = (1e-4, 2e-4, 5e-4, 1e-3, 1e-2)


def _std_label(lv):
    """Format a std level as LaTeX scientific notation, e.g. 2e-4 -> "$2\\times10^{-4}$"."""
    exponent = int(np.floor(np.log10(lv) + 1e-9))
    mantissa = round(lv / 10**exponent)
    if mantissa == 1:
        return f"$10^{{{exponent}}}$"
    return f"${mantissa}\\times10^{{{exponent}}}$"


XLABEL = r"$m_\phi$ [MeV]"
YLABEL = r"$r = m_{A'}/m_\phi$"

# set in one row with neff_evolution.py, so the shared page geometry comes from style.py
# bbox_inches="tight" is banned here
FONTSIZE = 15
BLOCK_W = 4.07
GUTTER = (0.65, 0.33)  # right gutter is required: colorbar labels extend past BLOCK_W
YLABEL_IN = 0.42


PAGE, MARGINS = page(BLOCK_W, GUTTER)
PAGE_STD, MARGINS_STD = page(BLOCK_W, (GUTTER[0], 0.69))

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


def load(npz_dir, prior=None):
    """Load full-window BSM marches for `prior`, grouped into fixed-r and amortized-plane points."""
    fixed, plane = [], []
    seen = set()
    for f in sorted(glob.glob(os.path.join(npz_dir, "*.npz"))):
        if os.path.getsize(f) == 0:
            continue
        d = np.load(f, allow_pickle=True)
        m = json.loads(str(d["meta"]))
        if not m.get("bsm_enabled") or m.get("neutrino_fd") or m["march_incomplete"]:
            continue
        if m["logx_max"] < 4.0 or "neff_by_mass" not in d.files or len(d["neff_by_mass"]) == 0:
            continue
        tag = f"{m.get('bsm_mass_support', 0)},{m.get('bsm_r_support', 0)}"
        if prior is not None and tag != prior:
            continue
        seen.add(tag)
        masses, neff = d["m_phi"], d["neff_by_mass"]
        if m.get("bsm_r_bounds"):
            rs, into = d["r_by_point"], plane
        else:
            rs, into = np.full_like(masses, m["bsm_r"]), fixed
        into.append((os.path.basename(f), list(zip(masses, rs, neff, strict=True))))
    assert len(seen) <= 1, f"{sorted(seen)} are different priors, not seeds -- pass --prior"
    return on_one_grid(fixed), on_one_grid(plane)


def on_one_grid(runs):
    """Pool marches that share the finest eval grid; return the points and the dropped names."""
    if not runs:
        return {}, []
    size = {
        name: len({m for m, _, _ in rows}) * len({r for _, r, _ in rows}) for name, rows in runs
    }
    best = max(size.values())
    points = {}
    for name, rows in runs:
        if size[name] < best:
            continue
        for a, b, c in rows:
            points.setdefault((round(float(a), 6), round(float(b), 6)), []).append(float(c))
    return points, [f"{n} ({size[n]} pts)" for n, _ in runs if size[n] < best]


def as_surface(points):
    """Build the (m_phi, r) -> N_eff surface (seed-averaged) and its worst seed spread."""
    ms = sorted({m for m, _ in points})
    rs = sorted({r for _, r in points})
    assert len(points) == len(ms) * len(rs), f"grid is not rectangular: {len(points)} points"
    z = np.array([[np.mean(points[(m, r)]) for r in rs] for m in ms])
    spread = max(np.ptp(v) for v in points.values())
    return np.array(ms), np.array(rs), z, spread


def std_surface(points):
    """Build the (m_phi, r) -> seed-spread (std) surface on the same grid as `as_surface`."""
    ms = sorted({m for m, r in points})
    rs = sorted({r for m, r in points})
    assert len(points) == len(ms) * len(rs), f"grid is not rectangular: {len(points)} points"
    counts = {len(v) for v in points.values()}
    assert len(counts) == 1 and next(iter(counts)) >= 2, f"seed count not uniform >=2: {counts}"
    std = np.array([[np.std(points[(m, r)], ddof=1) for r in rs] for m in ms])
    return np.array(ms), np.array(rs), std


def clip_mass(points, limit=MASS_LIMIT):
    """Drop eval points with m_phi outside `limit` (the two ends are not symmetric)."""
    lo, hi = limit
    kept = {
        k: v for k, v in points.items() if (lo is None or k[0] >= lo) and (hi is None or k[0] <= hi)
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


def pick_surface(fixed, plane):
    """Pick the group spanning more than one r value as the surface; the other is the overlay."""
    named = ((plane, "amortized plane"), (fixed, "fixed-r arms"))
    for i, (group, name) in enumerate(named):
        if group and len({r for _, r in group}) >= 2:
            other, other_name = named[1 - i]
            return group, other, (name, other_name)
    raise AssertionError("no group spans more than one r value")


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
    """Axis styling shared by page 1 and page 2: log mass, r from R_AXIS_MIN, shared ticks."""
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
    ms, rs, z, spread = as_surface(surface)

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
    return ms, rs, z, spread


def draw_std(surface, pdf):
    """Page 2: colour the same plane by seed spread (std) instead of the mean, log-scaled."""
    ms, rs, std = std_surface(surface)

    fig, ax = plt.subplots(figsize=PAGE_STD)
    vmin, vmax = std.min(), std.max()
    norm = LogNorm(vmin=vmin, vmax=vmax)
    mesh = ax.pcolormesh(
        ms, rs, std.T, cmap="Reds", norm=norm, shading="nearest", rasterized=True, zorder=0
    )
    levels = [lv for lv in STD_LEVELS if vmin < lv < vmax]
    if levels:
        ax.contour(
            ms, rs, std.T, levels=levels, colors="k", linewidths=0.8, linestyles="--", zorder=2
        )

    cb = fig.colorbar(mesh, ax=ax, pad=0.02)
    cb.set_label(r"$\sigma_\mathrm{N_\mathrm{eff}}$")
    if levels:
        cb.ax.yaxis.set_major_locator(FixedLocator(levels))
        cb.ax.yaxis.set_major_formatter(FixedFormatter([_std_label(lv) for lv in levels]))
        for lv in levels:
            cb.ax.axhline(lv, color="k", lw=0.8, ls="--")

    axes_style(ax, ms, rs)
    fig.subplots_adjust(**MARGINS_STD)
    place_ylabel(fig, ax)
    pdf.savefig(fig)
    plt.close(fig)
    return ms, rs, std, levels


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--npz-dir", default=os.path.join(HERE, "neff_bsm"))
    p.add_argument("--out-dir", default=HERE)
    p.add_argument(
        "--prior",
        default=None,
        help="'<mass_support>,<r_support>' -- keep only marches drawn from that condition prior",
    )
    p.add_argument(
        "--mass-limit",
        type=float,
        nargs=2,
        default=MASS_LIMIT,
        metavar=("LO", "HI"),
        help="m_phi [MeV] the surface is drawn over; outside it the amortization fails (clip_mass)",
    )
    args = p.parse_args()

    (fixed, fixed_cut), (plane, plane_cut) = load(args.npz_dir, args.prior)
    for name in fixed_cut + plane_cut:
        print(
            f"dropped {name}: a coarser grid than the finest march of its group, not a seed of it"
        )
    if not (fixed or plane):
        raise SystemExit(f"no full-window BSM npz in {args.npz_dir}: see ../REPRODUCE.md")
    surface, overlay, (surface_name, overlay_name) = pick_surface(fixed, plane)
    surface, dropped = clip_mass(surface, args.mass_limit)
    if dropped:
        lo, hi = args.mass_limit
        print(
            f"clipped to m_phi in [{lo}, {hi}] MeV: {dropped} eval points dropped (see clip_mass)"
        )
    path = os.path.join(args.out_dir, "neff_bsm.pdf")
    with PdfPages(path) as pdf:
        ms, rs, z, spread = draw(surface, pdf)
        # skip page 2 rather than crash std_surface's assert when seeds aren't uniform
        n_seeds = {len(v) for v in surface.values()}
        if len(n_seeds) == 1 and next(iter(n_seeds)) >= 2:
            _, _, std, std_levels = draw_std(surface, pdf)
            print(
                f"page 2: {next(iter(n_seeds))} seeds, std(N_eff) in "
                f"[{std.min():.2e}, {std.max():.2e}]"
            )
            off = [lv for lv in STD_LEVELS if lv not in std_levels]
            if off:
                print(f"  off the std surface, no contour: {[f'{v:g}' for v in off]}")
        else:
            print(
                f"page 2 skipped: seed count over the grid is {sorted(n_seeds)}, need a uniform >=2"
            )

    print(f"{len(fixed)} fixed-r eval points, {len(plane)} amortized-plane points")
    print(f"surface = {surface_name} (drawn); {overlay_name} = the check below, not drawn")
    d_mass, d_r = resolution(ms, rs, z)
    print(f"eval grid: {len(ms)} masses x {len(rs)} r values")
    print(f"largest N_eff step between neighbours: {d_mass:.4f} in mass, {d_r:.4f} in r")
    print(f"worst seed spread among repeated points: {spread:.4f}")
    for level, tag in (
        (NEFF_OBS + NEFF_OBS_ERR, "+1s"),
        (NEFF_OBS, "obs"),
        (NEFF_OBS - NEFF_OBS_ERR, "-1s"),
    ):
        if not z.min() < level < z.max():
            print(f"  N_eff = {level:.2f} ({tag:>3s}) is off the surface, no crossing")
            continue
        cols = crossings(ms, rs, z, level)
        print(
            f"  N_eff = {level:.2f} ({tag:>3s}) at m_phi = "
            + ", ".join(f"{m:6.2f} (r={r})" for r, m in cols)
        )
    if overlay:
        om, orr, oz, _ = as_surface(overlay)
        here = dict(crossings(ms, rs, z, NEFF_OBS))
        print(f"{overlay_name} at N_eff = {NEFF_OBS}, against the drawn surface at the same r:")
        for r, m in crossings(om, orr, oz, NEFF_OBS):
            near = min(here, key=lambda k: abs(k - r))
            print(
                f"  r={r:<7.4g} m_phi = {m:6.2f} vs {here[near]:6.2f} at r={near:<7.4g}"
                f"  -> {m - here[near]:+.2f} MeV amortization gap"
            )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
