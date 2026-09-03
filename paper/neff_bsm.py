"""N_eff over the (m_phi, r) plane of scenario iia of arXiv:2603.22391 -- which part of the model's
parameter space actually lands on the measured N_eff.

phi (g=2) and the kinetically mixed dark photon A' (g=3, m_A' = r m_phi) sit in the electromagnetic
bath and dump their entropy into it; the later the dump lands relative to neutrino decoupling, the
more of it the photons keep and the further N_eff falls below 3. The colour runs orange -> green ->
blue about ACT+SPT+Planck's N_eff = 2.81 +- 0.12, the green strip -- placed in N_eff, not in
colormap units -- being the 1 sigma band the model has to live in. It is a near-vertical wall in
m_phi: r tilts it by about 0.5 MeV over the whole viable band, so m_phi carries the constraint. The
scale is FIXED at 1.5 ... 3.044 rather than read off the surface, the ceiling being beans' own
spectral SM N_eff, which is where the scenario has to end up once phi and A' decouple before the
neutrinos do.

The fill is `shading="nearest"`, one flat cell per marched point: every colour on the page is a
number some run reported, and the visible cell edges are the eval grid saying how coarse it is. Only
the amortized (m_phi, r) marches are drawn; the fixed-r ensemble -- one march per r, amortized over
m_phi alone -- is the independent check, and its crossings are REPORTED rather than plotted, since
their gap to the surface's own crossing is the amortization systematic. A second page shares that
grid and colours it by the seed spread instead of the mean, which costs one full plane march per
seed: a single march's own Picard/MC noise says nothing about run-to-run scatter.

Reads every `neff_evolution`-format npz in --npz-dir (see experiments/neff/export.py) and writes
neff_bsm.pdf. The shipped drop is `paper/neff_iia/`; see its README and ../REPRODUCE.md.
Run: venv/bin/python paper/neff_bsm.py --prior 0,0
"""

import argparse
import glob
import json
import os

import matplotlib
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.ticker import FixedFormatter, FixedLocator

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ACT+SPT+Planck 2025, the measurement this whole scenario is aimed at
NEFF_OBS, NEFF_OBS_ERR = 2.81, 0.12
# beans' own spectral Standard Model answer at qed_order=3 (3.043789), the ceiling of the whole
# scenario: the surface must approach it from BELOW as m_phi grows and the species decouple early.
NEFF_SM = 3.044
# FIXED rather than read off the surface, which is what makes two runs comparable by eye. Points past
# the ceiling take the top colour -- 7 of 13736 on the shipped surface, all the artefact `clip_mass`
# documents.
CB_RANGE = (1.5, NEFF_SM)
MARK_MAX = 200  # eval points past which marking each one is a grey wash, not information
# Where the amortized surface is anchored by the per-point chords; the floor is the prior's own
# lowest anchor, not a failure boundary -- see `clip_mass`.
MASS_LIMIT = (1.08874973, 20.0)
R_AXIS_MIN = 2.0  # the round 2.0, not the grid's first row (2.01): the ladder is read against r = 2

# The palette, in N_eff units rather than colormap units -- see `_traffic`: ORANGE below the measured
# band, green on it, BLUE above. The extremes are equilibrium.py's own pair at pastel saturation, so
# the two figures read as one set. Lightness does the structural work, not hue: both flanks PALE as
# they approach the band and the band stays the most present colour, so it reads as a stripe in
# greyscale and under colour-vision deficiency too.
COLD_FLOOR = "#B87F52"  # the bottom of the surface: nowhere near the measurement
COLD = "#E9A867"  # equilibrium.py's orange, softened
COLD_NEAR = "#F4CDA6"  # approaching the band from below, paling as it goes
COLD_EDGE = "#FAE4CD"
# The 1 sigma strip, ramped across its own width: palest at the edges, strongest on the measured
# value, so it reads as ONE ridge centred on the measurement rather than two rails around a light
# middle. The dot-dashed rules pin the edges the ramp softens.
BAND_EDGE, BAND_CORE = "#B2DDC5", "#3D996B"
HOT_EDGE = "#CBDFF0"  # pale, so the band stays the most present colour between its two flanks
HOT = "#6D9EC6"  # equilibrium.py's blue, softened
# Width in N_eff of each colour edge of the band, CENTRED on the 1 sigma value: a ramp reads as a
# boundary at its middle, so a one-sided one would put the green half its width outside the rule it
# marks. Keep it above one mass cell of the eval grid so the edge does not alias.
EDGE_SOFT = 0.015
# Round levels, drawn dashed on the plane and ticked on the bar off the same number, so a rule and
# its label cannot drift apart -- except where one crowds a named value (CB_MIN_GAP).
CB_TICK = 0.5
CB_MIN_GAP = 0.12

# Page 2: the seed-spread check, dashed at each decade and dropped off the drawn levels (not just
# unlabelled) where the surface's own std never reaches them.
STD_LEVELS = (1e-4, 2e-4, 5e-4, 1e-3, 1e-2)


def _std_label(lv):
    """1e-4 -> "$10^{-4}$"; 2e-4 -> "$2\\times10^{-4}$". `round` on the exponent, not `int`, since
    e.g. log10(2e-4) = -3.69897 needs floor-like rounding down to -4 to leave mantissa 2, not 0.2."""
    exponent = int(np.floor(np.log10(lv) + 1e-9))
    mantissa = round(lv / 10**exponent)
    if mantissa == 1:
        return f"$10^{{{exponent}}}$"
    return f"${mantissa}\\times10^{{{exponent}}}$"


XLABEL = r"$m_\phi$ [MeV]"
YLABEL = r"$r = m_{A'}/m_\phi$"

# Set in ONE ROW with neff_evolution.pdf's two pages, so it takes that file's contract verbatim:
# same FONTSIZE, same figure HEIGHT, same top/bottom gutter in inches, same y-label offset. Only the
# width differs -- this page is a 2-D plane, and squeezing it to the neighbours' 1.48 in axes would
# cost cells, not white space. bbox_inches="tight" is banned here, see paper/README.md.
FONTSIZE = 15
BLOCK_W = 4.07  # axes + colorbar
# Measured, and its own rather than the neighbours': the gutters are set by the labels that land in
# them. The right one is NOT optional -- BLOCK_W ends at the colorbar axes, and its tick labels and
# axis label hang 0.32 in past that.
GUTTER = (0.65, 0.33)  # (left, right) in inches
AXES_H = 2.94  # neff_evolution.py's, verbatim -- this is the shared-height half of the contract
PAD_V = (0.19, 0.68)  # (top, bottom) in inches -- type gutters, independent of AXES_H
YLABEL_IN = 0.42  # y-label BASELINE, inches left of the axes (it extends 0.23 in further left)


def _page(gutter):
    """(PAGE, MARGINS) for a horizontal gutter pair, in inches. PAD_V and the axes height are fixed,
    so every page this builds is the same rectangle vertically -- only the side gutters move."""
    page = (gutter[0] + BLOCK_W + gutter[1], PAD_V[0] + AXES_H + PAD_V[1])
    return page, dict(
        left=gutter[0] / page[0],
        right=1.0 - gutter[1] / page[0],
        top=1.0 - PAD_V[0] / page[1],
        bottom=PAD_V[1] / page[1],
    )


PAGE, MARGINS = _page(GUTTER)
# Page 2 is a diagnostic surface, NOT part of the one-row group, and its colorbar carries
# 6\times10^{-4}-style labels rather than page 1's "2.81" -- 0.36 in wider. It gets its own right
# gutter instead of padding page 1 out to fit labels page 1 does not have.
PAGE_STD, MARGINS_STD = _page((GUTTER[0], 0.69))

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
        "legend.fontsize": FONTSIZE - 2,
        "savefig.dpi": 300,
        "lines.markeredgewidth": 0.8,
        "xtick.major.size": 4,
        "ytick.major.size": 4,
    }
)


def _traffic(vmin, vmax):
    """Orange below the measurement, green ON it, blue above -- nodes placed in N_eff and only then
    converted to colormap units, so the plateau lands on 2.81 +- 0.12 whatever the surface spans and
    the norm can stay LINEAR (a TwoSlopeNorm would buy a bar where equal distance is not equal
    N_eff). Both hue changes are ramps of width EDGE_SOFT straddling the 1 sigma value."""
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


# --- reading the runs -----------------------------------------------------------------------------


def load(npz_dir, prior=None):
    """Group the full-window BSM marches by how they cover the plane: `fixed` holds one (m_phi, r,
    N_eff) triple per eval point of an r-fixed mass-amortized march, `plane` the same from a march
    amortized over both. Seeds are averaged within a group; nothing is averaged ACROSS groups.

    `prior` = "<mass_support>,<r_support>" keeps only marches drawn from that condition prior. Two
    marches can report the same (m_phi, r) points off DIFFERENT priors, and averaging those averages
    two estimators rather than two seeds, so a directory holding more than one is a hard error until
    this says which. Every current run tags `0,0` (continuous on both axes)."""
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
            continue  # short-window and per-point runs do not cover the plane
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
    """(points, dropped) -- pool only the marches that scanned the SAME eval grid.

    An amortized march reports on whatever grid it was asked for, so a coarse arm and a fine one off
    the same prior are two pictures of the plane, not two seeds of one -- averaging them would
    speckle the fine surface with the coarse arm's error where the two happen to share points. The
    finest grid wins and the coarser arms are dropped, by name, out loud."""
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
    """(m_phi, r) -> N_eff on the rectangular eval grid, seed-averaged, plus the seed spread."""
    ms = sorted({m for m, _ in points})
    rs = sorted({r for _, r in points})
    assert len(points) == len(ms) * len(rs), f"grid is not rectangular: {len(points)} points"
    z = np.array([[np.mean(points[(m, r)]) for r in rs] for m in ms])
    spread = max(np.ptp(v) for v in points.values())
    return np.array(ms), np.array(rs), z, spread


def std_surface(points):
    """(m_phi, r) -> the seed spread (sample std, ddof=1) on the same rectangular eval grid
    `as_surface` builds the mean on -- same `points` in, so page 2 shares page 1's grid and its
    `clip_mass` by construction. Undefined with fewer than 2 seeds per point; the assert catches a
    directory that mixes seed counts across the grid rather than silently drawing a partial page."""
    ms = sorted({m for m, r in points})
    rs = sorted({r for m, r in points})
    assert len(points) == len(ms) * len(rs), f"grid is not rectangular: {len(points)} points"
    counts = {len(v) for v in points.values()}
    assert len(counts) == 1 and next(iter(counts)) >= 2, f"seed count not uniform >=2: {counts}"
    std = np.array([[np.std(points[(m, r)], ddof=1) for r in rs] for m in ms])
    return np.array(ms), np.array(rs), std


def clip_mass(points, limit=MASS_LIMIT):
    """Drop the eval points outside `limit`: the surface is drawn only where a per-point chord
    validates it. The ends are not symmetric. The CEILING is a real failure -- above ~20 MeV the
    r-dependence must die, since both species then decouple long before the neutrinos, and instead
    the surface keeps a +0.003 .. +0.007 r-slope sitting +0.005 above the chord's r-mean in every
    seed. The FLOOR is just the prior's lowest anchored mass: the read-out reaches further, but
    nothing measures the surface there, and the figure does not draw what it cannot grade.
    """
    lo, hi = limit
    kept = {
        k: v for k, v in points.items() if (lo is None or k[0] >= lo) and (hi is None or k[0] <= hi)
    }
    assert kept, f"the mass limit {limit} keeps no eval point"
    return kept, len(points) - len(kept)


def resolution(ms, rs, z):
    """The largest N_eff step between neighbouring eval points, one number per axis -- the size of
    the banding the flat fill shows, in the units the figure is read in. Also what says which axis
    the banding comes from: the mass step runs an order over the r step, which is why the cells read
    as vertical stripes and the horizontal edges are nearly invisible."""
    return float(np.abs(np.diff(z, axis=0)).max()), float(np.abs(np.diff(z, axis=1)).max())


def crossings(ms, rs, z, level):
    """The m_phi where each r column crosses `level`, by interpolation in log-mass."""
    out = []
    for j, r in enumerate(rs):
        col = z[:, j]
        i = int(np.argmin(np.abs(col - level)))
        i = min(max(i - (col[i] > level), 0), len(col) - 2)
        t = (level - col[i]) / (col[i + 1] - col[i])
        out.append((r, 10 ** (np.log10(ms[i]) + t * (np.log10(ms[i + 1]) - np.log10(ms[i])))))
    return out


# --- the figure -----------------------------------------------------------------------------------


def pick_surface(fixed, plane):
    """(surface, overlay, names) -- the denser group draws the plane, the other one checks it.

    A march amortized over both axes evaluates wherever it is asked to, so once it is scanned finely
    enough it IS the picture and the r-fixed arms become the independent check. Only the surface is
    DRAWN; the overlay's crossings are read in the printed summary."""
    named = ((plane, "amortized plane"), (fixed, "fixed-r arms"))
    for i, (group, name) in enumerate(named):
        if group and len({r for _, r in group}) >= 2:
            other, other_name = named[1 - i]
            return group, other, (name, other_name)
    raise AssertionError("no group spans more than one r value")


def round_levels(vmin, vmax):
    """The CB_TICK multiples strictly inside (vmin, vmax) -- the dashed rules, and the bar's round
    ticks. Off the data they are dropped rather than passed to `contour`, which warns and draws
    nothing, so a level the plane never reaches would read as one it reaches everywhere."""
    first = np.ceil(vmin / CB_TICK + 1e-9) * CB_TICK
    return [float(v) for v in np.arange(first, vmax, CB_TICK) if vmin < v < vmax]


def cb_ticks(lo, hi):
    """(values, labels) for the colorbar: its floor, the measurement, and the round levels that do
    not crowd them. The SM ceiling ends the bar but carries no label -- 3.044 and the round 3.0 would
    be two unreadable ticks, and the round one is the one a reader can walk to a dashed rule."""
    named = [lo, NEFF_OBS]
    rounds = [v for v in round_levels(lo, hi) if all(abs(v - s) > CB_MIN_GAP for s in named)]
    values = sorted([*named, *rounds])
    return values, [f"{v:g}" if v in named else f"{v:.1f}" for v in values]


def rules(ax, ms, rs, z):
    """Every level the figure names, in three styles: dashed on the round half-units, dot-dashed on
    the 1 sigma edges, solid on the measured value. The plateau says which region is allowed; these
    say where its edges are to the pixel, since the plateau's own edge is soft over EDGE_SOFT."""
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
    """Put the y-label YLABEL_IN inches left of the axes. Must run AFTER subplots_adjust: the
    colorbar takes an unspecified slice of the block, so the axes width is not known before then,
    and a fixed axes fraction would land this figure's label off the neighbours' line."""
    width_in = ax.get_position().width * fig.get_size_inches()[0]
    ax.get_yaxis().set_label_coords(-YLABEL_IN / width_in, 0.5)


def axes_style(ax, ms, rs):
    """The axis dressing page 1 and page 2 share verbatim, so both read off the same x and y --
    log mass, r from R_AXIS_MIN, same ticks and label position."""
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
    vmin, vmax = CB_RANGE  # fixed, not read off the surface -- see CB_RANGE
    norm = Normalize(vmin=vmin, vmax=vmax)
    # one flat cell per evaluated point: every colour on the page is a number a run reported, and the
    # cell edges ARE the eval grid. A gouraud fill would hide those edges by interpolating between
    # points, which is a claim about the surface that no march made -- see `resolution`.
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

    # only worth drawing while they are countable: past that a dot per point is a grey wash, and the
    # cell edges already show where the points are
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
    # linear in N_eff (see `_traffic`), so round ticks are honest ones; and every rule the plane
    # carries, in the same style, so the bar reads as the page's key -- see `cb_ticks`.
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
    """Page 2: the same plane, coloured by the seed spread instead of the mean. White -> red,
    log-scaled and ranged off the DATA (std has no SM ceiling to fix it against), so the darkest red
    is always the worst point some run actually reported."""
    ms, rs, std = std_surface(surface)

    fig, ax = plt.subplots(figsize=PAGE_STD)
    vmin, vmax = std.min(), std.max()
    norm = LogNorm(vmin=vmin, vmax=vmax)
    mesh = ax.pcolormesh(
        ms, rs, std.T, cmap="Reds", norm=norm, shading="nearest", rasterized=True, zorder=0
    )
    # same dashed style as page 1's round levels; dropped off the data the same way -- see STD_LEVELS
    levels = [lv for lv in STD_LEVELS if vmin < lv < vmax]
    if levels:
        ax.contour(
            ms, rs, std.T, levels=levels, colors="k", linewidths=0.8, linestyles="--", zorder=2
        )

    cb = fig.colorbar(mesh, ax=ax, pad=0.02)
    cb.set_label(r"$\sigma_\mathrm{N_\mathrm{eff}}$")
    if levels:
        # STD_LEVELS mixes exact decades (1e-4, 1e-3, 1e-2) with 2x/5x steps (2e-4, 5e-4); the
        # mantissa is always a round 1/2/5 by construction, so this never needs to show a decimal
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
    p.add_argument("--npz-dir", default=os.path.join(os.path.dirname(__file__), "neff_iia"))
    p.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "neff_bsm.pdf"))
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
        raise SystemExit(f"no full-window BSM npz in {args.npz_dir}: see paper/neff_iia/README.md")
    surface, overlay, (surface_name, overlay_name) = pick_surface(fixed, plane)
    surface, dropped = clip_mass(surface, args.mass_limit)
    if dropped:
        lo, hi = args.mass_limit
        print(
            f"clipped to m_phi in [{lo}, {hi}] MeV: {dropped} eval points dropped (see clip_mass)"
        )
    with PdfPages(args.out) as pdf:
        ms, rs, z, spread = draw(surface, pdf)
        # page 2 needs a seed per surface point, uniformly -- a single-seed drop (or one where
        # `on_one_grid` kept a mix, which it should never do) skips it rather than crashing on the
        # std_surface assert.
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
    # the banding on the page, as numbers: raise evaluation.num_masses / num_r to shrink it. The
    # eval grid is a read-out knob, decoupled from the flux strata and the pretrain gate.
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
        # the amortization systematic; nothing on the page carries it, so it is printed here
        om, orr, oz, _ = as_surface(overlay)
        here = dict(crossings(ms, rs, z, NEFF_OBS))
        print(f"{overlay_name} at N_eff = {NEFF_OBS}, against the drawn surface at the same r:")
        for r, m in crossings(om, orr, oz, NEFF_OBS):
            near = min(here, key=lambda k: abs(k - r))
            print(
                f"  r={r:<7.4g} m_phi = {m:6.2f} vs {here[near]:6.2f} at r={near:<7.4g}"
                f"  -> {m - here[near]:+.2f} MeV amortization gap"
            )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
