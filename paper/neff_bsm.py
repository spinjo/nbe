"""N_eff over the (m_phi, r) plane of scenario iia of arXiv:2603.22391 -- which part of the model's
parameter space actually lands on the measured N_eff.

The BSM figure of the paper, and now the only one: the 1-D cut at fixed r (neff_iia_mass.py) was
deleted 2026-08-16, last in 668fa26, and it -- not this -- is what read the per-point band, the
FD-ansatz arms and the instantaneous-decoupling reference. This script skips all three by design.

phi (g=2) and the kinetically mixed dark photon A' (g=3, m_A' = r m_phi) sit in the electromagnetic
bath and dump their entropy into it; the later the dump lands relative to neutrino decoupling, the
more of it the photons keep and the further N_eff falls below 3. Raising r makes the A' heavier, so IT
decouples earlier and dumps a larger share after the neutrinos are gone -- N_eff rises slightly with
r at fixed m_phi, and the N_eff = 2.81 crossing walks DOWN in mass.

The colour runs orange -> green -> blue about ACT+SPT+Planck's N_eff = 2.81 +- 0.12 -- equilibrium.py's
two hues at the extremes, at pastel saturation, so the two figures read as one set. Orange is a plasma
the measurement rules out as too cold in neutrinos, blue one it rules out as too hot, and the green strip
-- placed in N_eff, not in colormap units, so it lands on the measurement whatever the surface spans
-- is the 1 sigma band the model has to live in. It is a near-vertical wall in m_phi: r tilts it by
about 0.5 MeV over the whole viable band 2 < r <= 2.7, i.e. r is a weak parameter and m_phi carries
the constraint. The rules on top say the same thing again, in three styles: SOLID at the measured
value, DOT-DASHED at its two 1 sigma edges, DASHED on the round half-units. All of them are repeated
on the bar, which is what replaces the legend the figure used to carry -- the page has no key and no
text of its own, and the caption names the levels.

The colour scale is FIXED at 1.5 ... 3.044 rather than read off the surface. The ceiling is beans'
own spectral Standard Model N_eff at qed_order=3 (scan36's Z_sm anchor, 3.043700), which is where
this scenario has to end up once m_phi is large enough that phi and A' decouple before the neutrinos
do -- so the top of the bar is a physical statement, not a rendering artefact of this particular run.
Note it is NOT the 3.0 the round rule marks, and not the momentum-averaged ~3.018 the literature's
one-T_nu treatment gives: the ~0.9% between them is the post-decoupling neutrino heating a spectral
march keeps and an instantaneous-decoupling idealization drops.

The fill is `shading="nearest"`: one flat cell per marched point, no interpolation. Every colour on
the page is then a number some run actually reported, and the visible cell edges are the eval grid
saying how coarse it is. A smooth fill would read better and would be inventing the values between
points, so the banding stays and the printed summary quotes what it is worth -- the eval grid and the
largest N_eff step between neighbouring points on it. The contours are the one place interpolation
does enter: a level crossing is located BETWEEN two columns, which is why a rule can sit a fraction
of a cell off the colour edge it belongs to.

Only one group is drawn. A march conditioned on m_phi AND r reaches the whole plane in one run and is
evaluated at as many points as it is asked for; the FIXED-r ensemble -- one march per r, each
amortized over m_phi only -- is the independent check, and its crossings of the observed value are
REPORTED rather than plotted. Their gap to the surface's own crossing is the amortization systematic,
and it is the number this figure has to be honest about, so the summary prints it point by point.

Reads every neff_evolution-format npz in --npz-dir (see experiments/neff/export.py) and writes
neff_bsm.pdf. Produce them with `sbatch scan33.sh`.
Run: venv/bin/python paper/neff_bsm.py --npz-dir runs/scan33/npz --prior 9,0
"""

import argparse
import glob
import json
import os

import matplotlib
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import FixedFormatter, FixedLocator

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ACT+SPT+Planck 2025, the measurement this whole scenario is aimed at
NEFF_OBS, NEFF_OBS_ERR = 2.81, 0.12
# beans' own spectral Standard Model answer at qed_order=3, quoted to the digits the scale shows:
# scan36's Z_sm anchor reads 3.043700 (5e-5). The BSM surface must approach this from BELOW as m_phi
# grows and the species decouple early -- it is the ceiling of the whole scenario, which is why the
# colour scale ends there rather than at whatever the data happens to reach.
NEFF_SM = 3.044
# The colour scale, FIXED rather than read off the surface: a round floor and that ceiling. Fixing it
# is what makes two runs comparable by eye -- a data-driven range silently rescales when the surface
# moves. Points past the ceiling take the top colour; on the shipped surface that is 7 of 13736, by
# at most 0.0018, and every one of them is the high-mass r artefact `clip_mass` documents.
CB_RANGE = (1.5, NEFF_SM)
MARK_MAX = 200  # eval points past which marking each one is a grey wash, not information
# Where the amortized surface stops being defensible, measured against the per-point Run C arms
# (scan23 wave B, scan36 WAVE T) and against scripts/neff_iia_reference.py -- see `clip_mass`.
MASS_LIMIT = (2.0, 20.0)
# The r axis starts on the round 2.0 rather than on the grid's first row (2.01): the ladder is read
# against r = 2, so the axis names it, at the price of a hair of empty axis below the first cells.
R_AXIS_MIN = 2.0

# The palette, in N_eff units rather than colormap units -- see `_traffic`: ORANGE below the measured
# band, green on it, BLUE above. The two extremes are equilibrium.py's own pair (#E8820C / #0B4F8A
# with its darker and lighter tones), so the two figures read as one set; everything is carried at
# pastel saturation, since the page is a smooth surface rather than a handful of lines and a
# fully-saturated field fights the rules drawn over it.
#
# Lightness still does the structural work, not hue: both flanks PALE as they approach the band and
# the band itself stays the most present colour on the page, so it reads as a stripe in greyscale and
# under colour-vision deficiency, not only in colour.
COLD_FLOOR = "#B87F52"  # the bottom of the surface: nowhere near the measurement
COLD = "#E9A867"  # equilibrium.py's orange, softened
COLD_NEAR = "#F4CDA6"  # approaching the band from below, paling as it goes
COLD_EDGE = "#FAE4CD"
BAND_EDGE, BAND_CORE = "#B2DDC5", "#3D996B"  # the 1 sigma strip, ramped across its own width:
# palest at the two 1 sigma edges and STRONGEST at the measured value itself, so the band carries the
# same three levels the rules do and the solid rule sits on the deepest green by construction. That
# way round it also reads as ONE ridge centred on the measurement in greyscale, rather than as two
# rails around a light middle; the price is a softer boundary against the flanks, which the
# dot-dashed rules pin exactly in any case
HOT_EDGE = "#CBDFF0"  # pale, so the band stays the most present colour between its two flanks
HOT = "#6D9EC6"  # equilibrium.py's blue, softened
# Width in N_eff of each colour edge of the band, CENTRED on the 1 sigma value rather than run
# outward from it. That centring is the whole point: a ramp reads as a boundary at its middle, so a
# one-sided ramp puts the green further out than the rule it is supposed to mark -- half its width on
# each side, which at the old 0.06 was a visible quarter of the band on the orange flank. Centred, the
# colour changes exactly where the dot-dashed rule is. Keep it above one mass cell of the eval grid
# so the edge does not alias; below that, a hard step is what the fill would draw anyway.
EDGE_SOFT = 0.015
# Round levels, drawn dashed on the plane and ticked on the bar off the same number -- so a rule and
# its label cannot drift apart. Half a unit of N_eff is as fine as this axis is worth labelling.
CB_TICK = 0.5
# ... except where a round level crowds one of the bar's named values (none does on the shipped
# scale; the guard stays for the day the measurement moves onto one).
CB_MIN_GAP = 0.12

XLABEL = r"$m_\phi$ [MeV]"
YLABEL = r"$r = m_{A'}/m_\phi$"
YLABEL_X = -0.17  # neff_evolution.py's, so the two figures' y-labels sit on the same line

# This figure is set beside neff_evolution.pdf, so it takes that page VERBATIM. The width is what
# makes the type match: two figures included at the same \includegraphics width are scaled by
# page-width, so the old 5.9 rendered every label at 5.5/5.9 = 93% of its neighbour's. Same width,
# same aspect, same margins => the two axes boxes line up top and bottom and the type is identical.
FONTSIZE = 15
PAGE = (5.5, 4.55)
# left/top/bottom are neff_evolution.py's. Only `right` differs, and only because that figure has no
# colorbar: 0.98 there, here enough for the bar, its tick labels and its axis label.
# bbox_inches="tight" is banned here, see paper/README.md.
MARGINS = dict(left=0.185, right=0.925, top=0.96, bottom=0.15)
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
    """Orange below the measurement, green ON it, blue above -- with the colour nodes placed in N_eff
    and only then converted to colormap units, so the green plateau lands exactly on 2.81 +- 0.12
    whatever the surface spans. That is what lets the norm stay LINEAR: a TwoSlopeNorm would put the
    measured value at the centre of the bar instead, and the price is a colorbar whose axis is
    piecewise linear, i.e. one where equal distance is not equal N_eff.

    The band is separated from both flanks by lightness as well as hue -- it is the most present
    colour between a pale peach and a pale blue -- so it survives greyscale and colour-vision
    deficiency as a stripe rather than as a hue.

    Both hue changes are ramps of width EDGE_SOFT STRADDLING the 1 sigma value, half in and half out.
    A ramp reads as an edge at its middle, so this is what puts orange/green and green/blue on 2.69
    and 2.93 themselves rather than a half-width outside them."""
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
    assert all(b > a for a, b in zip(stops, stops[1:], strict=False)), f"nodes out of order: {stops}"
    colors = [c for _, c in nodes]
    return LinearSegmentedColormap.from_list("neff", list(zip(stops, colors, strict=True)))


# --- reading the runs -----------------------------------------------------------------------------


def load(npz_dir, prior=None):
    """Group the full-window BSM marches by how they cover the plane: `fixed` holds one (m_phi, r,
    N_eff) triple per eval point of an r-fixed mass-amortized march, `plane` the same from a march
    amortized over both. Seeds are averaged within a group; nothing is averaged ACROSS groups.

    `prior` = "<mass_support>,<r_support>" keeps only marches drawn from that condition prior. Two
    marches can report the same (m_phi, r) points off DIFFERENT priors -- averaging those is
    averaging two estimators, not two seeds -- so a directory holding more than one prior is a hard
    error until this says which."""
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
    the same prior are two different pictures of the plane, not two seeds of one. Averaging them
    would stamp the coarse arm's error onto the handful of points the two share and leave the rest of
    the fine surface untouched -- a speckle that reads as structure. The finest grid wins and the
    coarser arms are dropped, by name, out loud."""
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


def clip_mass(points, limit=MASS_LIMIT):
    """Drop the eval points outside `limit`, where the amortized surface is known to be wrong.

    Both ends fail against the per-point Run C arms, and they fail in opposite directions, so this
    is not a bias that could be corrected away:

      * ABOVE ~20 MeV the r-dependence must DIE -- at large m_phi both phi and A' decouple long
        before the neutrinos, so r cannot reach N_eff. Per-point says +0.0001 between r = 2.01 and
        2.7 at 30 MeV and the analytic reference says +0.0000 from 13 MeV up; this surface still
        carries +0.048, which is what lifted its r = 2.7 corner to 3.073 -- above beans' own SM
        value (3.0437 at qed_order=3, scan36 Z_sm). Its r = 2.01 column also turns over, which a
        real curve cannot do.
      * BELOW ~1.5 MeV it droops UNDER the instantaneous-decoupling reference (1.331 against 1.355
        at 1 MeV), and a spectral march must sit ABOVE that idealization -- the gap is the
        post-decoupling neutrino heating the idealization drops. Per-point does: 1.378. The floor is
        set at 2 MeV rather than at the failure itself, where the plane reads 1.5805 against the
        per-point 1.5814 -- agreement to 1e-3, i.e. clear of the droop rather than on its edge.

    Between the limits it is good: the 2.81 crossing lands at 10.92 MeV against the per-point 10.71.
    The measurement band and both its 1 sigma edges sit well inside, which is what the figure is for.
    """
    lo, hi = limit
    kept = {k: v for k, v in points.items() if (lo is None or k[0] >= lo) and (hi is None or k[0] <= hi)}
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

    A march amortized over both axes evaluates at whatever (m_phi, r) it is asked for, so once it is
    scanned finely enough it IS the picture and the r-fixed arms become the independent check. Before
    that the r-fixed arms are all there is, and the amortized march is the check. Only a group with
    at least two r values can be a surface at all.

    `names` is (surface, overlay) in words, for the printed summary. Only the surface is DRAWN; the
    overlay never reaches the figure at all, and the summary is where its crossings are read."""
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
    not crowd them. The floor is named because it is chosen, not found. The Standard Model ceiling
    `hi` still ENDS the bar but carries no label of its own: 3.044 sits 0.044 over the round 3.0,
    which is two unreadable labels, and the round one is the one a reader can walk to the dashed
    rule -- the caption names the ceiling. The named values print at their own precision (`:g`, so
    2.81 keeps the digits that define it) and the round ones at one decimal, which is all they
    carry."""
    named = [lo, NEFF_OBS]
    rounds = [v for v in round_levels(lo, hi) if all(abs(v - s) > CB_MIN_GAP for s in named)]
    values = sorted([*named, *rounds])
    return values, [f"{v:g}" if v in named else f"{v:.1f}" for v in values]


def rules(ax, ms, rs, z):
    """Every level the figure names, in three styles: dashed on the round half-units, dot-dashed on
    the 1 sigma edges, solid on the measured value. The colour plateau already says WHICH region is
    allowed; these say where its edges are to the pixel, since the plateau's own edge is deliberately
    soft over EDGE_SOFT_*.

    Plain black, no halo: the two band rules lie inside the green plateau or on its edge by
    construction, and black carries on that green -- and on the coral and light blue it borders."""
    lo, hi = NEFF_OBS - NEFF_OBS_ERR, NEFF_OBS + NEFF_OBS_ERR
    style = (
        (round_levels(z.min(), z.max()), 0.8, "--", 2),
        ([lo, hi], 1.0, "-.", 3),
        ([NEFF_OBS], 1.8, "-", 4),
    )
    for levels, lw, dash, zorder in style:
        if levels:
            ax.contour(
                ms, rs, z.T, levels=levels, colors="k", linewidths=lw, linestyles=dash, zorder=zorder
            )


def draw(surface, file):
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
    # carries, in the same style, so the bar reads as the key the dropped legend used to be. Its two
    # ends and the measured value are ticked too -- see `cb_ticks`.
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

    ax.set_xscale("log")
    ax.set_xlim(ms[0], ms[-1])
    ax.set_ylim(R_AXIS_MIN, rs[-1])
    ax.set_yticks(np.arange(R_AXIS_MIN, rs[-1] + 1e-9, 0.1))
    ax.set_xlabel(XLABEL)
    ax.set_ylabel(YLABEL)
    ax.get_yaxis().set_label_coords(YLABEL_X, 0.5)
    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks([2, 3, 5, 10, 20])
    fig.subplots_adjust(**MARGINS)
    fig.savefig(file, format="pdf")
    plt.close(fig)
    return ms, rs, z, spread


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
        print(f"clipped to m_phi in [{lo}, {hi}] MeV: {dropped} eval points dropped (see clip_mass)")
    ms, rs, z, spread = draw(surface, args.out)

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
        # the amortization systematic, which used to be the diamond-to-contour gap on the figure.
        # Nothing on the page carries it now, so it has to be legible here or it is lost.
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
