"""N_eff over the (m_phi, r) plane of scenario iia of arXiv:2603.22391 -- which part of the model's
parameter space actually lands on the measured N_eff.

The companion figure to neff_iia_mass.py: that one is a cut at fixed r, this one is the plane. phi
(g=2) and the kinetically mixed dark photon A' (g=3, m_A' = r m_phi) sit in the electromagnetic bath
and dump their entropy into it; the later the dump lands relative to neutrino decoupling, the more of
it the photons keep and the further N_eff falls below 3. Raising r makes the A' heavier, so IT
decouples earlier and dumps a larger share after the neutrinos are gone -- N_eff rises slightly with
r at fixed m_phi, and the N_eff = 2.81 crossing walks DOWN in mass.

The colour is diverging about ACT+SPT+Planck's N_eff = 2.81 +- 0.12: everything blue is a plasma the
measurement rules out as too cold in neutrinos, the grey band is the 1 sigma strip the model has to
live in. The strip is a near-vertical wall in m_phi -- r tilts it by about 0.5 MeV over the whole
viable band 2 < r <= 2.7, i.e. r is a weak parameter and m_phi carries the constraint.

Two independent estimates of the same surface are drawn, and never averaged. The filled surface is
whichever of the two spans the plane more finely: a march conditioned on m_phi AND r reaches the
whole plane in one run and is evaluated at as many points as it is asked for, so once that scan is
dense enough it IS the picture; before then the FIXED-r ensemble -- one march per r, each amortized
over m_phi only -- is all there is and gets splined. The other group is marked where IT crosses the
observed value, one diamond per r row: the gap between the diamonds and the contour is the
amortization systematic, and it is the number this figure has to be honest about.

Reads every neff_evolution-format npz in --npz-dir (see experiments/neff/export.py) and writes
neff_iia_plane.pdf. Produce them with `sbatch scan33.sh`.
Run: venv/bin/python paper/neff_iia_plane.py --npz-dir runs/scan33/npz --prior 9,0
"""

import argparse
import glob
import json
import os

import matplotlib
import matplotlib.patheffects as pe
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Patch
from scipy.interpolate import RectBivariateSpline

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ACT+SPT+Planck 2025, the measurement this whole scenario is aimed at
NEFF_OBS, NEFF_OBS_ERR = 2.81, 0.12
R_BAND = (2.0, 2.7)  # the paper's viable band for r = m_A'/m_phi
LOW, HIGH = "#0B4F8A", "#E8820C"  # equilibrium.py's palette: cold / hot about the measurement
GRID = 400  # spline-fallback render resolution per axis
RAW_MIN = 25  # marched points per axis at or above which the grid IS the picture (no spline)
MARK_MAX = 200  # eval points past which marking each one is a grey wash, not information

XLABEL = r"$m_\phi$ [MeV]"
YLABEL = r"$r = m_{A'}/m_\phi$"
YLABEL_X = -0.15

FONTSIZE = 15
PAGE = (5.9, 4.55)
MARGINS = dict(left=0.14, right=0.96, top=0.96, bottom=0.15)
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


def _diverging():
    """Two hues through a neutral grey midpoint -- the midpoint is the measured value, so a point
    that reads grey is a point the data cannot exclude."""
    return LinearSegmentedColormap.from_list("neff", [LOW, "#DCDCDC", HIGH])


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


def interpolate(ms, rs, z, r_lim):
    """The marched grid itself once it is dense enough to draw (an amortized march evaluates at
    whatever (m_phi, r) it is asked for, so the scan resolution is a config knob, not a limit).
    Below RAW_MIN per axis there is nothing to draw yet and this falls back to a spline -- cubic in
    log-mass, quadratic in r -- which is a rendering crutch, not data, and gets said so in the log."""
    if min(len(ms), len(rs)) >= RAW_MIN:
        return ms, rs, z
    spline = RectBivariateSpline(np.log10(ms), rs, z, kx=3, ky=min(2, len(rs) - 1), s=0)
    gm = np.linspace(np.log10(ms[0]), np.log10(ms[-1]), GRID)
    gr = np.linspace(*r_lim, GRID)
    return 10**gm, gr, spline(gm, gr)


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
    """(surface, overlay, label) -- the denser group draws the plane, the other one checks it.

    A march amortized over both axes evaluates at whatever (m_phi, r) it is asked for, so once it is
    scanned finely enough it IS the picture and the r-fixed arms become the independent check. Before
    that the r-fixed arms are all there is, and the amortized march is the check. Only a group with
    at least two r values can be a surface at all."""
    for group, label in ((plane, r"amortized over $(m_\phi, r)$"), (fixed, r"fixed $r$")):
        if group and len({r for _, r in group}) >= 2:
            other = fixed if group is plane else plane
            return group, other, label
    raise AssertionError("no group spans more than one r value")


def draw(surface, overlay, surface_label, overlay_label, file):
    ms, rs, z, spread = as_surface(surface)
    r_lim = (min(rs), max(rs))
    gm, gr, gz = interpolate(ms, rs, z, r_lim)

    fig, ax = plt.subplots(figsize=PAGE)
    norm = TwoSlopeNorm(vmin=float(gz.min()), vcenter=NEFF_OBS, vmax=float(gz.max()))
    # one cell per evaluated point, drawn flat: the fineness of the mesh IS the claim, so nothing here
    # may interpolate it smooth. `interpolate` above already refuses to spline once the grid is dense.
    mesh = ax.pcolormesh(
        gm, gr, gz.T, cmap=_diverging(), norm=norm, shading="nearest", rasterized=True, zorder=0
    )

    # the 1 sigma strip: the region the measurement actually allows
    ax.contourf(
        gm,
        gr,
        gz.T,
        levels=[NEFF_OBS - NEFF_OBS_ERR, NEFF_OBS + NEFF_OBS_ERR],
        colors="none",
        hatches=["//"],
        zorder=1,
    )
    ax.contour(
        gm,
        gr,
        gz.T,
        levels=[NEFF_OBS - NEFF_OBS_ERR, NEFF_OBS + NEFF_OBS_ERR],
        colors="0.25",
        linewidths=0.9,
        linestyles="--",
        zorder=2,
    )
    ax.contour(gm, gr, gz.T, levels=[NEFF_OBS], colors="k", linewidths=1.6, zorder=3)

    handles = [
        Patch(
            facecolor="none",
            edgecolor="0.25",
            lw=0.9,
            ls="--",
            hatch="//",
            label=rf"${NEFF_OBS} \pm {NEFF_OBS_ERR}$ (ACT+SPT+Planck)",
        ),
        plt.Line2D(
            [], [], color="k", lw=1.6, label=rf"$N_\mathrm{{eff}} = {NEFF_OBS}$, {surface_label}"
        ),
    ]
    if overlay:
        # the independent group crosses the observed value at its OWN masses -- marked, not
        # contoured: it is typically a handful of r rows, and splining three of them onto this grid
        # would draw a curve nobody marched. A white halo keeps the markers legible on the contour.
        om, orr, oz, _ = as_surface(overlay)
        halo = [pe.Stroke(linewidth=2.6, foreground="w"), pe.Normal()]
        cross = crossings(om, orr, oz, NEFF_OBS)
        ax.plot(
            [m for _, m in cross],
            [r for r, _ in cross],
            "D",
            ms=5.5,
            mfc="none",
            mec="k",
            mew=1.3,
            zorder=5,
            clip_on=False,  # an r row sitting ON an axis limit is exactly the anchor arm's r
            path_effects=halo,
        )
        handles.append(
            plt.Line2D(
                [],
                [],
                ls="none",
                marker="D",
                ms=5.5,
                mfc="none",
                mec="k",
                mew=1.3,
                label=rf"same, {overlay_label}",
            )
        )

    # only worth drawing while they are countable: past that the surface IS the eval grid and a dot
    # per point is a grey wash that says nothing the pixels do not already say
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
            label="marched eval points",
        )
        handles.append(ax.get_legend_handles_labels()[0][-1])

    cb = fig.colorbar(mesh, ax=ax, pad=0.02)
    cb.set_label(r"$N_\mathrm{eff}$")

    ax.set_xscale("log")
    ax.set_xlim(ms[0], ms[-1])
    ax.set_ylim(*r_lim)
    ax.set_xlabel(XLABEL)
    ax.set_ylabel(YLABEL)
    ax.get_yaxis().set_label_coords(YLABEL_X, 0.5)
    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks([2, 3, 5, 10, 20])
    ax.legend(handles=handles, loc="upper left", framealpha=0.92, borderpad=0.5)
    fig.subplots_adjust(**MARGINS)
    fig.savefig(file, format="pdf")
    plt.close(fig)
    return ms, rs, z, spread


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--npz-dir", default=os.path.join(os.path.dirname(__file__), "neff_iia"))
    p.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "neff_iia_plane.pdf"))
    p.add_argument(
        "--prior",
        default=None,
        help="'<mass_support>,<r_support>' -- keep only marches drawn from that condition prior",
    )
    args = p.parse_args()

    (fixed, fixed_cut), (plane, plane_cut) = load(args.npz_dir, args.prior)
    for name in fixed_cut + plane_cut:
        print(
            f"dropped {name}: a coarser grid than the finest march of its group, not a seed of it"
        )
    if not (fixed or plane):
        raise SystemExit(f"no full-window BSM npz in {args.npz_dir}: see paper/neff_iia/README.md")
    surface, overlay, surface_label = pick_surface(fixed, plane)
    overlay_label = r"fixed $r$" if surface is plane else r"amortized over $(m_\phi, r)$"
    ms, rs, z, spread = draw(surface, overlay, surface_label, overlay_label, args.out)

    print(f"{len(fixed)} fixed-r eval points, {len(plane)} amortized-plane points")
    print(f"surface = {'amortized plane' if surface is plane else 'fixed-r arms'}")
    drawn = (
        "marched grid"
        if min(len(ms), len(rs)) >= RAW_MIN
        else f"SPLINE (grid is {len(ms)}x{len(rs)})"
    )
    print(f"surface drawn from: {drawn}")
    print(f"worst seed spread among repeated points: {spread:.4f}")
    for level, tag in (
        (NEFF_OBS + NEFF_OBS_ERR, "+1s"),
        (NEFF_OBS, "obs"),
        (NEFF_OBS - NEFF_OBS_ERR, "-1s"),
    ):
        cols = crossings(ms, rs, z, level)
        print(
            f"  N_eff = {level:.2f} ({tag:>3s}) at m_phi = "
            + ", ".join(f"{m:6.2f} (r={r})" for r, m in cols)
        )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
