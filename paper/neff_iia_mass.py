"""N_eff over the mass of a thermal electrophilic relic -- the money plot for scenario iia of
arXiv:2603.22391 (a complex scalar phi with a kinetically mixed dark photon A', m_A' = r m_phi).

phi and A' stay in equilibrium with the electromagnetic plasma and annihilate into it. When that
happens after the neutrinos have decoupled, the entropy goes to the photons alone, T_gamma/T_nu rises
above the standard (11/4)^(1/3), and N_eff falls below 3. The lighter phi is, the later the dump and
the deeper the fall: from the Standard Model value at 30 MeV down towards the fully-relativistic limit
3 (11/21)^(4/3) = 1.267.

The literature computes this curve with the NEUTRINOS also assumed thermal (nudec_BSM: one T_nu, one
ODE). These points keep them spectral on exact collision integrals, so the band is the first
spectral-kinetic N_eff over this parameter space; the open markers are the same runs under the
momentum-averaged ansatz, and the gap between them is the error that ansatz makes.

The dashed reference is the textbook idealization -- instantaneous decoupling at T_dec, exact EM
entropy conservation afterwards -- computed here from the entropy degrees of freedom and no solver
output. In the Standard Model it runs 0.9% BELOW the marched value (3.018 against 3.043): the heating
the neutrinos keep collecting after T_dec, which it drops. Under BSM that sign is not guaranteed and
the curves cross: once the phi/A' dump straddles decoupling (m_phi ~ 5-13 MeV, where the dump spans
T ~ m_phi/3 down to m_phi/10) the idealization hands the neutrinos ALL of the entropy released above
T_dec, while gradual decoupling gives them only part of it, so the marched points sit up to 0.07
below instead. That crossover is a result, not a defect -- it is largest exactly in the paper's
preferred window -- so the acceptance gate below is stated as a bracket on the decoupling
temperature the marched value implies, not as a one-sided bound.

Reads every neff_evolution-format npz in --npz-dir (see experiments/neff/export.py) and writes
neff_iia_mass.pdf. A per-point run contributes its endpoint; an AMORTIZED run (one march conditioned
on m_phi, config/neff_iia_rho.yaml) contributes its whole neff_by_mass curve and is drawn as separate
triangles -- averaging it into the band would hide exactly the difference it exists to measure.
Produce the npz files with `sbatch scan23.sh` (per point) or `sbatch scan24.sh` (amortized) and copy
runs/scan2*/npz/ to paper/neff_iia/, or read them in place:
Run: venv/bin/python paper/neff_iia_mass.py
     venv/bin/python paper/neff_iia_mass.py --npz-dir runs/scan23/npz
"""

import argparse
import glob
import json
import math
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.integrate import quad  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

ME = 0.51099895  # MeV
PHOTON_DOFS, ELECTRON_DOFS = 2.0, 4.0
T_DEC = 2.0  # MeV, the reference's decoupling temperature (weak freeze-out)
# N_eff falls monotonically with T_dec, so inverting the reference turns any marched value into the
# decoupling temperature it implies. Requiring that to land in a weak-freeze-out bracket is the
# strongest acceptance gate available here: a one-sided bound is wrong (see the module docstring), and
# a fixed T_dec is wrong too -- the SM anchor itself implies 1.29 MeV, the 13 MeV arm 2.28.
T_DEC_BRACKET = (1.1, 2.8)  # MeV
QUAD = dict(limit=400, epsabs=1e-13, epsrel=1e-13)
SM_NEFF = 3.0434  # beans' Run C at qed_order=3; the paper quotes 3.044
# ACT+SPT+Planck 2025, the measurement this whole scenario is aimed at
NEFF_OBS, NEFF_OBS_ERR = 2.81, 0.12
PREFERRED_WINDOW = (8.0, 13.0)  # the paper's ~1 sigma region from its combined chi^2
RELATIVISTIC_LIMIT = 3.0 * (11.0 / 21.0) ** (4.0 / 3.0)  # 1.2667, phi/A' massless
# run-time self-check of the reference: massless dof normalization and the two closed-form limits
CHECK_TOL = 1e-8

R_COLOR = {2.01: "#0B4F8A", 2.7: "#E8820C"}  # equilibrium.py's palette
BAND_COLOR = "#0B4F8A"
REFERENCE_STYLE = dict(color="k", lw=0.9, ls="--", zorder=1)
SM_STYLE = dict(color="0.55", lw=0.8, ls=":", zorder=0)
LW = 1.3
XLIM = (0.9, 33.0)
YLIM = (1.15, 3.2)
XLABEL = r"$m_\phi$ [MeV]"
YLABEL = r"$N_\mathrm{eff}$"
YLABEL_X = -0.17

FONTSIZE = 15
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


# --- the instantaneous-decoupling reference (no solver output) ------------------------------------


def g_entropy(w, dofs, boson):
    """Entropy degrees of freedom of one ideal species at zero chemical potential and mass/T = w:
    s = g_s (2 pi^2/45) T^3."""
    if w > 200.0:  # the species is gone and the integrand underflows
        return 0.0

    def integrand(u):
        E = math.sqrt(u * u + w * w)
        occ = 1.0 / math.expm1(E) if boson else 1.0 / (math.exp(E) + 1.0)
        return (u * u * E + u**4 / (3 * E)) * occ

    return dofs * 45.0 / (4 * math.pi**4) * quad(integrand, 0.0, 60.0 + 8.0 * w, **QUAD)[0]


def neff_instantaneous(m_phi=None, r=None, T_dec=T_DEC):
    """N_eff = 3 [11 / (2 g_*s(T_dec))]^(4/3): neutrinos decouple abruptly at T_dec, and the EM
    sector's comoving entropy is conserved from there on, so T_nu/T_gamma = [2/g_*s]^(1/3)."""
    g = PHOTON_DOFS + g_entropy(ME / T_dec, ELECTRON_DOFS, boson=False)
    if m_phi:
        g += g_entropy(m_phi / T_dec, 2.0, boson=True)  # complex scalar
        g += g_entropy(r * m_phi / T_dec, 3.0, boson=True)  # dark photon
    return 3.0 * (11.0 / (2.0 * g)) ** (4.0 / 3.0)


def implied_T_dec(neff, m_phi=None, r=None):
    """The T_dec at which instantaneous decoupling would reproduce this N_eff. nan if no such T_dec
    exists inside the bracket -- which is exactly the failure the gate reports."""
    lo, hi = T_DEC_BRACKET
    f = lambda t: neff_instantaneous(m_phi, r, t) - neff  # noqa: E731
    if f(lo) * f(hi) > 0:
        return float("nan")
    return float(brentq(f, lo, hi, xtol=1e-4))


def check_reference():
    """The reference is the figure's only unmeasured curve, so verify it at run time rather than in
    the test suite -- this file has to stand alone."""
    if abs(g_entropy(0.0, 1.0, boson=True) - 1.0) > CHECK_TOL:
        raise SystemExit("reference: a massless bosonic dof must carry g_s = 1")
    if abs(g_entropy(0.0, 1.0, boson=False) - 0.875) > CHECK_TOL:
        raise SystemExit("reference: a massless fermionic dof must carry g_s = 7/8")
    if abs(neff_instantaneous(T_dec=1e4) - 3.0) > CHECK_TOL:
        raise SystemExit("reference: the Standard Model normalization must give N_eff = 3")
    if abs(neff_instantaneous(1e-6, 2.0, T_dec=1e4) - RELATIVISTIC_LIMIT) > 1e-6:
        raise SystemExit(f"reference: the massless-BSM limit must be {RELATIVISTIC_LIMIT:.4f}")


# --- the runs -------------------------------------------------------------------------------------


def load(npz_dir, prior=None):
    """Every npz in the directory, split into the marched band, the momentum-averaged cross-check and
    the Standard Model anchors.

    `prior` = "<mass_support>,<r_support>" keeps only AMORTIZED arms drawn from that condition prior.
    Two amortized marches can report the same (m_phi, r) and still be different estimators -- the
    prior is part of the estimator -- so pooling them turns an estimator difference into a fake seed
    spread. A directory holding more than one is a hard error until this says which."""
    paths = sorted(glob.glob(os.path.join(npz_dir, "*.npz")))
    if not paths:
        raise SystemExit(f"no npz files in {npz_dir}: see paper/neff_iia/README.md")
    band, amortized, fd = defaultdict(list), defaultdict(list), defaultdict(list)
    sm, extra, skipped, priors = [], [], [], set()
    for path in paths:
        with np.load(path, allow_pickle=False) as f:
            if "meta" not in f:
                raise SystemExit(f"{path} is not a march export (no meta)")
            meta = json.loads(str(f["meta"]))
            if meta.get("em_only"):
                continue  # an EM-truncation twin, not an N_eff point (it has no neutrino at all)
            if "neff" not in f:
                raise SystemExit(f"{path} has no neff curve (not a coupled Run C march)")
            neff = float(f["neff"][-1])
            logx_end = float(np.log(f["x"][-1]))
            # an AMORTIZED run (config/neff_iia_rho.yaml) marched the whole mass prior at once and
            # exports its endpoint curve; a per-point run contributes its single endpoint. Both are
            # points of the same figure -- keeping both paths live is what shows amortization cost
            # no accuracy.
            by_mass = None
            if "neff_by_mass" in f:
                # a 2-D (m_phi, r) run resolves r per eval point; 1-D runs carry meta.bsm_r alone
                rs = f["r_by_point"].tolist() if "r_by_point" in f else [None] * f["m_phi"].shape[0]
                by_mass = list(
                    zip(f["m_phi"].tolist(), f["neff_by_mass"].tolist(), rs, strict=True)
                )
        # T_EM/T0 is asymptotic by logx ~ 4.4 (config/neff_runC.yaml), so anything ending earlier is
        # not an N_eff measurement: a short-window validation arm (scan23 wave A), or a march that
        # stopped early ("MARCH INCOMPLETE" still writes its partial trajectory).
        if logx_end < 4.4:
            configured = meta.get("logx_max", float("nan"))
            why = "short window" if abs(logx_end - configured) < 1e-6 else "incomplete march"
            skipped.append((os.path.basename(path), f"{why}, ends at logx={logx_end:.2f}"))
            continue
        if meta.get("bsm_scenario") != "iia":
            raise SystemExit(f"{path} is not a scenario-iia run (meta.bsm_scenario)")
        if not meta["bsm_enabled"]:
            sm.append((neff, meta))
            continue
        r = float(meta["bsm_r"])
        # an amortized arm is kept SEPARATE from the per-point band: averaging the two together
        # would hide the very difference Phase 1 exists to measure.
        target = fd if meta.get("neutrino_fd") else (amortized if by_mass else band)
        if target is amortized:
            tag = f"{meta.get('bsm_mass_support', 0)},{meta.get('bsm_r_support', 0)}"
            if prior is not None and tag != prior:
                continue
            priors.add(tag)
        points = by_mass or [(float(meta["bsm_m_phi"]), neff, None)]
        for m_phi, value, r_pt in points:
            # the conditional grids are deterministic; round to key the seeds together
            m_phi = round(m_phi, 6)
            r_key = r if r_pt is None else round(float(r_pt), 6)
            target[(m_phi, r_key)].append((value, meta))
            if m_phi < XLIM[0]:  # the analytic-limit anchor lives below the paper's range
                extra.append((m_phi, r_key, value))
    for name, why in skipped:
        print(f"skipped {name}: {why}")
    if not band and not amortized:
        raise SystemExit("no BSM arms found (every run had model.bsm.enabled=false)")
    if len(priors) > 1:
        raise SystemExit(f"amortized arms span priors {sorted(priors)} -- pass --prior to pick one")
    return band, amortized, fd, sm, extra


def curves(band):
    """(masses, mean, spread) per r, sorted by mass. The spread is the seed ensemble: it is the only
    honest error bar here, since every systematic these runs share cancels in it."""
    out = {}
    for r in sorted({r for _, r in band}):
        pts = sorted((m, [v for v, _ in band[(m, rr)]]) for m, rr in band if rr == r)
        masses = np.array([m for m, _ in pts])
        mean = np.array([float(np.mean(v)) for _, v in pts])
        spread = np.array([float(np.std(v)) if len(v) > 1 else 0.0 for _, v in pts])
        out[r] = (masses, mean, spread)
    return out


def check_runs(cur, sm, fd):
    """Physics acceptance, at run time: an arm that fails these is a bug, not a result."""
    if not sm:
        raise SystemExit("no model.bsm.enabled=false anchor: dN_eff has no baseline")
    sm_mean = float(np.mean([v for v, _ in sm]))
    if abs(sm_mean - SM_NEFF) > 0.01:
        raise SystemExit(f"the SM anchor reads {sm_mean:.4f}, not {SM_NEFF} +- 0.01")
    for r, (masses, mean, _) in cur.items():
        if len(masses) < 2:
            raise SystemExit(f"r = {r} has {len(masses)} mass point(s); the curve needs at least 2")
        if np.any(np.diff(mean) < -0.02):
            raise SystemExit(f"N_eff(m_phi) is not monotone at r = {r}: {mean}")
        if mean.max() > SM_NEFF + 0.02:
            raise SystemExit(f"r = {r} exceeds the SM value: {mean.max():.4f} > {SM_NEFF}")
        for m, v in zip(masses, mean, strict=True):
            if math.isnan(implied_T_dec(v, m, r)):
                raise SystemExit(
                    f"m_phi = {m}, r = {r}: N_eff = {v:.4f} implies no decoupling temperature in "
                    f"{T_DEC_BRACKET} MeV (the reference spans "
                    f"{neff_instantaneous(m, r, T_DEC_BRACKET[1]):.4f} to "
                    f"{neff_instantaneous(m, r, T_DEC_BRACKET[0]):.4f} there)"
                )
    rs = sorted(cur)
    if len(rs) > 1:  # a heavier A' annihilates earlier, so it must land closer to the SM value
        lo, hi = cur[rs[0]], cur[rs[-1]]
        shared = np.intersect1d(lo[0], hi[0])
        for m in shared:
            if hi[1][hi[0] == m][0] < lo[1][lo[0] == m][0] - 0.02:
                raise SystemExit(f"r = {rs[-1]} is below r = {rs[0]} at m_phi = {m}")
    return sm_mean


def summarize(cur, sm_mean, amortized, fd, extra):
    """Console table behind the figure: the raw value, the seed-matched difference (which cancels the
    shared EM-truncation / finite-x0 / pretrain systematics) and the reference offset."""
    print(f"SM anchor (model.bsm.enabled=false): N_eff = {sm_mean:.5f} (expected {SM_NEFF})")
    print(f"instantaneous-decoupling reference at T_dec = {T_DEC} MeV: N_eff(SM) = "
          f"{neff_instantaneous():.4f}, implied T_dec of the anchor = "
          f"{implied_T_dec(sm_mean):.3f} MeV")  # fmt: skip
    # T_dec* is the whole story of the offset column: where the phi/A' dump straddles decoupling the
    # marched arm behaves like a LATER instantaneous decoupling than the Standard Model one does.
    print(f"\n{'m_phi':>7} {'r':>5} {'N_eff':>9} {'seed sd':>8} {'dN_eff':>9} "
          f"{'reference':>10} {'offset':>8} {'T_dec*':>7}")  # fmt: skip
    for r, (masses, mean, spread) in sorted(cur.items()):
        for m, v, s in zip(masses, mean, spread, strict=True):
            ref = neff_instantaneous(m, r)
            print(
                f"{m:>7.2f} {r:>5.2f} {v:>9.5f} {s:>8.1e} {v - sm_mean:>+9.5f} "
                f"{ref:>10.4f} {v - ref:>+8.4f} {implied_T_dec(v, m, r):>7.3f}"
            )
    for m_phi, r, neff in sorted(extra):
        print(f"{m_phi:>7.2f} {r:>5.2f} {neff:>9.5f} {'':>8} {neff - sm_mean:>+9.5f} "
              f"{neff_instantaneous(m_phi, r):>10.4f}   (below the plotted range; the "
              f"relativistic limit is {RELATIVISTIC_LIMIT:.4f})")  # fmt: skip
    if amortized:
        print("\namortized over m_phi (one march per curve), against the per-point runs:")
        for (m, r), vals in sorted(amortized.items()):
            v = float(np.mean([x for x, _ in vals]))
            sd = float(np.std([x for x, _ in vals])) if len(vals) > 1 else 0.0
            pt = [x for x, _ in _lookup(cur, m, r)]
            gap = f"{v - pt[0]:+.5f}" if pt else "n/a"
            print(f"{m:>7.2f} {r:>5.2f} {v:>9.5f} {sd:>8.1e}   amortized - per-point = {gap}")
    if fd:
        print("\nmomentum-averaged neutrinos (the literature's ansatz), same collision integrals:")
        for (m, r), vals in sorted(fd.items()):
            v = float(np.mean([x for x, _ in vals]))
            spec = [x for x, _ in _lookup(cur, m, r)]
            gap = f"{spec[0] - v:+.5f}" if spec else "n/a"
            print(f"{m:>7.2f} {r:>5.2f} {v:>9.5f}   spectral - averaged = {gap}")


def _lookup(cur, m, r):
    if r not in cur:
        return []
    masses, mean, _ = cur[r]
    hit = np.flatnonzero(np.isclose(masses, m))
    return [(mean[i], r) for i in hit]


# --- the figure -----------------------------------------------------------------------------------


def plot(cur, amortized, fd, file):
    fig, ax = plt.subplots(figsize=PAGE)

    ax.axhspan(NEFF_OBS - NEFF_OBS_ERR, NEFF_OBS + NEFF_OBS_ERR, color="0.88", lw=0, zorder=0)
    ax.axhline(NEFF_OBS, color="0.6", lw=0.8, zorder=0)
    ax.axhline(SM_NEFF, **SM_STYLE)
    ax.axvspan(*PREFERRED_WINDOW, color="#E8820C", alpha=0.12, lw=0, zorder=0)

    rs = sorted(cur)
    if len(rs) > 1:  # the r band, on the masses both edges share
        shared = np.intersect1d(cur[rs[0]][0], cur[rs[-1]][0])
        lo = np.array([cur[rs[0]][1][cur[rs[0]][0] == m][0] for m in shared])
        hi = np.array([cur[rs[-1]][1][cur[rs[-1]][0] == m][0] for m in shared])
        ax.fill_between(shared, lo, hi, color=BAND_COLOR, alpha=0.15, lw=0, zorder=1)

    curve_kw = dict(lw=LW, marker="o", ms=3.2, capsize=2, zorder=3)
    fd_kw = dict(marker="s", ms=4.5, mfc="none", ls="none", zorder=4)
    am_kw = dict(marker="^", ms=4.5, mfc="none", ls="none", zorder=5)
    handles = []  # explicit, so the legend reads data first and the two references after
    for r in rs:
        masses, mean, spread = cur[r]
        label = rf"$m_{{A'}} = {r:g}\,m_\phi$"
        color = R_COLOR.get(r, "0.3")
        handles.append(ax.errorbar(masses, mean, yerr=spread, color=color, label=label, **curve_kw))
        ax.plot(masses, [neff_instantaneous(m, r) for m in masses], **REFERENCE_STYLE)
    for (m, r), vals in sorted(fd.items()):
        ax.plot(m, float(np.mean([x for x, _ in vals])), color=R_COLOR.get(r, "0.3"), **fd_kw)
    for (m, r), vals in sorted(amortized.items()):
        ax.plot(m, float(np.mean([x for x, _ in vals])), color=R_COLOR.get(r, "0.3"), **am_kw)

    handles += ax.plot([], [], **REFERENCE_STYLE, label="instantaneous decoupling")
    if amortized:
        handles += ax.plot([], [], color="0.3", label="amortized over $m_\\phi$", **am_kw)
    if fd:
        handles += ax.plot([], [], color="0.3", label="thermal neutrinos", **fd_kw)

    ax.set_xscale("log")
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_xticks([1, 2, 5, 10, 20, 30])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel(XLABEL)
    ax.set_ylabel(YLABEL)
    ax.get_yaxis().set_label_coords(YLABEL_X, 0.5)
    legend_kw = dict(loc="lower right", frameon=False, handlelength=1.6, borderaxespad=0.6)
    ax.legend(handles=handles, **legend_kw)

    fig.subplots_adjust(**MARGINS)
    fig.savefig(file, format="pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--npz-dir", default=os.path.join(HERE, "neff_iia"))
    ap.add_argument("--out", default=os.path.join(HERE, "neff_iia_mass.pdf"))
    ap.add_argument(
        "--prior",
        default=None,
        help="'<mass_support>,<r_support>' -- keep only amortized arms drawn from that prior",
    )
    args = ap.parse_args()

    check_reference()
    band, amortized, fd, sm, extra = load(args.npz_dir, args.prior)
    cur = curves(band or amortized)  # an amortized-only directory still draws its curve
    sm_mean = check_runs(cur, sm, fd)
    summarize(cur, sm_mean, amortized, fd, extra)
    plot(cur, amortized, fd, args.out)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
