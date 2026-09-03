"""Neutrino decoupling: the two effects that set N_eff, on one clock.

Page 1, top: the EM sector's comoving energy density. e+e- annihilation dumps the electrons' entropy
into the photons alone, so rho_EM/rho_EM,0 rises to (11/4)^(1/3), a 40% effect. Bottom: the same
march at forty-fold zoom on the comoving neutrino energy density, one curve per FLAVOUR. Decoupling
is not instantaneous, so a sliver of that entropy leaks into the neutrinos instead, and that ~0.6%
excess IS N_eff - 3; the dashed line at 1 is the instantaneous-decoupling idealization. nu_mu and
nu_tau are two curves because theta_23 is not maximal, a 6.2e-5 split the mixing sector predicts.

Page 2 resolves that bottom panel in momentum: the endpoint comoving spectrum g = y^2 f(y) of the
SPECTRAL arm, over its ratio to the same march with each species collapsed to a trainable (T, mu)
Fermi-Dirac -- the literature's momentum-averaged ansatz. The ansatz lands N_eff to 3.5e-5 of the
spectral arm and misses the spectrum by up to 1.5%: safe for the observable, wrong about the
spectrum, which is a statement only a spectrum-resolving code can make.

The two pages are ONE march (page 2's spectral arm is page 1's battery), so an N_eff reads across
them; `check_spectra` enforces that on the endpoint rho/rho_0 of every flavour, which agree to 2e-6
by routes sharing no code. The march is ATAO-(V,0), so it follows the three eigenstates of H_eff
and the drop scripts rotate to flavours with the vacuum PMNS -- exact at the endpoint, where the
matter term has died with the electrons.

Reads this directory's neff_evolution.npz (page 1) and neff_spectra.npz (page 2), both built from a
cluster battery by scripts/neff_evolution_drop.py and scripts/neff_spectra_drop.py; see
../REPRODUCE.md.
Run: venv/bin/python paper/neff_evolution.py
"""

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

HERE = os.path.dirname(os.path.abspath(__file__))
NPZ_NAME = "neff_evolution.npz"
SPECTRA_NPZ_NAME = "neff_spectra.npz"

T_EM_ASYMPTOTE = (11.0 / 4.0) ** (1.0 / 3.0)  # 1.401017..., the ideal-gas entropy-transfer limit
PHOTON_DOFS = 2.0
Y_MAX = 200.0  # y^2 f is below 1e-60 of the peak here at any T on this march
QUAD = dict(limit=400, epsabs=1e-13, epsrel=1e-13)
# The reference solver is checked against the asymptote from a deep, fully relativistic start, where
# the finite-x0 initial condition (which costs O(x0^2)) is negligible -- an independent test of the
# quadrature and the measure, at run time rather than in the test suite so this file stands alone.
CHECK_X0, CHECK_X, ASYMPTOTE_TOL = 1e-5, 1e3, 1e-8
# Froustey, Pitrou & Volpe 2008.01074 Table 1, normal ordering: the per-flavour
# z_nu = (rho/rho0)^(1/4) WITH oscillations, which is what this page's march is. The percent column
# of `summarize` is z^4 - 1.
LIT_Z = dict(nu_e=1.00175, nu_mu=1.00132, nu_tau=1.00130)
# the same paper's N_eff (Bennett et al. 2020 give 3.04398 for the same physics)
LIT_NEFF = 3.04397

SPECIES_LABEL = {
    "nu_e": r"$\nu_e$",
    "nu_x": r"$\nu_{\mu},\nu_{\tau}$",
    "nu_mu": r"$\nu_\mu$",
    "nu_tau": r"$\nu_\tau$",
}
# The species key, DOUBLY encoded: hue and dash carry the same information, so a curve is
# identifiable in colour, in greyscale, under deuteranopia, and where two curves lie on top of each
# other -- which they do, nu_mu and nu_tau ending a fifth of a line width apart. Blue and orange are
# equilibrium.py's pair, the green is neff_bsm.py's BAND_CORE.
SPECIES_COLOR = {
    "nu_e": "#0B4F8A",
    "nu_mu": "#3D996B",
    "nu_tau": "#E8820C",
    "nu_x": "#3D996B",  # the merged (nu_mu, nu_tau) of a no-mixing pair takes nu_mu's entry
}
# Dashes are sized for AXES_W = 1.48 in. NO linewidth here -- all three curves are drawn at LW, so
# weight never stands in for identity.
SPECIES_STYLE = {
    "nu_mu": dict(ls=(0, (3.0, 1.5))),
    "nu_x": dict(ls=(0, (3.0, 1.5))),
    "nu_tau": dict(ls=(0, (3.4, 1.4, 0.8, 1.4))),
}
EM_COLOR = "k"  # one curve, so it takes the neutral colour; blue/orange stay the SPECIES key
REFERENCE_STYLE = dict(color="k", lw=0.9, ls="--", zorder=0)
# the comoving EM energy density runs 1 -> 1.393, and its asymptote is (11/4)^(1/3) as well:
# rho_end/rho_0 = (2/5.5) (11/4)^(4/3) = (11/4)^(1/3) exactly, in the massless-boundary limit
RHO_EM_YLIM = (0.975, 1.44)
RHO_EM_YREF = (1.0, 1.1, 1.2, 1.3, 1.4)
# Set by the KEY, not by the curves: the box sits upper left and the nu_e curve climbs under it. A
# key is sized in POINTS, so it claims a bigger share of a shorter panel -- `_check_key_clearance`
# measures the real gap at build time, so this top is a measurement rather than a guess. Re-check it
# after any change to AXES_H or to the species list.
RHO_YLIM = (0.9995, 1.0085)
# 1.006 tops out at 72% of the panel. A tick near the very top collides with the upper panel's
# lowest label across the shared spine (hspace = 0) -- 1.008 sat at 94% and did exactly that
RHO_YREF = (1.000, 1.002, 1.004, 1.006)
X_TICKS = (1e-2, 1e0, 1e2)  # the march runs 0.01 -> 148
RHO_EM_YLABEL = r"$\rho_\mathrm{EM} / \rho_{\mathrm{EM},0}$"
RHO_YLABEL = r"$\rho_\nu / \rho_{\nu,0}$"
LW = 1.3
# Every key on both pages, so the headroom each panel reserves is one number. Trimmed hard: at
# AXES_H a two-entry box is already ~1/3 of a panel's height. Widening this means re-checking the
# ylims it sets.
LEGEND_KW = dict(
    frameon=False, handletextpad=0.25, labelspacing=0.15, borderpad=0.1, borderaxespad=0.35
)
HEIGHTS = (1, 1)  # equal panels on both pages: neither row is the other's footnote

# --- page 2 ---------------------------------------------------------------------------------------
Y_XLIM = (0.0, 12.0)  # f is below 1e-4 of its peak past y ~ 11
Y_XLABEL = r"$y$"  # comoving momentum in units of the initial neutrino temperature (a T_nu = 1)
Y_TICKS = (0, 4, 8, 12)
# g peaks at 0.483 and this panel now carries NO key (the species key sits in the ratio panel, as on
# page 1), so the headroom the old two-entry arm key needed is gone with it
G_YLIM = (0.0, 0.53)
G_YREF = (0.15, 0.30, 0.45)
G_YLABEL = r"$g = y^2 f(y)$"
# No key on this panel, so this is set by the drawn extent alone -- the seed BANDS, not the means,
# which is what `summarize_spectra` re-checks.
RATIO_YLIM = (0.9980, 1.0170)
RATIO_YREF = (1.000, 1.005, 1.010, 1.015)
RATIO_YLABEL = (
    r"$g_\mathrm{spectral} / g_\mathrm{equilib.}$"  # the only place the two arms are NAMED
)
BAND_ALPHA = 0.25
# Akita & Yamaguchi 2005.07047 Fig 2, no-oscillation: the frozen delta f / f at y = 5. Quoted in the
# printed table, NOT drawn -- it is a no-QED number and these arms run qed_order=3, so it is a
# sanity anchor rather than a like-for-like reference.
LIT_DELTA_F = dict(nu_e=1.17, nu_x=0.50, nu_mu=0.50, nu_tau=0.50, y=5.0)
# page 1 and page 2 quote the same three endpoint numbers by two independent routes; 5e-5 is well
# above the seed scatter (1e-5) and far below anything a real mix-up would produce
CROSS_PAGE_ATOL = 5e-5
REPORT_Y = (1.0, 3.0, 5.0, 7.0, 10.0)
# the npz calls the momentum-averaged arm "ansatz"; the figure and the table call it what the
# runs do -- "equilib.", the equilibrium arm -- and this is where the two names meet
ARM_LABEL = dict(spectral="spectral", ansatz="equilib.")

# House style, shared with equilibrium.py / best_collision.py. Needs a LaTeX install with
# mathdesign/Charter; no fallback on purpose -- a silent font substitution would produce a figure
# that no longer matches the rest of the paper.
FONTSIZE = 15
# These two pages and neff_bsm.pdf's first page are set in ONE ROW, so all three share FONTSIZE,
# figure HEIGHT and the axes' top/bottom -- that is what lines the three axes boxes up and makes the
# type identical. The gutters are in INCHES rather than fractions: a fraction rescales with the page,
# so narrowing the figure would eat the y-label instead of the x axis. Every number below is
# MEASURED -- each gutter is the artist that lands in it plus ~0.02 in. Re-measure before trimming
# further; ink outside the page is silently clipped, it does not raise.
AXES_W = 1.48  # 70% of the previous 2.11 in: the x axis is compressed, the gutter is not
GUTTER = (0.88, 0.13)  # (left, right) in inches
AXES_H = 2.94  # 80% of the previous 3.68 in. The gutters below do NOT scale with it -- they hold
# type at a fixed FONTSIZE -- so the PAGE shrinks by 84%, not 80%, and the row still lines up
# because neff_bsm.py takes AXES_H and PAD_V from here verbatim.
PAD_V = (0.19, 0.68)  # (top, bottom) in inches -- type gutters, independent of AXES_H
YLABEL_IN = 0.64  # y-label BASELINE, inches left of the axes (it extends 0.23 in further left)
PAGE = (GUTTER[0] + AXES_W + GUTTER[1], PAD_V[0] + AXES_H + PAD_V[1])
MARGINS = dict(
    left=GUTTER[0] / PAGE[0],
    right=1.0 - GUTTER[1] / PAGE[0],
    top=1.0 - PAD_V[0] / PAGE[1],
    bottom=PAD_V[1] / PAGE[1],
)
YLABEL_X = -YLABEL_IN / AXES_W  # axes fraction, so all four panels land on one line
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


# --- the decoupled limit: T_EM(x) from comoving entropy conservation ------------------------------


def _fermi_rho_P(T, m, dofs):
    """(rho, P) of an ideal Fermi gas at zero chemical potential, in beans' dofs/(2 pi^2) measure."""

    def f(y):
        return 1.0 / (np.exp(np.minimum(np.sqrt(y * y + m * m) / T, 700.0)) + 1.0)

    rho = quad(lambda y: y * y * np.sqrt(y * y + m * m) * f(y), 0.0, Y_MAX, **QUAD)[0]
    P = quad(lambda y: y**4 / (3 * np.sqrt(y * y + m * m)) * f(y), 0.0, Y_MAX, **QUAD)[0]
    return dofs / (2 * np.pi**2) * rho, dofs / (2 * np.pi**2) * P


def em_energy(T, m, dofs_e):
    """Comoving EM energy density, photon (massless) + electron/positron. The panel's observable:
    it is T_EM's own curve steepened by four powers, so the neutrinos' 1.9e-3 bite out of T_EM shows
    up here as 7.7e-3 -- the same statement, four times more visible."""
    rho_e, _ = _fermi_rho_P(T, m, dofs_e)
    return rho_e + PHOTON_DOFS * np.pi**2 / 30 * T**4


def em_energy_ratio(x, T, meta):
    """rho_EM(x) / rho_EM(x[0]), off a marched (or reference) T_EM. Both callers hand in a curve whose
    first point is the x0 boundary at T = T0, so they share the denominator by construction."""
    mr, dofs_e = meta["me"] / meta["mass0"], meta["dofs_e"]
    rho = np.array([em_energy(t, xi * mr, dofs_e) for xi, t in zip(x, T, strict=True)])
    return rho / em_energy(1.0, x[0] * mr, dofs_e)


def em_entropy(T, m, dofs_e):
    """Comoving EM entropy density s = (rho + P)/T, photon (massless) + electron/positron."""
    rho_e, P_e = _fermi_rho_P(T, m, dofs_e)
    rho_g = PHOTON_DOFS * np.pi**2 / 30 * T**4
    return (rho_e + P_e + rho_g + rho_g / 3) / T


def em_temperature(x, *, x0, me_over_mass0, dofs_e, T0=1.0):
    """T_EM(x) with the neutrinos exactly decoupled: s(T, m_e(x)) = s(T0, m_e(x0)), no solver output.
    Monotone in T, so a bracketed root-find on [T0, 1.5 T0] -- the same statement (and the same
    bracket) as experiments/neff/analytic.py's reference, rewritten to stand alone here."""
    S0 = em_entropy(T0, x0 * me_over_mass0, dofs_e)

    def residual(T):
        return em_entropy(T, x * me_over_mass0, dofs_e) - S0

    if residual(T0) >= 0.0:  # x == x0: T == T0 exactly
        return T0
    return brentq(residual, T0, 1.5 * T0, xtol=1e-14, rtol=8.9e-16)


def check_entropy_reference(meta):
    """Solve the exactly-decoupled EM sector from a deep, fully relativistic start and require the
    textbook (11/4)^(1/3). The decoupled limit is no longer DRAWN (see plot_evolution), but this
    still guards the top panel: it exercises the same _fermi_rho_P quadrature and the same measure
    that em_energy_ratio uses to build the curve that is."""
    kw = dict(me_over_mass0=meta["me"] / meta["mass0"], dofs_e=meta["dofs_e"], T0=1.0)
    check = em_temperature(CHECK_X, x0=CHECK_X0, **kw)
    if abs(check - T_EM_ASYMPTOTE) > ASYMPTOTE_TOL:
        raise SystemExit(
            f"entropy reference gives {check:.10f} at x={CHECK_X:g} from x0={CHECK_X0:g}, "
            f"expected (11/4)^(1/3) = {T_EM_ASYMPTOTE:.10f}"
        )


# --- loading --------------------------------------------------------------------------------------


def load(path):
    d = np.load(path)
    meta = json.loads(str(d["meta"]))
    missing = {"neff", "rho_nu", "rho_nu0"} - set(d.files)
    if missing:  # e.g. an em_only Run A export, which has no neutrino at all
        raise SystemExit(f"{path}: no {', '.join(sorted(missing))} -- not a neutrino march")
    return dict(
        meta=meta,
        x=d["x"],
        T=d["T_EM_over_T0"],
        rho_em=em_energy_ratio(d["x"], d["T_EM_over_T0"], meta),
        neff=d["neff"],
        rho=d["rho_nu"],
        rho0=d["rho_nu0"],
        dofs=d["dofs"],
        species=meta["species"],
    )


def check_consistency(data):
    """The figure is a Run C statement: with the nu-coupling off the bottom panel is flat at 1 by
    construction, and with a truncated march the top panel never reaches its asymptote."""
    meta = data["meta"]
    check_entropy_reference(meta)
    if not meta["coupling"]:
        raise SystemExit("coupling is off: the neutrinos cannot heat, so the bottom panel is empty")
    n_steps, n_species = len(data["x"]), len(data["species"])
    if data["rho"].shape != (n_steps, n_species):
        raise SystemExit(f"rho_nu: shape {data['rho'].shape} is not ({n_steps}, {n_species})")
    if np.any(np.diff(data["x"]) <= 0.0):
        raise SystemExit("x is not strictly increasing: held slots leaked into the curves")
    # the curves are normalized on their own first row, so that row has to BE the initial condition
    if abs(data["x"][0] - np.exp(meta["logx_min"])) > 1e-9 * data["x"][0]:
        raise SystemExit(
            f"x[0] = {data['x'][0]:.6g} is not exp(logx_min) = {np.exp(meta['logx_min']):.6g}"
        )
    if abs(data["T"][0] - 1.0) > 1e-12 or not np.allclose(data["rho"][0], data["rho0"], rtol=1e-12):
        raise SystemExit("the first row is not the x0 boundary condition (T/T0 = 1, rho = rho0)")
    if data["T"][-1] < 0.99 * T_EM_ASYMPTOTE:
        raise SystemExit(
            f"T_EM/T0 ends at {data['T'][-1]:.5f}, far short of {T_EM_ASYMPTOTE:.5f}: "
            "the march stopped before the entropy transfer completed"
        )


def summarize(data):
    """Console table behind the figure. The delta rho_nu column is the honest comparison: the
    heating our march captures against what the literature reports for the same limit."""
    meta, rho, rho0 = data["meta"], data["rho"], data["rho0"]
    seeds = meta.get("seeds")
    print(
        f"{meta['exp_name']} seed {meta['seed']} ({meta['run_name']}, {meta['beans_git_sha']}), "
        f"{meta['n_steps']} committed steps"
        + ("" if seeds is None else f" -- the drawn curves; {len(seeds)} seeds in the ensemble")
    )
    print(
        f"processes={meta['processes']} qed_order={meta['qed_order']} "
        f"couplings={meta.get('sin2w', (meta.get('gV'), meta.get('gA')))} "
        f"rtol={meta['rtol']:g} Ns={meta['batchsize']}x{meta['nsamples']}"
    )
    print(f"x: {data['x'][0]:.4g} -> {data['x'][-1]:.4g}   N_eff = {data['neff'][-1]:.5f}")
    print(
        f"T_EM/T0 = {data['T'][-1]:.6f}  vs (11/4)^(1/3) = {T_EM_ASYMPTOTE:.6f} "
        f"({data['T'][-1] - T_EM_ASYMPTOTE:+.2e}; the deficit is what the EM sector did NOT keep)"
    )
    print(
        f"rho_EM/rho_EM,0 = {data['rho_em'][-1]:.6f}  vs (11/4)^(1/3) = {T_EM_ASYMPTOTE:.6f} "
        f"({data['rho_em'][-1] - T_EM_ASYMPTOTE:+.2e}) <- the top panel, the same deficit x4"
    )
    if meta["qed_order"]:
        print(
            f"  both references are the IDEAL-gas limit and this march runs qed_order="
            f"{meta['qed_order']}: -1.11e-3 of the T_EM gap is the QED equation of "
            "state, the rest the neutrinos"
        )
    if seeds is not None:
        neff = np.array([sd["neff"] for sd in seeds])
        print(
            f"N_eff = {neff.mean():.6f} +/- {neff.std(ddof=1):.6f} over {len(seeds)} seeds "
            f"({[sd['seed'] for sd in seeds]}) vs {LIT_NEFF:.5f} ({neff.mean() - LIT_NEFF:+.2e})"
        )
    # ratios per seed, so every row below carries the ensemble's spread and not one draw's luck
    ens = None if seeds is None else np.array([sd["rho_ratio"] for sd in seeds])
    print(
        f"{'species':>10} {'dofs':>5} {'rho/rho0':>10} {'seed sd':>9} {'delta rho':>10} "
        f"{'z':>9} {'z (FPV)':>9}"
    )
    for i, name in enumerate(data["species"]):
        ratio = rho[-1, i] / rho0[i]
        lit = LIT_Z.get(name)
        sd = "" if ens is None else f"{ens[:, i].std(ddof=1):>9.1e}"
        print(
            f"{name:>10} {data['dofs'][i]:>5.0f} {ratio:>10.5f} {sd:>9} "
            f"{100 * (ratio - 1):>9.3f}% {ratio**0.25:>9.6f} "
            f"{'' if lit is None else f'{lit:>9.5f}'}"
        )
    total = rho[-1].sum() / rho0.sum()
    print(
        f"{'total':>10} {data['dofs'].sum():>5.0f} {total:>10.5f} {'':>9} "
        f"{100 * (total - 1):>9.3f}% {total**0.25:>9.6f}"
    )
    # the drawn claim that no single number above carries: nu_mu and nu_tau are not one curve
    if {"nu_mu", "nu_tau"} <= set(data["species"]):
        mu, tau = (data["species"].index(n) for n in ("nu_mu", "nu_tau"))
        split = rho[-1, mu] / rho0[mu] - rho[-1, tau] / rho0[tau]
        spread = (
            "" if ens is None else f" +/- {(ens[:, mu] - ens[:, tau]).std(ddof=1):.1e} (seed sd)"
        )
        lit_split = LIT_Z["nu_mu"] ** 4 - LIT_Z["nu_tau"] ** 4
        print(
            f"nu_mu - nu_tau = {split:+.2e}{spread} in rho/rho0, i.e. {100 * split:+.4f} points "
            f"(FPV Table 1: {lit_split:+.1e}) <- theta_23 is not maximal"
        )
    slip = meta.get("flavour_anchor_slip")
    if slip is not None:
        print(
            f"the flavour curves are anchored on the first committed step, where the neutrinos have "
            f"already taken {slip:.1e} of their {total - 1:.1e} (see scripts/neff_evolution_drop.py)"
        )


# --- page 2: the endpoint spectra ------------------------------------------------------------------


def load_spectra(path):
    d = np.load(path)
    meta = json.loads(str(d["meta"]))
    return dict(
        meta=meta,
        y=d["y"],
        f=dict(spectral=d["f_spectral"], ansatz=d["f_ansatz"]),  # (seeds, species, y)
        f_eq=d["f_equilibrium"],
        species=meta["species"],
    )


def check_spectra(spectra, data):
    """The ratio panel divides one arm by the other point by point, so the two arms have to sit on
    one y grid, carry one seed ensemble, and differ in `neutrino_fd` and NOTHING else. The drop
    script enforces that at build time; re-check here so a hand-built npz cannot slip past."""
    y = spectra["y"]
    if np.any(np.diff(y) <= 0.0):
        raise SystemExit("spectra: y is not strictly increasing")
    # f_equilibrium is not drawn, but summarize divides by it -- and it is also the cheapest proof
    # that both arms really are on the comoving grid (setpoint_vals' fixed T0 = 1), not a learned one
    if np.abs(spectra["f_eq"] - 1.0 / (np.exp(y) + 1.0)).max() > 1e-12:
        raise SystemExit("spectra: f_equilibrium is not the massless (T0 = 1, mu = 0) Fermi-Dirac")
    n_species = len(spectra["species"])
    for tag, f in spectra["f"].items():
        if f.ndim != 3 or f.shape[1:] != (n_species, y.size):
            raise SystemExit(
                f"spectra {tag}: shape {f.shape} is not (seeds, {n_species}, {y.size})"
            )
        if not np.all(np.isfinite(f)) or np.any(f <= 0.0):
            raise SystemExit(f"spectra {tag}: f is not everywhere positive and finite")
        if any(m["neutrino_fd"] != (tag == "ansatz") for m in spectra["meta"][tag]):
            raise SystemExit(
                f"spectra {tag} arm: neutrino_fd is not {tag == 'ansatz'} on every seed"
            )
    if spectra["f"]["spectral"].shape != spectra["f"]["ansatz"].shape:
        raise SystemExit("spectra: the two arms have different seed ensembles")
    # the pages are different runs on purpose (see the module docstring), but a page 2 taken over a
    # different march WINDOW or process set would not be page 1's bottom panel resolved at all
    for key in ("processes", "logx_max"):
        if spectra["meta"][key] != data["meta"][key]:
            raise SystemExit(
                f"spectra: {key}={spectra['meta'][key]!r} but page 1 has {data['meta'][key]!r} -- "
                "page 2 is supposed to resolve page 1's own march window"
            )
    if spectra["species"] != data["species"]:
        raise SystemExit(f"spectra: species {spectra['species']} != page 1's {data['species']}")
    # Both pages describe the SAME arm by two routes that share no code: page 1 integrates the
    # flavour read-out per committed step in the march's own quadrature, page 2 the endpoint
    # spectrum on the validation grid, rotated from the eigenstates with the vacuum PMNS. This is
    # the one check that catches a mismatched drop, a stale npz or a rotation applied the wrong way
    # round -- all of which look reasonable on either page alone.
    page1 = data["rho"][-1] / data["rho0"]
    page2 = np.array(
        [
            np.mean([m["e_over_e0"][i] for m in spectra["meta"]["spectral"]])
            for i in range(n_species)
        ]
    )
    if np.abs(page1 - page2).max() > CROSS_PAGE_ATOL:
        raise SystemExit(
            f"pages disagree on the endpoint rho/rho_0: page 1 {np.round(page1, 6)} vs page 2 "
            f"{np.round(page2, 6)} (max {np.abs(page1 - page2).max():.1e} > {CROSS_PAGE_ATOL:g}) "
            "-- the two npz are not the same march"
        )


def deviation(spectra, tag, i):
    """Species i's percent departure from the boundary equilibrium: seed mean and seed sd."""
    r = 100.0 * (spectra["f"][tag][:, i, :] / spectra["f_eq"] - 1.0)
    return r.mean(axis=0), r.std(axis=0, ddof=1)


def ratio(spectra, i):
    """Species i's spectral/equilibrium ratio -- the drawn curve -- as seed mean and seed sd.
    Computed on f, labelled on g: the panels above plot g = y^2 f, and the y^2 cancels exactly, so
    the two ratios are the same number and the g form is the one that matches the axis above."""
    r = spectra["f"]["spectral"][:, i, :] / spectra["f"]["ansatz"][:, i, :]
    return r.mean(axis=0), r.std(axis=0, ddof=1)


def sha_note(meta):
    """The pair's provenance. The two arms may legitimately come from different trees (the drop
    refuses unless told), and a page that quotes one sha for a DIFFERENCE taken across two would be
    quietly wrong about what it reproduces."""
    ansatz = meta.get("beans_git_sha_ansatz", meta["beans_git_sha"])
    if ansatz == meta["beans_git_sha"]:
        return meta["beans_git_sha"]
    return f"{meta['beans_git_sha']} spectral / {ansatz} ansatz"


def summarize_spectra(spectra):
    """Console table behind page 2. Read the `spec - ans` row against the N_eff line above it: that
    is the whole page, an ansatz that is right about the observable and wrong about the spectrum."""
    meta, y = spectra["meta"], spectra["y"]
    neff = {t: np.array([m["neff"] for m in meta[t]]) for t in ("spectral", "ansatz")}
    print()
    print(
        f"page 2: {meta['source']} ({sha_note(meta)}), {len(meta['spectral'])} seeds, "
        f"qed_order={meta['qed_order']} processes={meta['processes']} logx_max={meta['logx_max']}"
    )
    for tag in ("spectral", "ansatz"):
        v = neff[tag]
        seeds = [m["seed"] for m in meta[tag]]
        print(
            f"  N_eff {ARM_LABEL[tag]:<9} {v.mean():.6f} +/- {v.std(ddof=1):.6f}  (seeds {seeds})"
        )
    d = neff["spectral"].mean() - neff["ansatz"].mean()
    sd = np.hypot(neff["spectral"].std(ddof=1), neff["ansatz"].std(ddof=1))
    print(
        f"  N_eff spectral - equilib. = {d:+.6f} +/- {sd / np.sqrt(len(neff['ansatz'])):.6f}"
        "   <- the equilib. arm's error on the OBSERVABLE"
    )
    print()
    hdr = "  ".join(f"y={v:<5g}" for v in REPORT_Y)
    print(f"{'species':>8} {'arm':>10}  {hdr}   {'e/e0':>8} {'n/n0':>8}")
    for i, name in enumerate(spectra["species"]):
        rows = {}
        for tag in ("spectral", "ansatz"):
            mean, _ = deviation(spectra, tag, i)
            rows[tag] = np.array([mean[np.argmin(np.abs(y - v))] for v in REPORT_Y])
            e = np.mean([m["e_over_e0"][i] for m in meta[tag]])
            n = np.mean([m["n_over_n0"][i] for m in meta[tag]])
            cells = "  ".join(f"{v:+7.3f}%" for v in rows[tag])
            print(f"{name:>8} {ARM_LABEL[tag]:>10}  {cells}   {e:>8.5f} {n:>8.5f}")
        cells = "  ".join(f"{v:+7.3f}%" for v in rows["spectral"] - rows["ansatz"])
        print(f"{'':>8} {'spec - equilib.':>10}  {cells}   <- the same error on the SPECTRUM")
        lit = LIT_DELTA_F.get(name)
        if lit is not None:
            got = rows["spectral"][REPORT_Y.index(LIT_DELTA_F["y"])]
            print(
                f"{'':>8} {'lit':>10}  delta f/f at y={LIT_DELTA_F['y']:g}: {lit:+.2f}% "
                f"(Akita 2005.07047 Fig 2, no-osc/no-QED) vs {got:+.3f}% here -- this march has "
                "BOTH on, so the gap is the oscillation drain, not a discrepancy"
            )
    print()
    keep = (y >= Y_XLIM[0]) & (y <= Y_XLIM[1])
    for i, name in enumerate(spectra["species"]):
        mean, sd = ratio(spectra, i)
        # the BAND is drawn, so the band is what has to fit -- checking the mean would call a
        # clipped band clean, and the bands are 2e-4 wide where the ratio panel is tightest
        lo_b, hi_b = (mean - sd)[keep], (mean + sd)[keep]
        out = np.mean((lo_b < RATIO_YLIM[0]) | (hi_b > RATIO_YLIM[1]))
        print(
            f"{name:>8}  drawn band [{lo_b.min():.5f}, {hi_b.max():.5f}]  "
            f"outside RATIO_YLIM {out:.1%}  max seed sd {sd[keep].max():.1e}"
        )


def plot_spectra(spectra, file):
    """Top: the frozen spectra, three flavours x both treatments -- six curves that are one curve to
    the eye (the colour that survives is just the last one drawn). Bottom: the only thing that
    separates them."""
    fig, (ax_g, ax_r) = plt.subplots(
        2, 1, figsize=PAGE, sharex=True, height_ratios=HEIGHTS, gridspec_kw={"hspace": 0.0}
    )
    y = spectra["y"]

    # ONLY the spectral arm: the equilibrium curves coincide with it to within a line width, which
    # is exactly why the ratio panel below exists, and drawing them would cost the dashes that now
    # identify the flavours. The arms are named where they can be told apart, on the ratio panel's
    # y-label.
    for i, name in enumerate(spectra["species"]):
        g = y**2 * spectra["f"]["spectral"][:, i, :].mean(axis=0)
        ax_g.plot(
            y,
            g,
            color=SPECIES_COLOR.get(name, f"C{i}"),
            zorder=3,
            label=SPECIES_LABEL.get(name, name),
            **{"lw": LW, **SPECIES_STYLE.get(name, {})},
        )
    _set_y(ax_g, G_YLIM, G_YREF)
    ax_g.set_ylabel(G_YLABEL)
    # The key sits HERE, over the decayed tail, and costs no headroom: g is under 0.06 across the
    # box's whole x-range, so G_YLIM stays set by the peak at y ~ 2.3. Check clearance against the
    # curve under the key, never the global maximum, which on this panel is nine times larger.
    ax_g.legend(loc="upper right", handlelength=1.6, **LEGEND_KW)

    # 1 is not a fitted level: it is where a momentum-averaged ansatz would be exactly right
    ax_r.axhline(1.0, **REFERENCE_STYLE)
    for i, name in enumerate(spectra["species"]):
        color = SPECIES_COLOR.get(name, f"C{i}")
        mean, sd = ratio(spectra, i)
        ax_r.fill_between(y, mean - sd, mean + sd, color=color, alpha=BAND_ALPHA, lw=0, zorder=2)
        # the dashes matter most here: the two ratios end 2.0e-4 apart with a 1.0e-4 seed sd, so
        # nu_tau lies ON nu_mu and colour alone would put a key entry nowhere on the panel. The
        # bands stay separate and overlapping, which is the honest reading -- ~2 sigma here against
        # page 1's 15.
        ax_r.plot(
            y,
            mean,
            color=color,
            zorder=3,
            **{"lw": LW, **SPECIES_STYLE.get(name, {})},
        )
    _set_y(ax_r, RATIO_YLIM, RATIO_YREF)
    ax_r.set_ylabel(RATIO_YLABEL)
    ax_r.set_xlim(*Y_XLIM)
    ax_r.set_xlabel(Y_XLABEL)
    ax_r.set_xticks(Y_TICKS)  # every other integer collides at this width
    for axis in (ax_g, ax_r):
        axis.yaxis.set_label_coords(YLABEL_X, 0.5)
    _save(fig, file)


# --- the figure -----------------------------------------------------------------------------------


def _set_y(ax, ylim, ticks):
    """Set a panel's y range and its ticks, and refuse a tick outside the range.

    Not pedantry: a FixedLocator tick outside the view EXPANDS the view to reach it, silently. That
    is how page 1's top sat at 1.0150 -- every request below 1.0100 was quietly overruled by the
    1.010 tick, so the panel looked as though it could not be tightened."""
    lo, hi = ylim
    outside = [t for t in ticks if not lo <= t <= hi]
    if outside:
        raise SystemExit(
            f"y ticks {outside} fall outside ylim {ylim} -- they would widen the panel"
        )
    ax.set_ylim(lo, hi)
    ax.set_yticks(ticks)


def _check_key_clearance(fig, ax, x, curves, floor=0.02):
    """Verify the legend does not sit on the curves, and say by how much it clears them.

    The rule this replaces lived in paper/README.md: check the key against the curve under its OWN
    x-range, never the global maximum. On page 1 those differ by a factor of two -- the box spans
    x < 0.4, where rho/rho_0 is still 1.0031, while the curves plateau at 1.0070 far to its right --
    which is the whole reason the panel can be tightened at all. Measured, so it cannot rot."""
    fig.subplots_adjust(**MARGINS)  # the key is placed in the axes rect, so fix the rect first
    fig.canvas.draw()
    box = (
        ax.get_legend()
        .get_window_extent(fig.canvas.get_renderer())
        .transformed(ax.transData.inverted())
    )
    under = (x >= box.x0) & (x <= box.x1)
    if not under.any():
        return
    peak = float(np.max(curves[under]))
    span = ax.get_ylim()[1] - ax.get_ylim()[0]
    if box.y0 - peak < floor * span:
        raise SystemExit(
            f"the key clears the curves by {(box.y0 - peak) / span:+.1%} of the panel "
            f"(key bottom {box.y0:.5f}, curve {peak:.5f} under x in "
            f"[{box.x0:.3g}, {box.x1:.3g}]) -- raise RHO_YLIM's top or shrink the key"
        )


def _save(fig, file):
    """Fixed margins, no tight bbox -- every paper page then shares a page size and an axes rectangle."""
    fig.subplots_adjust(**MARGINS)
    fig.savefig(file, format="pdf")
    plt.close(fig)


def plot_evolution(data, file):
    fig, (ax_T, ax_rho) = plt.subplots(
        2, 1, figsize=PAGE, sharex=True, height_ratios=HEIGHTS, gridspec_kw={"hspace": 0.0}
    )
    x, rho, rho0 = data["x"], data["rho"], data["rho0"]

    # ONE curve, no key and no reference. The exactly-decoupled limit is NOT drawn: on a panel
    # spanning 1.00 -> 1.44 it lies under the marched curve throughout and parts from it by 0.0078
    # at the end, half a line width, which reads as a defect rather than as the physics. That gap IS
    # the energy annihilation gave to the neutrinos, and the bottom panel is it at forty-fold zoom.
    # `summarize` prints the endpoint against (11/4)^(1/3) instead.
    ax_T.plot(x, data["rho_em"], color=EM_COLOR, lw=LW)
    _set_y(ax_T, RHO_EM_YLIM, RHO_EM_YREF)
    ax_T.set_ylabel(RHO_EM_YLABEL)

    # 1 is not a fitted level: with instantaneous decoupling the comoving density is conserved exactly
    ax_rho.axhline(1.0, **REFERENCE_STYLE)
    for i, name in enumerate(data["species"]):
        ax_rho.plot(
            x,
            rho[:, i] / rho0[i],
            color=SPECIES_COLOR.get(name, "C0"),
            label=SPECIES_LABEL.get(name, name),
            **{"lw": LW, **SPECIES_STYLE.get(name, {})},
        )
    _set_y(ax_rho, RHO_YLIM, RHO_YREF)
    ax_rho.set_ylabel(RHO_YLABEL)
    # the only box-sized hole in this panel is the upper left, before nu_e climbs; at this width the
    # key has to be trimmed to a short handle to stay clear of it
    ax_rho.legend(loc="upper left", handlelength=0.9, **LEGEND_KW)

    ax_rho.set_xscale("log")
    ax_rho.set_xlim(x[0], x[-1])
    ax_rho.set_xticks(
        X_TICKS
    )  # every decade is too many labels at this width; the ends and the middle
    ax_rho.set_xlabel(r"$x$")
    for axis in (ax_T, ax_rho):
        axis.yaxis.set_label_coords(YLABEL_X, 0.5)
    _check_key_clearance(fig, ax_rho, x, rho / rho0)
    _save(fig, file)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=os.path.join(HERE, NPZ_NAME))
    ap.add_argument("--spectra-npz", default=os.path.join(HERE, SPECTRA_NPZ_NAME))
    ap.add_argument("--out-dir", default=HERE)
    args = ap.parse_args()

    data = load(args.npz)
    check_consistency(data)
    summarize(data)

    spectra = load_spectra(args.spectra_npz)
    check_spectra(spectra, data)
    summarize_spectra(spectra)

    path = os.path.join(args.out_dir, "neff_evolution.pdf")
    with PdfPages(path) as file:
        plot_evolution(data, file)
        plot_spectra(spectra, file)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
