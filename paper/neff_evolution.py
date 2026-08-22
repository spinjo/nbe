"""Neutrino decoupling: the two effects that set N_eff, on one clock.

Top: the EM sector's comoving energy density, one black curve and nothing else. e+e- annihilation
dumps the electrons' entropy into the photons alone, so rho_EM/rho_EM,0 rises to (11/4)^(1/3) -- a
40% effect. rho rather than T_EM because it carries four powers of the same curve, which turns the
neutrinos' -1.9e-3 bite out of T_EM into -7.8e-3. That is still only half a line width on a panel
spanning 1.00 -> 1.44, which is why the exactly-decoupled reference is no longer DRAWN: it lay under
the marched curve for the whole march, and a gap you cannot resolve reads as a defect rather than as
the physics. It is the physics -- the deficit IS the energy given to the neutrinos, and the bottom
panel is that same quantity at forty-fold zoom. `summarize` prints the endpoint against
(11/4)^(1/3), and check_entropy_reference still verifies the entropy solver behind it.

Bottom: the same march, forty-fold zoomed, on the comoving neutrino energy density. Decoupling is not
instantaneous -- annihilation starts while the weak rates are still marginally alive -- so a sliver
of that entropy leaks into the neutrinos instead: rho_nu/rho_nu,0 leaves 1 exactly where the top
panel turns over, and nu_e (charged- plus neutral-current) takes more than twice what nu_mu,tau
(neutral-current only) does. That ~0.5% excess IS N_eff - 3; the dashed line at 1 is the
instantaneous-decoupling idealization, i.e. N_eff = 3. The dofs-weighted total is not drawn -- it is
a mean of the two curves either side of it -- but `summarize` still prints it against the literature.

Page 2 resolves that bottom panel in momentum. The comoving spectrum g = y^2 f(y) at the end of the
march, for both species, marched two ways: SPECTRAL (solid), the full spectrum, a LearnedParticle
mixture net per species; and EQUILIB. (dashed), the literature's momentum-averaged ansatz, the same march
with each species collapsed to a trainable (T, mu) Fermi-Dirac (`model.neutrino_fd=true`, which is
what the runs call the equilibrium arm). All four overlap to within a line width -- the effect is
sub-percent and lives in the ratio panel below, one curve per species. Only physical results are
drawn: the undistorted boundary equilibrium is not a third curve, it is the array the printed table
divides by.

That ratio, g_spectral / g_equilib., is the equilibrium arm's error on the spectrum, and it is not flat.
Annihilation heats the neutrinos through collisions whose rate grows with energy, so the true excess
is pushed into the tail (+1.2% at y = 5 for nu_e, +0.5% for nu_mu,tau -- the same charged-plus-neutral
vs neutral-current-only split page 1's bottom panel integrates over). A (T, mu) Fermi-Dirac can only
rescale and shift, so it buys the same total energy by overshooting the middle and undershooting the
tail: 2.1% low at y = 12 for nu_e. It still lands N_eff to 3e-5 of the spectral arm. Safe for the
observable, wrong about the spectrum -- which is a statement only a spectrum-resolving code can make.

The two pages are DIFFERENT RUNS and do not share a QED order: page 1 is one laptop-budget
qed_order=0 march, page 2 a TEN-seed cluster pair at qed_order=3 and shipped precision (`summarize`
prints both provenances). That is fine for what each page claims -- page 1 is a shape, page 2 a
ratio between two arms that ARE like-for-like with each other -- but do not read an N_eff across them.

Reads this directory's neff_evolution.npz (see experiments/neff/export.py) and neff_spectra.npz (see
scripts/neff_spectra_drop.py), and writes neff_evolution.pdf. No run script, but the npz is one
command [~8 min] -- a reduced-budget march
lands within 2e-4 of the production endpoint, which is its own run-to-run scatter at nsamples=128
(reproduce.sh grades the comparison), so
  venv/bin/python run.py --config-name=neff_runC exp_type=neff seed=0 run_name=paper_ph \
      save_source=false evaluate=false plot=false training.iterations=400 \
      training.batchsize=300 collision.nsamples=128 \
      evaluation.march_npz_dir=paper evaluation.march_npz_name=neff_evolution
at the config's own rtol=1e-4: the old 1e-3 truncated the march (60 steps, T_EM short) and needed a
truncation story to explain, see reproduce.sh. Page 2's npz is not a one-liner -- it needs a PAIR of
full-precision Run C marches differing only in `model.neutrino_fd`, which is neff_sm_final.sh's arms
C and B, ten seeds each [cluster, ~11.6 GPU-h in two 5-seed batches; see neff_sm_final.sh]:
  sbatch neff_sm_final.sh
  venv/bin/python scripts/neff_spectra_drop.py runs/neff_sm_final --spectral C --ansatz B
Run: venv/bin/python paper/neff_evolution.py
     venv/bin/python paper/neff_evolution.py --npz runs/<scan>/<run>/neff_evolution.npz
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
# delta rho_nu at the end of the march, in percent: Bennett et al. 2012.02726 (no QED, no oscillations)
LIT_DELTA_RHO = dict(nu_e=0.94, nu_x=0.43, total=0.60)

SPECIES_LABEL = {
    "nu_e": r"$\nu_e$",
    "nu_x": r"$\nu_{\mu},\nu_{\tau}$",
    "nu_mu": r"$\nu_\mu$",
    "nu_tau": r"$\nu_\tau$",
}
# equilibrium.py's palette: blue/orange stays separable under both deuteranopia and greyscale
SPECIES_COLOR = {"nu_e": "#0B4F8A", "nu_x": "#E8820C", "nu_mu": "#E8820C", "nu_tau": "#7F2704"}
EM_COLOR = "k"  # one curve, so it takes the neutral colour; blue/orange stay the SPECIES key
REFERENCE_STYLE = dict(color="k", lw=0.9, ls="--", zorder=0)
# the comoving EM energy density runs 1 -> 1.393, and its asymptote is (11/4)^(1/3) as well:
# rho_end/rho_0 = (2/5.5) (11/4)^(4/3) = (11/4)^(1/3) exactly, in the massless-boundary limit
RHO_EM_YLIM = (0.975, 1.44)
RHO_EM_YREF = (1.0, 1.1, 1.2, 1.3, 1.4)
# nu_e ends near 1.0096, nu_x near 1.004. The top is NOT set by the curves: it is headroom for the
# species key, which has nowhere else to sit (see plot_evolution). The key is sized in POINTS, so
# it claims a bigger share of a shorter panel -- ~31% of this span at AXES_H, and re-checking this
# is the first thing any change to AXES_H needs
RHO_YLIM = (0.9988, 1.0180)
RHO_YREF = (1.000, 1.005, 1.010)
X_TICKS = (1e-2, 1e0, 1e2)  # the march runs 0.01 -> 148
RHO_EM_YLABEL = r"$\rho_\gamma / \rho_{\gamma,0}$"
RHO_YLABEL = r"$\rho_\nu / \rho_{\nu,0}$"
LW = 1.3
# Every key on both pages, so the headroom each panel reserves is one number. Trimmed hard: at
# AXES_H a two-entry box is already ~1/3 of a panel's height and ~2/3 of its width, and both ylims
# below are set by where its lower edge lands. Widening this means re-checking both.
LEGEND_KW = dict(
    frameon=False, handletextpad=0.25, labelspacing=0.15, borderpad=0.1, borderaxespad=0.35
)
HEIGHTS = (1, 1)  # equal panels on both pages: neither row is the other's footnote

# --- page 2 ---------------------------------------------------------------------------------------
Y_XLIM = (0.0, 12.0)  # f is below 1e-4 of its peak past y ~ 11
Y_XLABEL = r"$y$"  # comoving momentum in units of the initial neutrino temperature (a T_nu = 1)
Y_TICKS = (0, 4, 8, 12)
G_YLIM = (0.0, 0.66)  # the equilibrium g peaks at 0.483; the rest is the arm key's headroom
G_YREF = (0.15, 0.30, 0.45)
G_YLABEL = r"$g = y^2 f(y)$"
RATIO_YLIM = (0.9955, 1.0245)
RATIO_YREF = (1.00, 1.01, 1.02)
RATIO_YLABEL = r"$g_\mathrm{spectral} / g_\mathrm{equilib.}$"
EQUI_STYLE = dict(ls="--")
BAND_ALPHA = 0.25
# Akita & Yamaguchi 2005.07047 Fig 2, no-oscillation: the frozen delta f / f at y = 5. Quoted in the
# printed table, NOT drawn -- it is a no-QED number and these arms run qed_order=3, so it is a
# sanity anchor rather than a like-for-like reference.
LIT_DELTA_F = dict(nu_e=1.17, nu_x=0.50, y=5.0)
REPORT_Y = (1.0, 3.0, 5.0, 7.0, 10.0)
# the npz calls the momentum-averaged arm "ansatz"; the figure and the table call it what the
# runs do -- "equilib.", the equilibrium arm -- and this is where the two names meet
ARM_LABEL = dict(spectral="spectral", ansatz="equilib.")

# House style, shared with equilibrium.py / best_collision.py. Needs a LaTeX install with
# mathdesign/Charter; no fallback on purpose, since a silent font substitution would produce a
# figure that no longer matches the rest of the paper.
FONTSIZE = 15
# These two pages and neff_bsm.pdf's first page are meant to be set in ONE ROW, so all three share
# FONTSIZE, figure HEIGHT and the axes' top/bottom -- that is what makes the three axes boxes line up
# and the type identical at equal \includegraphics height. The gutters are given in INCHES and
# divided out rather than as fractions: a fraction rescales the label gutter with the page, so
# narrowing the figure would eat the y-label instead of the x axis.
# Every number below is MEASURED, not guessed: at this width the labels are most of the figure, so
# each gutter is the artist that lands in it plus ~0.02 in. Left = the widest y tick ("1.000", 0.60 in
# from the spine) + the rotated y-label (0.23 in tall). Right = the last x tick ("10^2"), which is
# centred 0.06 in inside the spine and so hangs 0.09 in past it. Re-measure before trimming further:
# ink outside the page is silently clipped, it does not raise.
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
    print(
        f"{meta['exp_name']} seed {meta['seed']} ({meta['run_name']}, {meta['beans_git_sha']}), "
        f"{meta['n_steps']} committed steps"
    )
    print(
        f"processes={meta['processes']} qed_order={meta['qed_order']} "
        f"couplings={meta.get('sin2w', (meta.get('gV'), meta.get('gA')))} "
        f"rtol={meta['rtol']:g} Ns={meta['batchsize']}x{meta['nsamples']}"
    )
    print(f"x: {data['x'][0]:.4g} -> {data['x'][-1]:.4g}   N_eff = {data['neff'][-1]:.5f}")
    print(
        f"T_EM/T0 = {data['T'][-1]:.6f}  vs (11/4)^(1/3) = {T_EM_ASYMPTOTE:.6f} "
        f"({data['T'][-1] - T_EM_ASYMPTOTE:+.2e}; the deficit IS the energy given to the neutrinos)"
    )
    print(
        f"rho_EM/rho_EM,0 = {data['rho_em'][-1]:.6f}  vs (11/4)^(1/3) = {T_EM_ASYMPTOTE:.6f} "
        f"({data['rho_em'][-1] - T_EM_ASYMPTOTE:+.2e}) <- the top panel, the same deficit x4"
    )
    print(f"{'species':>10} {'dofs':>5} {'rho/rho0':>10} {'delta rho':>10} {'literature':>10}")
    for i, name in enumerate(data["species"]):
        ratio = rho[-1, i] / rho0[i]
        lit = LIT_DELTA_RHO.get(name)
        print(
            f"{name:>10} {data['dofs'][i]:>5.0f} {ratio:>10.5f} {100 * (ratio - 1):>9.3f}% "
            f"{'' if lit is None else f'{lit:>10.2f}%'}"
        )
    total = rho[-1].sum() / rho0.sum()
    print(
        f"{'total':>10} {data['dofs'].sum():>5.0f} {total:>10.5f} {100 * (total - 1):>9.3f}% "
        f"{LIT_DELTA_RHO['total']:>10.2f}%"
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


def summarize_spectra(spectra):
    """Console table behind page 2. Read the `spec - ans` row against the N_eff line above it: that
    is the whole page, an ansatz that is right about the observable and wrong about the spectrum."""
    meta, y = spectra["meta"], spectra["y"]
    neff = {t: np.array([m["neff"] for m in meta[t]]) for t in ("spectral", "ansatz")}
    print()
    print(
        f"page 2: {meta['source']} ({meta['beans_git_sha']}), {len(meta['spectral'])} seeds, "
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
                f"(Akita 2005.07047 Fig 2, no-osc/no-QED) vs {got:+.3f}% here"
            )
    print()
    keep = (y >= Y_XLIM[0]) & (y <= Y_XLIM[1])
    for i, name in enumerate(spectra["species"]):
        mean, sd = ratio(spectra, i)
        out = np.mean((mean[keep] < RATIO_YLIM[0]) | (mean[keep] > RATIO_YLIM[1]))
        print(
            f"{name:>8}  drawn ratio [{mean[keep].min():.5f}, {mean[keep].max():.5f}]  "
            f"outside RATIO_YLIM {out:.1%}  max seed sd {sd[keep].max():.1e}"
        )


def plot_spectra(spectra, file):
    """Top: the frozen spectra, both species x both treatments -- five curves that are one curve to
    the eye. Bottom: the only thing that separates them."""
    fig, (ax_g, ax_r) = plt.subplots(
        2, 1, figsize=PAGE, sharex=True, height_ratios=HEIGHTS, gridspec_kw={"hspace": 0.0}
    )
    y = spectra["y"]

    for i, name in enumerate(spectra["species"]):
        color = SPECIES_COLOR.get(name, f"C{i}")
        for tag, style in (("spectral", {}), ("ansatz", EQUI_STYLE)):
            g = y**2 * spectra["f"][tag][:, i, :].mean(axis=0)
            ax_g.plot(y, g, color=color, lw=LW, zorder=3, **style)
    # the two keys are SPLIT across the panels: at this axes width all four entries in one box
    # overrun the spine, and each panel has exactly one box-sized hole. Line style (what the arms
    # are) goes here, where the spectra have decayed; colour (which species) goes in the ratio panel.
    for label, style in (("equilib.", EQUI_STYLE), ("spectral", {})):
        ax_g.plot([], [], color="0.35", lw=LW, label=label, **style)
    ax_g.set_ylim(*G_YLIM)
    ax_g.set_yticks(G_YREF)
    ax_g.set_ylabel(G_YLABEL)
    ax_g.legend(loc="upper right", handlelength=0.9, **LEGEND_KW)

    # 1 is not a fitted level: it is where a momentum-averaged ansatz would be exactly right
    ax_r.axhline(1.0, **REFERENCE_STYLE)
    for i, name in enumerate(spectra["species"]):
        color = SPECIES_COLOR.get(name, f"C{i}")
        mean, sd = ratio(spectra, i)
        ax_r.fill_between(y, mean - sd, mean + sd, color=color, alpha=BAND_ALPHA, lw=0, zorder=2)
        ax_r.plot(y, mean, color=color, lw=LW, zorder=3, label=SPECIES_LABEL.get(name, name))
    ax_r.set_ylim(*RATIO_YLIM)
    ax_r.set_yticks(RATIO_YREF)
    ax_r.set_ylabel(RATIO_YLABEL)
    ax_r.set_xlim(*Y_XLIM)
    ax_r.set_xlabel(Y_XLABEL)
    ax_r.set_xticks(Y_TICKS)  # every other integer collides at this width
    # the hole here is the upper left: both ratios dip through the middle before the tail lifts them
    ax_r.legend(loc="upper left", handlelength=0.9, **LEGEND_KW)
    for axis in (ax_g, ax_r):
        axis.yaxis.set_label_coords(YLABEL_X, 0.5)
    _save(fig, file)


# --- the figure -----------------------------------------------------------------------------------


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

    # ONE curve, no key and no reference. The exactly-decoupled limit used to be drawn here as a
    # dashed line; it is gone because on a panel spanning 1.00 -> 1.44 it lies under the marched
    # curve for the whole march and parts from it by 0.0078 at the very end -- half a line width,
    # unreadable, and it invited the reader to ask about a gap this panel cannot resolve. That gap
    # is not an error in either curve: it IS the energy e+- annihilation gave to the neutrinos, and
    # the bottom panel is that same quantity at forty-fold zoom, where it is the whole story.
    # `summarize` still prints the endpoint against (11/4)^(1/3), and check_entropy_reference still
    # verifies the solver that produced it.
    ax_T.plot(x, data["rho_em"], color=EM_COLOR, lw=LW)
    ax_T.set_ylim(*RHO_EM_YLIM)
    ax_T.set_yticks(RHO_EM_YREF)
    ax_T.set_ylabel(RHO_EM_YLABEL)

    # 1 is not a fitted level: with instantaneous decoupling the comoving density is conserved exactly
    ax_rho.axhline(1.0, **REFERENCE_STYLE)
    for i, name in enumerate(data["species"]):
        ax_rho.plot(
            x,
            rho[:, i] / rho0[i],
            color=SPECIES_COLOR.get(name, "C0"),
            lw=LW,
            label=SPECIES_LABEL.get(name, name),
        )
    ax_rho.set_ylim(*RHO_YLIM)
    ax_rho.set_yticks(RHO_YREF)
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
