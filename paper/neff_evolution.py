"""Neutrino decoupling: the two effects that set N_eff, on one clock.

Top: the EM sector's comoving temperature. e+e- annihilation dumps the electrons' entropy into the
photons alone, so T_EM/T_EM,0 rises to (11/4)^(1/3) -- a 40% effect, and the same curve to the eye
whether the neutrinos are still coupled or not (dashed: the decoupled limit, exact entropy
conservation, derived here from the initial condition and no solver output).

Bottom: the same march, forty-fold zoomed, on the comoving neutrino energy density. Decoupling is not
instantaneous -- annihilation starts while the weak rates are still marginally alive -- so a sliver
of that entropy leaks into the neutrinos instead: rho_nu/rho_nu,0 leaves 1 exactly where the top
panel turns over, and nu_e (charged- plus neutral-current) takes more than twice what nu_mu,tau
(neutral-current only) does. That ~0.5% excess IS N_eff - 3; the dashed line at 1 is the
instantaneous-decoupling idealization, i.e. N_eff = 3.

Reads this directory's neff_evolution.npz (see experiments/neff/export.py) and writes
neff_evolution.pdf. No run script, but the npz is one command -- a reduced-budget march reproduces the
production endpoint to ~1e-5 in N_eff (paper/README.md quotes the comparison), so
  venv/bin/python run.py --config-name=neff_runC exp_type=neff seed=0 run_name=paper_ph \
      save_source=false evaluate=false plot=false training.iterations=400 \
      training.batchsize=300 collision.nsamples=128 evolution.error_norm.rtol=1e-3 \
      evaluation.march_npz_dir=paper evaluation.march_npz_name=neff_evolution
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

T_EM_ASYMPTOTE = (11.0 / 4.0) ** (1.0 / 3.0)  # 1.401017..., the ideal-gas entropy-transfer limit
PHOTON_DOFS = 2.0
Y_MAX = 200.0  # y^2 f is below 1e-60 of the peak here at any T on this march
QUAD = dict(limit=400, epsabs=1e-13, epsrel=1e-13)
N_REF = 160  # log-spaced points for the reference curve; it is smooth, the march grid is not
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
TOTAL_COLOR = "0.35"
T_COLOR = "#0B4F8A"
REFERENCE_STYLE = dict(color="k", lw=0.9, ls="--", zorder=0)
ASYMPTOTE_STYLE = dict(color="0.55", lw=0.8, ls=":", zorder=0)
T_YLIM = (0.975, 1.44)  # the curve runs from 1 to (11/4)^(1/3); anything wider is dead space
T_YREF = (1.0, 1.1, 1.2, 1.3, 1.4)
RHO_YLIM = (0.9988, 1.0108)  # nu_e ends near 1.009, nu_x near 1.004
RHO_YREF = (1.000, 1.005, 1.010)
T_YLABEL = r"$T_\mathrm{EM} / T_{\mathrm{EM},0}$"
RHO_YLABEL = r"$\rho_\nu / \rho_{\nu,0}$"
LW = 1.3
YLABEL_X = -0.17  # best_evolution.py's, so the two figures' y-labels sit on the same line
HEIGHTS = (1.5, 1)  # the zoom panel needs room; the top one only has to show the turnover

# House style, shared with equilibrium.py / best_collision.py. Needs a LaTeX install with
# mathdesign/Charter; no fallback on purpose, since a silent font substitution would produce a
# figure that no longer matches the rest of the paper.
FONTSIZE = 15
# best_evolution.py's PAGE/MARGINS verbatim, so the two pages are identical rectangles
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


# --- the decoupled limit: T_EM(x) from comoving entropy conservation ------------------------------


def _fermi_rho_P(T, m, dofs):
    """(rho, P) of an ideal Fermi gas at zero chemical potential, in beans' dofs/(2 pi^2) measure."""

    def f(y):
        return 1.0 / (np.exp(np.minimum(np.sqrt(y * y + m * m) / T, 700.0)) + 1.0)

    rho = quad(lambda y: y * y * np.sqrt(y * y + m * m) * f(y), 0.0, Y_MAX, **QUAD)[0]
    P = quad(lambda y: y**4 / (3 * np.sqrt(y * y + m * m)) * f(y), 0.0, Y_MAX, **QUAD)[0]
    return dofs / (2 * np.pi**2) * rho, dofs / (2 * np.pi**2) * P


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


def reference_curve(meta, x_lo, x_hi):
    """The decoupled limit on its own log-spaced grid (it is smooth; the march grid is not), with the
    solver checked against (11/4)^(1/3) from a deep start first."""
    kw = dict(me_over_mass0=meta["me"] / meta["mass0"], dofs_e=meta["dofs_e"], T0=1.0)
    check = em_temperature(CHECK_X, x0=CHECK_X0, **kw)
    if abs(check - T_EM_ASYMPTOTE) > ASYMPTOTE_TOL:
        raise SystemExit(
            f"entropy reference gives {check:.10f} at x={CHECK_X:g} from x0={CHECK_X0:g}, "
            f"expected (11/4)^(1/3) = {T_EM_ASYMPTOTE:.10f}"
        )
    # T0 = 1 above, so the root-find already returns the ratio the panel plots
    x = np.geomspace(x_lo, x_hi, N_REF)
    return x, np.array([em_temperature(xi, x0=x_lo, **kw) for xi in x])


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
        f"processes={meta['processes']} qed_order={meta['qed_order']} sin2w={meta['sin2w']} "
        f"rtol={meta['rtol']:g} Ns={meta['batchsize']}x{meta['nsamples']}"
    )
    print(f"x: {data['x'][0]:.4g} -> {data['x'][-1]:.4g}   N_eff = {data['neff'][-1]:.5f}")
    print(
        f"T_EM/T0 = {data['T'][-1]:.6f}  vs (11/4)^(1/3) = {T_EM_ASYMPTOTE:.6f} "
        f"({data['T'][-1] - T_EM_ASYMPTOTE:+.2e}; the deficit IS the energy given to the neutrinos)"
    )
    print(f"{'species':>10} {'dofs':>5} {'rho/rho0':>10} {'delta rho':>10} {'literature':>11}")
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

    # drawn marched-first so the legend reads data, reference, asymptote; the styles' zorder keeps the
    # two references behind the curve regardless
    x_ref, T_ref = reference_curve(data["meta"], x[0], x[-1])
    ax_T.plot(x, data["T"], color=T_COLOR, lw=LW, label="marched")
    ax_T.plot(x_ref, T_ref, **REFERENCE_STYLE, label="decoupled limit")
    ax_T.axhline(T_EM_ASYMPTOTE, **ASYMPTOTE_STYLE, label=r"$(11/4)^{1/3}$")
    ax_T.set_ylim(*T_YLIM)
    ax_T.set_yticks(T_YREF)
    ax_T.set_ylabel(T_YLABEL)
    ax_T.legend(
        loc="upper left",
        frameon=False,
        handlelength=1.2,
        handletextpad=0.4,
        labelspacing=0.2,
        borderpad=0.2,
        borderaxespad=0.6,
    )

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
    ax_rho.plot(x, rho.sum(axis=1) / rho0.sum(), color=TOTAL_COLOR, lw=LW, ls="-.", label="total")
    ax_rho.set_ylim(*RHO_YLIM)
    ax_rho.set_yticks(RHO_YREF)
    ax_rho.set_ylabel(RHO_YLABEL)
    ax_rho.legend(
        loc="upper left",
        frameon=False,
        handlelength=1.4,
        handletextpad=0.4,
        labelspacing=0.2,
        borderpad=0.2,
        borderaxespad=0.6,
    )

    ax_rho.set_xscale("log")
    ax_rho.set_xlim(x[0], x[-1])
    ax_rho.set_xlabel(r"$x = m_e a$")
    for axis in (ax_T, ax_rho):
        axis.yaxis.set_label_coords(YLABEL_X, 0.5)
    _save(fig, file)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=os.path.join(HERE, NPZ_NAME))
    ap.add_argument("--out-dir", default=HERE)
    args = ap.parse_args()

    data = load(args.npz)
    check_consistency(data)
    summarize(data)

    path = os.path.join(args.out_dir, "neff_evolution.pdf")
    with PdfPages(path) as file:
        plot_evolution(data, file)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
