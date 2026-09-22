"""Neutrino decoupling and N_eff: reads neff_evolution/, writes neff_evolution.pdf."""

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
from style import page, save, use_house_style  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
NPZ_NAME = "neff_evolution.npz"
SPECTRA_NPZ_NAME = "neff_spectra.npz"

T_EM_ASYMPTOTE = (11.0 / 4.0) ** (1.0 / 3.0)
PHOTON_DOFS = 2.0
Y_MAX = 200.0
QUAD = dict(limit=400, epsabs=1e-13, epsrel=1e-13)
CHECK_X0, CHECK_X, ASYMPTOTE_TOL = 1e-5, 1e3, 1e-8
LIT_Z = dict(nu_e=1.00175, nu_mu=1.00132, nu_tau=1.00130)
LIT_NEFF = 3.04397

SPECIES_LABEL = {
    "nu_e": r"$\nu_e$",
    "nu_x": r"$\nu_{\mu},\nu_{\tau}$",
    "nu_mu": r"$\nu_\mu$",
    "nu_tau": r"$\nu_\tau$",
}
SPECIES_COLOR = {
    "nu_e": "#0B4F8A",
    "nu_mu": "#3D996B",
    "nu_tau": "#E8820C",
    "nu_x": "#3D996B",
}
SPECIES_STYLE = {
    "nu_mu": dict(ls=(0, (3.0, 1.5))),
    "nu_x": dict(ls=(0, (3.0, 1.5))),
    "nu_tau": dict(ls=(0, (3.4, 1.4, 0.8, 1.4))),
}
EM_COLOR = "k"
REFERENCE_STYLE = dict(color="k", lw=0.9, ls="--", zorder=0)
RHO_EM_YLIM = (0.975, 1.44)
RHO_EM_YREF = (1.0, 1.1, 1.2, 1.3, 1.4)
RHO_YLIM = (0.9995, 1.0085)
RHO_YREF = (1.000, 1.002, 1.004, 1.006)
X_TICKS = (1e-2, 1e0, 1e2)
RHO_EM_YLABEL = r"$\rho_\mathrm{EM} / \rho_{\mathrm{EM},0}$"
RHO_YLABEL = r"$\rho_\nu / \rho_{\nu,0}$"
LW = 1.3
LEGEND_KW = dict(
    frameon=False, handletextpad=0.25, labelspacing=0.15, borderpad=0.1, borderaxespad=0.35
)
HEIGHTS = (1, 1)

Y_XLIM = (0.0, 12.0)
Y_XLABEL = r"$y$"
Y_TICKS = (0, 4, 8, 12)
G_YLIM = (0.0, 0.53)
G_YREF = (0.15, 0.30, 0.45)
G_YLABEL = r"$g = y^2 f(y)$"
RATIO_YLIM = (0.9980, 1.0170)
RATIO_YREF = (1.000, 1.005, 1.010, 1.015)
RATIO_YLABEL = r"$g_\mathrm{spectral} / g_\mathrm{equilib.}$"
BAND_ALPHA = 0.25
LIT_DELTA_F = dict(nu_e=1.17, nu_x=0.50, nu_mu=0.50, nu_tau=0.50, y=5.0)
CROSS_PAGE_ATOL = 5e-5
REPORT_Y = (1.0, 3.0, 5.0, 7.0, 10.0)
ARM_LABEL = dict(spectral="spectral", ansatz="equilib.")

# House style (style.py); set in one row with neff_bsm.py. Needs LaTeX mathdesign/Charter, no
# fallback.
FONTSIZE = 15
AXES_W = 1.48
GUTTER = (0.88, 0.13)
YLABEL_IN = 0.64
PAGE, MARGINS = page(AXES_W, GUTTER)
YLABEL_X = -YLABEL_IN / AXES_W
use_house_style(FONTSIZE)


def _fermi_rho_P(T, m, dofs):
    """(rho, P) of an ideal Fermi gas at mu=0, in beans' dofs/(2 pi^2) measure."""

    def f(y):
        return 1.0 / (np.exp(np.minimum(np.sqrt(y * y + m * m) / T, 700.0)) + 1.0)

    rho = quad(lambda y: y * y * np.sqrt(y * y + m * m) * f(y), 0.0, Y_MAX, **QUAD)[0]
    P = quad(lambda y: y**4 / (3 * np.sqrt(y * y + m * m)) * f(y), 0.0, Y_MAX, **QUAD)[0]
    return dofs / (2 * np.pi**2) * rho, dofs / (2 * np.pi**2) * P


def em_energy(T, m, dofs_e):
    """Comoving EM energy density: photon (massless) plus electron/positron."""
    rho_e, _ = _fermi_rho_P(T, m, dofs_e)
    return rho_e + PHOTON_DOFS * np.pi**2 / 30 * T**4


def em_energy_ratio(x, T, meta):
    """rho_EM(x) / rho_EM(x[0]) off a marched (or reference) T_EM curve."""
    mr, dofs_e = meta["me"] / meta["mass0"], meta["dofs_e"]
    rho = np.array([em_energy(t, xi * mr, dofs_e) for xi, t in zip(x, T, strict=True)])
    return rho / em_energy(1.0, x[0] * mr, dofs_e)


def em_entropy(T, m, dofs_e):
    """Comoving EM entropy density s = (rho + P)/T, photon (massless) + electron/positron."""
    rho_e, P_e = _fermi_rho_P(T, m, dofs_e)
    rho_g = PHOTON_DOFS * np.pi**2 / 30 * T**4
    return (rho_e + P_e + rho_g + rho_g / 3) / T


def em_temperature(x, *, x0, me_over_mass0, dofs_e, T0=1.0):
    """T_EM(x) with the neutrinos exactly decoupled, via s(T, m_e(x)) = s(T0, m_e(x0))."""
    S0 = em_entropy(T0, x0 * me_over_mass0, dofs_e)

    def residual(T):
        return em_entropy(T, x * me_over_mass0, dofs_e) - S0

    if residual(T0) >= 0.0:  # x == x0: T == T0 exactly
        return T0
    return brentq(residual, T0, 1.5 * T0, xtol=1e-14, rtol=8.9e-16)


def check_entropy_reference(meta):
    """Check the exactly-decoupled EM sector against the textbook (11/4)^(1/3) asymptote."""
    kw = dict(me_over_mass0=meta["me"] / meta["mass0"], dofs_e=meta["dofs_e"], T0=1.0)
    check = em_temperature(CHECK_X, x0=CHECK_X0, **kw)
    if abs(check - T_EM_ASYMPTOTE) > ASYMPTOTE_TOL:
        raise SystemExit(
            f"entropy reference gives {check:.10f} at x={CHECK_X:g} from x0={CHECK_X0:g}, "
            f"expected (11/4)^(1/3) = {T_EM_ASYMPTOTE:.10f}"
        )


def load(path):
    d = np.load(path)
    meta = json.loads(str(d["meta"]))
    missing = {"neff", "rho_nu", "rho_nu0"} - set(d.files)
    if missing:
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
    """Fail fast unless the coupling is on and the march reached its asymptote."""
    meta = data["meta"]
    check_entropy_reference(meta)
    if not meta["coupling"]:
        raise SystemExit("coupling is off: the neutrinos cannot heat, so the bottom panel is empty")
    n_steps, n_species = len(data["x"]), len(data["species"])
    if data["rho"].shape != (n_steps, n_species):
        raise SystemExit(f"rho_nu: shape {data['rho'].shape} is not ({n_steps}, {n_species})")
    if np.any(np.diff(data["x"]) <= 0.0):
        raise SystemExit("x is not strictly increasing: held slots leaked into the curves")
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
    """Console table behind the figure, comparing the march's endpoint heating to the literature."""
    meta, rho, rho0 = data["meta"], data["rho"], data["rho0"]
    seeds = meta.get("seeds")
    print(
        f"{meta['exp_name']} seed {meta['seed']} ({meta['run_name']}, {meta['beans_git_sha']}), "
        f"{len(data['x'])} committed steps"
        + ("" if seeds is None or len(seeds) < 2 else f" -- the drawn curves; {len(seeds)} seeds")
    )
    print(
        f"processes={meta['processes']} qed_order={meta['qed_order']} "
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
    if meta["qed_order"] == 3:
        print(
            "  both references are the IDEAL-gas limit and this march runs qed_order=3: -1.11e-3 "
            "of the T_EM gap is the QED equation of state, the rest the neutrinos"
        )
    if seeds is not None and len(seeds) > 1:
        neff = np.array([sd["neff"] for sd in seeds])
        print(
            f"N_eff = {neff.mean():.6f} +/- {neff.std(ddof=1):.6f} over {len(seeds)} seeds "
            f"({[sd['seed'] for sd in seeds]}) vs {LIT_NEFF:.5f} ({neff.mean() - LIT_NEFF:+.2e})"
        )
    else:
        n = data["neff"][-1]
        print(f"N_eff = {n:.6f} vs {LIT_NEFF:.5f} ({n - LIT_NEFF:+.2e})")
    ens = None if seeds is None or len(seeds) < 2 else np.array([sd["rho_ratio"] for sd in seeds])
    print(
        f"{'species':>10} {'dofs':>5} {'rho/rho0':>10} {'' if ens is None else 'seed sd':>9} "
        f"{'delta rho':>10} {'z':>9} {'z (FPV)':>9}"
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
            f"the flavour curves are anchored on the first committed step, where the neutrinos "
            f"have already taken {slip:.1e} of their {total - 1:.1e} (see "
            f"scripts/neff_evolution_drop.py)"
        )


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
    """Check that the two arms share a grid, seed ensemble, and differ only in neutrino_fd."""
    y = spectra["y"]
    if np.any(np.diff(y) <= 0.0):
        raise SystemExit("spectra: y is not strictly increasing")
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
    for key in ("processes", "logx_max"):
        if spectra["meta"][key] != data["meta"][key]:
            raise SystemExit(
                f"spectra: {key}={spectra['meta'][key]!r} but page 1 has {data['meta'][key]!r} -- "
                "page 2 is supposed to resolve page 1's own march window"
            )
    if spectra["species"] != data["species"]:
        raise SystemExit(f"spectra: species {spectra['species']} != page 1's {data['species']}")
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


def _mean_sd(r):
    """Seed mean and seed sd over axis 0; the sd is None for a single seed."""
    return r.mean(axis=0), (r.std(axis=0, ddof=1) if len(r) > 1 else None)


def deviation(spectra, tag, i):
    """Species i's percent departure from the boundary equilibrium: seed mean and seed sd."""
    return _mean_sd(100.0 * (spectra["f"][tag][:, i, :] / spectra["f_eq"] - 1.0))


def ratio(spectra, i):
    """Species i's spectral/equilibrium ratio (the drawn curve) as seed mean and seed sd."""
    return _mean_sd(spectra["f"]["spectral"][:, i, :] / spectra["f"]["ansatz"][:, i, :])


def sha_note(meta):
    """The pair's git-sha provenance, naming both trees when the two arms differ."""
    ansatz = meta.get("beans_git_sha_ansatz", meta["beans_git_sha"])
    if ansatz == meta["beans_git_sha"]:
        return meta["beans_git_sha"]
    return f"{meta['beans_git_sha']} spectral / {ansatz} ansatz"


def summarize_spectra(spectra):
    """Console table behind page 2, comparing the spectral and equilibrium-ansatz arms."""
    meta, y = spectra["meta"], spectra["y"]
    neff = {t: np.array([m["neff"] for m in meta[t]]) for t in ("spectral", "ansatz")}
    print()
    print(
        f"page 2: {meta['source']} ({sha_note(meta)}), {len(meta['spectral'])} seed(s), "
        f"qed_order={meta['qed_order']} processes={meta['processes']} logx_max={meta['logx_max']}"
    )
    many = len(neff["ansatz"]) > 1
    for tag in ("spectral", "ansatz"):
        v = neff[tag]
        seeds = [m["seed"] for m in meta[tag]]
        sd = f" +/- {v.std(ddof=1):.6f}" if many else ""
        print(f"  N_eff {ARM_LABEL[tag]:<9} {v.mean():.6f}{sd}  (seeds {seeds})")
    d = neff["spectral"].mean() - neff["ansatz"].mean()
    sd = np.hypot(neff["spectral"].std(ddof=1), neff["ansatz"].std(ddof=1)) if many else None
    err = "" if sd is None else f" +/- {sd / np.sqrt(len(neff['ansatz'])):.6f}"
    print(
        f"  N_eff spectral - equilib. = {d:+.6f}{err}"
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
        if sd is None:
            continue
        lo_b, hi_b = (mean - sd)[keep], (mean + sd)[keep]
        out = np.mean((lo_b < RATIO_YLIM[0]) | (hi_b > RATIO_YLIM[1]))
        print(
            f"{name:>8}  drawn band [{lo_b.min():.5f}, {hi_b.max():.5f}]  "
            f"outside RATIO_YLIM {out:.1%}  max seed sd {sd[keep].max():.1e}"
        )


def plot_spectra(spectra, file):
    """Page 2: top panel the frozen spectra per species, bottom their spectral/ansatz ratio."""
    fig, (ax_g, ax_r) = plt.subplots(
        2, 1, figsize=PAGE, sharex=True, height_ratios=HEIGHTS, gridspec_kw={"hspace": 0.0}
    )
    y = spectra["y"]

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
    ax_g.legend(loc="upper right", handlelength=1.6, **LEGEND_KW)

    ax_r.axhline(1.0, **REFERENCE_STYLE)
    for i, name in enumerate(spectra["species"]):
        color = SPECIES_COLOR.get(name, f"C{i}")
        mean, sd = ratio(spectra, i)
        if sd is not None:
            ax_r.fill_between(
                y, mean - sd, mean + sd, color=color, alpha=BAND_ALPHA, lw=0, zorder=2
            )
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
    ax_r.set_xticks(Y_TICKS)
    for axis in (ax_g, ax_r):
        axis.yaxis.set_label_coords(YLABEL_X, 0.5)
    save(fig, file, MARGINS)


def _set_y(ax, ylim, ticks):
    """Set a panel's y range/ticks; a FixedLocator tick outside range would silently widen it."""
    lo, hi = ylim
    outside = [t for t in ticks if not lo <= t <= hi]
    if outside:
        raise SystemExit(
            f"y ticks {outside} fall outside ylim {ylim} -- they would widen the panel"
        )
    ax.set_ylim(lo, hi)
    ax.set_yticks(ticks)


def _check_key_clearance(fig, ax, x, curves, floor=0.02):
    """Verify the legend clears the curves under their own x-range, not the global maximum."""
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


def plot_evolution(data, file):
    fig, (ax_T, ax_rho) = plt.subplots(
        2, 1, figsize=PAGE, sharex=True, height_ratios=HEIGHTS, gridspec_kw={"hspace": 0.0}
    )
    x, rho, rho0 = data["x"], data["rho"], data["rho0"]

    ax_T.plot(x, data["rho_em"], color=EM_COLOR, lw=LW)
    _set_y(ax_T, RHO_EM_YLIM, RHO_EM_YREF)
    ax_T.set_ylabel(RHO_EM_YLABEL)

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
    ax_rho.legend(loc="upper left", handlelength=0.9, **LEGEND_KW)

    ax_rho.set_xscale("log")
    ax_rho.set_xlim(x[0], x[-1])
    ax_rho.set_xticks(X_TICKS)
    ax_rho.set_xlabel(r"$x$")
    for axis in (ax_T, ax_rho):
        axis.yaxis.set_label_coords(YLABEL_X, 0.5)
    _check_key_clearance(fig, ax_rho, x, rho / rho0)
    save(fig, file, MARGINS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=os.path.join(HERE, "neff_evolution", NPZ_NAME))
    ap.add_argument("--spectra-npz", default=os.path.join(HERE, "neff_evolution", SPECTRA_NPZ_NAME))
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
