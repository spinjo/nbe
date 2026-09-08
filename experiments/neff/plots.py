"""neff freeze-out plots: the shared pretraining/stepping/xdependence/distribution files plus
results.pdf (N_eff, T_EM/T_EM,0, spectral evolution, conservation meters). Every page is guarded on
its data being present, so an em_only run renders the T_EM pages alone."""

import numpy as np

from experiments.distribution_plots import decade_guides, plot_setpoints
from experiments.neff.analytic import T_EM_ASYMPTOTE
from experiments.plots import plot_common, save_page
from experiments.xdependence_plots import plot_xdependence

PROC_LABELS_BY_CLASS = {
    "NeutrinoSelfInteraction": r"$\nu\nu \leftrightarrow \nu\nu$",
    "NeutrinoCrossScattering": r"$\nu_\alpha\nu_\beta \leftrightarrow \nu_\alpha\nu_\beta$",
    "NeutrinoFlavourAnnihilation": r"$\nu_\alpha\bar\nu_\alpha \leftrightarrow \nu_\beta\bar\nu_\beta$",
    "NeutrinoElectronScattering": r"$\nu e \leftrightarrow \nu e$",
    "NeutrinoElectronAnnihilation": r"$\nu\bar\nu \leftrightarrow e^+e^-$",
}


def moments_conserved(cfg):
    """Whether the summed neutrino n and e are conserved: the nu-nu sector keeps both, "all" adds
    nu-e scattering and nu nubar <-> e+e-, which move energy and number to the EM sector."""
    return str(cfg.model.processes) != "all"


_F_LABELS = (
    r"$f(y)$",
    r"$|f_\mathrm{NN} - f_\mathrm{eq}(T_0)|$",
    r"$|f_\mathrm{NN}/f_\mathrm{eq}(T_0)-1|$ (spectral distortion)",
)
_P_LABELS = (
    r"$p(y)$",
    r"$|p_\mathrm{NN} - p_\mathrm{eq}(T_0)|$",
    r"$|p_\mathrm{NN}/p_\mathrm{eq}(T_0)-1|$",
)


def train_plotter(cfg, plot_path, plot_dict):
    plot_common(cfg, plot_path, plot_dict, extra_pages=_pages_closure)
    if plot_dict["endpoint_spectra"]:
        np.savez(f"{plot_path}/endpoint_spectra.npz", **plot_dict["endpoint_spectra"])
    _plot_results(cfg, plot_path, plot_dict)
    if plot_dict["setpoints"]:
        plot_setpoints(
            plot_path,
            plot_dict["setpoints"],
            [
                ("distribution", "f", _F_LABELS, False),
                ("density", "prob", _P_LABELS, True),
            ],
            true_label=r"equilibrium ($T_0$)",
        )


def eval_plotter(cfg, plot_path, plot_dict):
    if plot_dict["eval_x"]:
        _plot_xdependence(cfg, plot_path, plot_dict)


# --- results: the money pages, quantitative legends, ordered by relevance --------------------------


def _plot_results(cfg, plot_path, plot_dict):
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(f"{plot_path}/results.pdf") as file:
        _page_neff(file, plot_dict)
        _page_background(file, plot_dict)
        _page_spectral_evolution(file, plot_dict)
        _page_conservation(file, cfg, plot_dict)


def _page_neff(file, plot_dict):
    # march_logx is the committed-step axis, so it pairs with march_neff; the expected value depends
    # on the QED order and on any BSM EM sector, so the experiment supplies it
    import matplotlib.pyplot as plt

    neff = plot_dict["march_neff"]
    if not neff:
        return
    x = np.exp(plot_dict["march_logx"])
    expected, exp_label = plot_dict["neff_expected"]
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.set_xscale("log")
    ax.plot(x, neff, "-o", ms=3, color="C0", label=rf"$N_\mathrm{{eff}}$ (final = {neff[-1]:.4f})")
    ax.axhline(3.0, color="k", ls="--", lw=0.5, label="3 (instant decoupling)")
    if expected is not None and expected != 3.0:
        ax.axhline(expected, color="C3", ls=":", lw=1, label=f"{exp_label} -- expected here")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$N_\mathrm{eff}$")
    ax.legend(frameon=False, fontsize=8)
    save_page(fig, file)


def _page_background(file, plot_dict):
    # Fig. 2 reproduction. The entropy reference is only recorded with the nu coupling off, where it
    # also earns a relative-deviation panel; with coupling on it is invalid and absent.
    import matplotlib.pyplot as plt

    if not plot_dict["march_logx"]:
        return
    x = np.exp(plot_dict["march_logx"])
    ratio = plot_dict["march_T_EM_ratio"]
    T_ref = plot_dict["march_T_ref"]
    T0 = plot_dict["T0"]
    if T_ref:
        fig, (ax1, ax2) = plt.subplots(
            2,
            1,
            figsize=(5, 4),
            sharex=True,
            gridspec_kw={"height_ratios": [3, 1], "hspace": 0.0},
        )
    else:
        fig, ax1 = plt.subplots(figsize=(5, 3))
    ax1.set_xscale("log")
    ax1.plot(
        x,
        ratio,
        "-o",
        ms=3,
        color="C0",
        label=rf"$T_\mathrm{{EM}}/T_\mathrm{{EM,0}}$ (marched, final = {ratio[-1]:.5f})",
    )
    if T_ref:
        ax1.plot(x, [t / T0 for t in T_ref], "k--", lw=1, label="entropy reference")
    # extra equilibrium dofs (the BSM runs) move the asymptote off (11/4)^(1/3)
    asym = plot_dict["T_EM_asymptote"]
    asym_label = (
        rf"$(11/4)^{{1/3}}$ = {asym:.5f} (asymptote)"
        if abs(asym - T_EM_ASYMPTOTE) < 1e-6
        else f"entropy asymptote = {asym:.5f}"
    )
    ax1.axhline(asym, color="C3", ls=":", lw=1, label=asym_label)
    ax1.set_ylabel(r"$T_\mathrm{EM}/T_\mathrm{EM,0}$")
    ax1.legend(frameon=False, fontsize=8, loc=2)

    if T_ref:
        ref_ratio = np.asarray([t / T0 for t in T_ref])
        reldev = np.abs((np.asarray(ratio) - ref_ratio) / ref_ratio)
        ax2.set_yscale("log")
        ax2.plot(x, reldev, "-", color="C0")
        decade_guides(ax2)
        ax2.set_ylim(1e-7, 1e-1)
        ax2.set_ylabel(r"$|T_\mathrm{EM}/T_\mathrm{ref} - 1|$")
        ax2.set_xlabel(r"$x$")
    else:
        ax1.set_xlabel(r"$x$")
    save_page(fig, file)


# the fitted quantity g_p = y^2*E^(p-1)*f, per training.g_measure
_G_LABELS = {0: r"$y^2 f(y) / E$", 1: r"$y^2 f(y)$", 2: r"$y^2 E f(y)$"}


def _page_spectral_evolution(file, plot_dict):
    # the qualitative spectral-distortion picture; distribution.pdf's ratio panel is quantitative
    import matplotlib.pyplot as plt

    snaps = plot_dict["y2f_snapshots"]
    if not snaps:
        return
    y = np.asarray(snaps["y"])
    cmap = plt.get_cmap("viridis")
    items = sorted(snaps["snaps"].items())
    fig, ax = plt.subplots()
    ax.set_xscale("log")
    for i, (x, g) in enumerate(items):
        ax.plot(y, np.asarray(g), color=cmap(i / max(len(items) - 1, 1)), label=f"x = {x:.2e}")
    ax.plot(y, np.asarray(snaps["equilibrium"]), "k--", label="equilibrium (x0)")
    ax.set_xlabel(r"$y$")
    ax.set_ylabel(_G_LABELS[int(snaps["g_power"])])
    ax.legend(frameon=False, fontsize=7)
    save_page(fig, file)


def _page_conservation(file, cfg, plot_dict):
    import matplotlib.pyplot as plt

    tel = plot_dict["telemetry"]
    n_curve = tel.step.get("n_over_n0")  # an em_only run marches no neutrino and records neither
    if not n_curve:
        return
    # held slots restored the old state, so drawing them would put sawteeth at spurious x
    rows = [
        (x, n, e)
        for x, n, e, held in zip(
            tel.clock, n_curve, tel.step["e_over_e0"], tel.step["held"], strict=True
        )
        if not held and n is not None and e is not None
    ]
    if not rows:
        return
    tag = (
        "conserved: deviation = solver error"
        if moments_conserved(cfg)
        else "not conserved: physics + error"
    )
    x, n_vals, e_vals = (list(column) for column in zip(*rows, strict=True))
    fig, ax = plt.subplots()
    ax.set_xscale("log")
    for vals, base in ((n_vals, r"$n/n_0$"), (e_vals, r"$e/e_0$")):
        ax.plot(x, vals, "-o", ms=2, label=f"{base} (final = {vals[-1]:.4f}; {tag})")
    ax.axhline(1.0, color="k", ls="--", lw=0.5)
    ax.set_xlabel(r"$x$ (freeze-out clock)")
    ax.set_ylabel("neutrino moment / initial value")
    ax.legend(frameon=False, fontsize=7)
    save_page(fig, file)


# --- xdependence: feature-vs-x pages off the evaluation walk (plain, no money legends) -------------

_NEFF_LABELS = {
    "n_eff": r"$N_\mathrm{eff}$",
    # species 0 only, against its own n(x0)/e(x0). e/e(x0) is not a conservation meter for a
    # neutrino: the heating it measures is the physics of the run, so it never gets a unit line.
    "e_over_e_start": r"$e_{\nu_e} / e_{\nu_e}(x_0)$ (heating)",
    "T_EM_ratio": r"$T_\mathrm{EM}/T_\mathrm{EM,0}$",
    "rho_gamma": r"$\rho_\gamma$",
    "temperature": r"$T_{\nu,\mathrm{fit}}$ (spectral $\Phi$ fit)",
}
_NEFF_ORDER = [
    "n_eff",
    "T_EM_ratio",
    "temperature",
    "n_over_n_start",
    "e_over_e_start",
    "n_over_n_eq",
    "coll_over_h",
    "gain_over_h",
    "loss_over_h",
    "chem_potential",
    "n",
    "n_eq",
    "energy_density",
    "rho_gamma",
    "eta_density",
    "pressure_density",
    "hubble",
]


def _plot_xdependence(cfg, plot_path, plot_dict):
    x = plot_dict["eval_x"]
    feats = plot_dict["xdependence"][0]  # the walk records nu_e alone; the others have no curves
    # the neutrino fitted T against the EM temperature on one page (the decoupling picture), and the
    # entropy-reference overlay on the T_EM ratio page (empty when the coupling is on)
    overlays = {}
    T_EM = (feats.get("T_EM") or {}).get("mean")
    if T_EM and "temperature" in feats:
        overlays["temperature"] = [(T_EM, dict(color="C1", ls="-", lw=1), r"$T_\mathrm{EM}$")]
    ref = plot_dict["eval_T_ref_ratio"]
    if ref and len(ref) == len(x):
        overlays["T_EM_ratio"] = [(ref, dict(color="k", ls="--", lw=1), "entropy reference")]
    conserved = moments_conserved(cfg)
    suffix = "conservation" if conserved else "not conserved: physics + error"
    labels = dict(_NEFF_LABELS, n_over_n_start=rf"$n_{{\nu_e}} / n_{{\nu_e}}(x_0)$ ({suffix})")
    plot_xdependence(
        plot_path,
        x,
        [{k: v for k, v in feats.items() if k != "T_EM"}],  # T_EM only overlays the T_nu page
        clock_label=plot_dict["clock_label"],
        log_clock=plot_dict["log_clock"],
        feature_order=_NEFF_ORDER,
        labels=labels,
        hlines={"e_over_e_start": None, "n_over_n_start": 1.0 if conserved else None},
        overlays=overlays,
    )


def _pages_closure(file, plot_dict):
    # debug closure telemetry, both prior averages over the condition batch (the stepper's
    # drift_E_spread carries the per-row structure), on the committed-step axis
    import matplotlib.pyplot as plt

    if not plot_dict["em_closure"]:
        return
    x = np.exp(plot_dict["em_closure_logx"])
    for y, color, ylabel, subtitle in (
        (
            plot_dict["em_closure"],
            "C0",
            r"$\rho_\mathrm{EM} - [\rho_\mathrm{EM,0} + W - Q]$",
            "EM-solve integration drift (~0 to scheme order)",
        ),
        (
            plot_dict["q_leak"],
            "C1",
            r"$Q_\mathrm{fitted} - Q$",
            "neutrino energy leak: the trapezoid meter's own discretization of the transfer the "
            "scheme moved",
        ),
    ):
        if not y:
            continue
        fig, ax = plt.subplots(figsize=(7.0, 4.0))
        ax.set_xscale("log")
        ax.grid(True, which="major", alpha=0.25)
        ax.axhline(0.0, color="k", ls="--", lw=0.5)
        ax.plot(x, y, "-", lw=1.4, color=color)
        ax.set_ylabel(ylabel)
        ax.set_xlabel(r"$x$")
        fig.suptitle("EM closure", fontsize=12, fontweight="bold")
        ax.set_title(subtitle, fontsize=9)
        fig.tight_layout()
        save_page(fig, file)
