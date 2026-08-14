"""neff freeze-out plots, phi4-style file set: pretraining.pdf (pretrain loss + natgrad diagnostics),
stepping.pdf (per-ODE-step diagnostics + closure telemetry pages), results.pdf (money pages -- N_eff(x),
T_EM/T_EM,0(x), y^2 f spectral evolution, n/n0 + e/e0 meters), xdependence.pdf (feature-vs-x pages off
the evaluation walk), and distribution.pdf/density.pdf (three-panel pages vs equilibrium at T_0). Each
page is guarded on its data being present (an em_only Run A produces only the T_EM pages)."""

import math

import numpy as np

from experiments.distribution_plots import plot_three_panel
from experiments.neff.analytic import T_EM_ASYMPTOTE
from experiments.plots import plot_training_metric
from experiments.utils import stepping_refs
from experiments.xdependence_plots import plot_xdependence

_YREF = [1e0, 1e-2, 1e-4, 1e-6]  # grid lines on the log relative-deviation panel

# process display labels by CollisionTerm class name; eval_utils.process_labels joins them onto the
# breakdown's process_keys()
PROC_LABELS_BY_CLASS = {
    "NeutrinoSelfInteraction": r"$\nu\nu \leftrightarrow \nu\nu$",
    "NeutrinoCrossScattering": r"$\nu_\alpha\nu_\beta \leftrightarrow \nu_\alpha\nu_\beta$",
    "NeutrinoFlavourAnnihilation": r"$\nu_\alpha\bar\nu_\alpha \leftrightarrow \nu_\beta\bar\nu_\beta$",
    "NeutrinoElectronScattering": r"$\nu e \leftrightarrow \nu e$",
    "NeutrinoElectronAnnihilation": r"$\nu\bar\nu \leftrightarrow e^+e^-$",
}


def conservation_flags(cfg):
    """(n_conserved, e_conserved) for the SECTOR-SUMMED neutrino moments: the nu-nu sector
    (self, cross, fc-annihilation) conserves both totals (fc-annihilation only redistributes
    between species); nu-e scattering ("sc", "elastic") is elastic, so it moves energy to the EM
    sector (physics, not error) but conserves number; nu nubar <-> e+ e- annihilation moves number."""
    processes = str(cfg.model.processes)
    return processes in ("none", "self", "elastic", "sc"), processes in ("none", "self")


def plotter(cfg, plot_path, plot_dict):
    if cfg.train and plot_dict.get("train_loss"):
        _plot_pretraining(plot_path, plot_dict)
    if plot_dict.get("telemetry") is not None:
        _plot_stepping(cfg, plot_path, plot_dict)
    if plot_dict.get("endpoint_spectra"):
        np.savez(f"{plot_path}/endpoint_spectra.npz", **plot_dict["endpoint_spectra"])
    _plot_results(cfg, plot_path, plot_dict)
    if plot_dict.get("eval_x"):
        _plot_xdependence(cfg, plot_path, plot_dict)
    if plot_dict.get("setpoints"):
        _plot_setpoints(plot_path, plot_dict)


def _plot_pretraining(plot_path, plot_dict):
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(f"{plot_path}/pretraining.pdf") as file:
        plot_training_metric(
            file=file,
            metrics=[plot_dict["train_loss"], plot_dict["val_loss"]],
            xs=[None, plot_dict["val_step"]],
            metric_label="Pretrain loss",
            labels=["train", "val"],
            rightmetric=plot_dict["train_lr"],
            rightlabel="Learning rate",
            logy=True,
        )
        for key, vals in plot_dict.get("train_metrics", {}).items():
            if len(vals):
                plot_training_metric(file=file, metrics=[vals], metric_label=key, labels=[key])


# --- stepping: shared per-ODE-step diagnostics ------------------------------------------------------


def _plot_stepping(cfg, plot_path, plot_dict):
    from matplotlib.backends.backend_pdf import PdfPages

    tel = plot_dict["telemetry"]
    tel.save_npz(f"{plot_path}/telemetry.npz")
    with PdfPages(f"{plot_path}/stepping.pdf") as file:
        tel.plot(file, refs=stepping_refs(cfg))
        _pages_closure(file, plot_dict)


# --- results: the money pages, quantitative legends, ordered by relevance --------------------------


def _plot_results(cfg, plot_path, plot_dict):
    # only open the file if at least one page has data (an eval-only rerun may have none)
    from matplotlib.backends.backend_pdf import PdfPages

    if not (
        plot_dict.get("march_neff")
        or plot_dict.get("em_logx")
        or (plot_dict.get("y2f_snapshots") or {}).get("snaps")
        or plot_dict.get("telemetry") is not None
    ):
        return
    with PdfPages(f"{plot_path}/results.pdf") as file:
        _page_neff(file, plot_dict)
        _page_background(file, plot_dict)
        _page_spectral_evolution(file, plot_dict)
        _page_conservation(file, cfg, plot_dict)


def _page_neff(file, plot_dict):
    # N_eff(x) against 3 (instant decoupling) plus this run's own expected value, which depends on
    # the QED order and on any BSM EM sector -- so the experiment supplies it (neff_expected).
    # em_logx is the committed-step axis (held slots are skipped), so it pairs with march_neff/T_EM.
    import matplotlib.pyplot as plt

    neff = plot_dict.get("march_neff")
    if not neff:
        return
    x = [math.exp(lx) for lx in plot_dict["em_logx"]]
    expected, exp_label = plot_dict.get("neff_expected") or (None, None)
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.set_xscale("log")
    ax.plot(x, neff, "-o", ms=3, color="C0", label=rf"$N_\mathrm{{eff}}$ (final = {neff[-1]:.4f})")
    ax.axhline(3.0, color="k", ls="--", lw=0.5, label="3 (instant decoupling)")
    if expected is not None and expected != 3.0:
        ax.axhline(expected, color="C3", ls=":", lw=1, label=f"{exp_label} -- expected here")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$N_\mathrm{eff}$")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(file, format="pdf", bbox_inches="tight")
    plt.close(fig)


def _page_background(file, plot_dict):
    # Fig. 2 reproduction: T_EM/T_EM,0 vs x with the (11/4)^(1/3) asymptote. When the entropy reference
    # is present (nu-coupling OFF, Runs A/B) overlay it + a relative-deviation panel below; with
    # coupling ON (Run C) the reference is invalid, so plot the main panel alone.
    import matplotlib.pyplot as plt

    if not plot_dict.get("em_logx"):
        return
    x = [math.exp(lx) for lx in plot_dict["em_logx"]]
    ratio = plot_dict["march_T_EM_ratio"]
    T_ref = plot_dict.get("march_T_ref") or []
    T0 = plot_dict["T0"]
    has_ref = len(T_ref) == len(ratio) and len(T_ref) > 0
    if has_ref:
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
    if has_ref:
        ax1.plot(x, [t / T0 for t in T_ref], "k--", lw=1, label="entropy reference")
    # extra equilibrium dofs (the BSM runs) move the asymptote off (11/4)^(1/3), so take the
    # experiment's own entropy-derived value when it ships one
    asym = plot_dict.get("T_EM_asymptote") or T_EM_ASYMPTOTE
    asym_label = (
        rf"$(11/4)^{{1/3}}$ = {asym:.5f} (asymptote)"
        if abs(asym - T_EM_ASYMPTOTE) < 1e-6
        else f"entropy asymptote = {asym:.5f}"
    )
    ax1.axhline(asym, color="C3", ls=":", lw=1, label=asym_label)
    ax1.set_ylabel(r"$T_\mathrm{EM}/T_\mathrm{EM,0}$")
    ax1.legend(frameon=False, fontsize=8, loc=2)

    if has_ref:
        ref_ratio = np.asarray([t / T0 for t in T_ref])
        reldev = np.abs((np.asarray(ratio) - ref_ratio) / ref_ratio)
        ax2.set_yscale("log")
        ax2.plot(x, reldev, "-", color="C0")
        ax2.set_yticks(_YREF)
        for yv in _YREF:
            ax2.axhline(yv, color="k", ls="--", lw=0.5)
        ax2.set_ylim(1e-7, 1e-1)
        ax2.set_ylabel(r"$|T_\mathrm{EM}/T_\mathrm{ref} - 1|$")
        ax2.set_xlabel(r"$x$")
    else:
        ax1.set_xlabel(r"$x$")
    fig.savefig(file, format="pdf", bbox_inches="tight")
    plt.close(fig)


# the fitted quantity g_p = y^2*E^(p-1)*f, per training.g_measure (eta / number / energy)
_G_LABELS = {0: r"$y^2 f(y) / E$", 1: r"$y^2 f(y)$", 2: r"$y^2 E f(y)$"}


def _page_spectral_evolution(file, plot_dict):
    # the learned fitted quantity at a few x overlaid with the x0 equilibrium target: the qualitative
    # spectral-distortion picture (the quantitative one is distribution.pdf's ratio panel)
    import matplotlib.pyplot as plt

    snaps = plot_dict.get("y2f_snapshots") or {}
    if not snaps.get("snaps"):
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
    ax.set_ylabel(_G_LABELS[int(snaps.get("g_power", 1))])
    ax.legend(frameon=False, fontsize=7)
    fig.savefig(file, format="pdf", bbox_inches="tight")
    plt.close(fig)


def _page_conservation(file, cfg, plot_dict):
    # neutrino n/n0 and e/e0 vs x, final values in the legend; committed steps only (held slots
    # restored the old state, plotting them would draw sawteeth at spurious x)
    import matplotlib.pyplot as plt

    tel = plot_dict.get("telemetry")
    steps = []
    if tel is not None:
        held = tel.get("held")
        for i, x in enumerate(tel.clock):
            if held and i < len(held) and held[i]:
                continue
            n, e = tel.get("n_over_n0"), tel.get("e_over_e0")
            if i < len(n) and n[i] is not None:
                steps.append({"x": x, "n_over_n0": n[i], "e_over_e0": e[i]})
    if not steps:
        return
    n_conserved, e_conserved = conservation_flags(cfg)
    x = [s["x"] for s in steps]
    fig, ax = plt.subplots()
    ax.set_xscale("log")
    for key, conserved, base in (
        ("n_over_n0", n_conserved, r"$n/n_0$"),
        ("e_over_e0", e_conserved, r"$e/e_0$"),
    ):
        vals = [s.get(key) for s in steps]
        if any(v is None for v in vals):
            continue
        tag = (
            "conserved: deviation = solver error" if conserved else "not conserved: physics + error"
        )
        ax.plot(x, vals, "-o", ms=2, label=f"{base} (final = {vals[-1]:.4f}; {tag})")
    ax.axhline(1.0, color="k", ls="--", lw=0.5)
    ax.set_xlabel(r"$x$ (freeze-out clock)")
    ax.set_ylabel("neutrino moment / initial value")
    ax.legend(frameon=False, fontsize=7)
    fig.savefig(file, format="pdf", bbox_inches="tight")
    plt.close(fig)


# --- xdependence: feature-vs-x pages off the evaluation walk (plain, no money legends) -------------

_NEFF_LABELS = {
    "n_eff": r"$N_\mathrm{eff}$",
    # species 0 only, against its OWN n(x0)/e(x0). e/e(x0) is not a conservation meter for a
    # neutrino: the heating it measures is the physics of the run. The n label and its guide line
    # are chosen per run from conservation_flags -- see _neff_labels.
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


def _neff_labels(cfg):
    """_NEFF_LABELS plus the n/n(x0) entry, and the hlines to match: whether that ratio is a
    conservation meter is a property of the run, and results.pdf already reads it the same way."""
    n_conserved, _ = conservation_flags(cfg)
    suffix = "conservation" if n_conserved else "not conserved: physics + error"
    labels = dict(_NEFF_LABELS, n_over_n_start=rf"$n_{{\nu_e}} / n_{{\nu_e}}(x_0)$ ({suffix})")
    # heating is the run's physics, so e/e(x0) never gets a unit line
    hlines = {"e_over_e_start": None, "n_over_n_start": 1.0 if n_conserved else None}
    return labels, hlines


def _plot_xdependence(cfg, plot_path, plot_dict):
    from matplotlib.backends.backend_pdf import PdfPages

    x = plot_dict["eval_x"]
    xd = plot_dict.get("xdependence")
    if not x or not xd:
        return
    # the neutrino fitted T vs the EM temperature on one page (the decoupling picture), and the
    # entropy-reference overlay on the T_EM ratio page (Runs A/B; empty when coupling is on)
    overlays = {}
    T_EM = (xd.get("T_EM") or {}).get("mean")
    if T_EM and "temperature" in xd:
        overlays["temperature"] = [(T_EM, dict(color="C1", ls="-", lw=1), r"$T_\mathrm{EM}$")]
    ref = plot_dict.get("eval_T_ref_ratio")
    if ref and len(ref) == len(x):
        overlays["T_EM_ratio"] = [(ref, dict(color="k", ls="--", lw=1), "entropy reference")]
    xd_pages = {k: v for k, v in xd.items() if k != "T_EM"}  # T_EM only overlays the T_nu page
    labels, hlines = _neff_labels(cfg)
    with PdfPages(f"{plot_path}/xdependence.pdf") as file:
        plot_xdependence(
            file,
            x,
            [xd_pages],
            clock_label=r"$x$ (freeze-out clock)",
            log_clock=True,
            feature_order=_NEFF_ORDER,
            labels=labels,
            hlines=hlines,
            overlays=overlays,
        )


def _pages_closure(file, plot_dict):
    # debug closure telemetry (em_closure): (a) EM-solve integration drift rho_EM - [rho_EM,0 + W - Q]
    # (~0 to scheme order), (b) Q_fitted - Q neutrino energy leak (fit's delta rho_nu vs the
    # collision-flux fed to the EM solve), (c) Q_raw - Q Picard non-convergence energy. Committed-step
    # x-axis only (held slots excluded from the accumulation).
    import matplotlib.pyplot as plt

    if not plot_dict.get("em_closure"):
        return
    x = [math.exp(lx) for lx in plot_dict["em_closure_logx"]]
    # one standalone plot per page (matches Telemetry.plot's one-quantity-per-page layout)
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
            "neutrino energy leak: fit's Δρ_ν vs the collision-flux fed to the EM solve",
        ),
        (
            plot_dict.get("q_picard"),
            "C2",
            r"$Q_\mathrm{raw} - Q$",
            "Picard non-convergence energy: live-iterate flux minus the flux the scheme committed",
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
        file.savefig(fig)
        plt.close(fig)


# --- distribution/density: three-panel pages vs equilibrium at T_0 ---------------------------------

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


def _plot_setpoints(plot_path, plot_dict):
    from matplotlib.backends.backend_pdf import PdfPages

    sp = plot_dict["setpoints"]
    with PdfPages(f"{plot_path}/distribution.pdf") as file:
        plot_three_panel(
            file,
            sp,
            learned_key="f_learned",
            true_key="f_true",
            labels=_F_LABELS,
            true_label=r"equilibrium ($T_0$)",
        )
    with PdfPages(f"{plot_path}/density.pdf") as file:
        plot_three_panel(
            file,
            sp,
            learned_key="prob_learned",
            true_key="prob_true",
            labels=_P_LABELS,
            true_label=r"equilibrium ($T_0$)",
            fix_ylim=True,
        )
