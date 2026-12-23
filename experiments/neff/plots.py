"""neff freeze-out plots; every page is guarded on its data, so an em_only run draws T_EM alone."""

import numpy as np

from experiments.plots import (
    F_LABELS,
    P_LABELS,
    decade_guides,
    plot_common,
    plot_setpoints,
    plot_xdependence,
    save_page,
)

PROC_LABELS = {
    "NeutrinoSelfInteraction": r"$\nu\nu \leftrightarrow \nu\nu$",
    "NeutrinoCrossScattering": r"$\nu_\alpha\nu_\beta \leftrightarrow \nu_\alpha\nu_\beta$",
    "NeutrinoFlavourAnnihilation": (
        r"$\nu_\alpha\bar\nu_\alpha \leftrightarrow \nu_\beta\bar\nu_\beta$"
    ),
    "NeutrinoElectronScattering": r"$\nu e \leftrightarrow \nu e$",
    "NeutrinoElectronAnnihilation": r"$\nu\bar\nu \leftrightarrow e^+e^-$",
}


def train_plotter(cfg, plot_path, plot_dict):
    plot_common(cfg, plot_path, plot_dict)
    if plot_dict["endpoint_spectra"]:
        np.savez(f"{plot_path}/endpoint_spectra.npz", **plot_dict["endpoint_spectra"])
    _plot_results(plot_path, plot_dict)
    plot_setpoints(
        plot_path,
        plot_dict["setpoints"],
        [("distribution", "f", F_LABELS, False), ("density", "prob", P_LABELS, True)],
        true_label=r"equilibrium ($T_0$)",
    )


def eval_plotter(cfg, plot_path, plot_dict):
    if plot_dict["eval_x"]:
        _plot_xdependence(plot_path, plot_dict)


def _plot_results(plot_path, plot_dict):
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(f"{plot_path}/results.pdf") as file:
        _page_neff(file, plot_dict)
        _page_background(file, plot_dict)


def _page_neff(file, plot_dict):
    import matplotlib.pyplot as plt

    neff = plot_dict["march_neff"]
    if not neff:
        return
    x = np.exp(plot_dict["march_logx"])
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.set_xscale("log")
    ax.plot(x, neff, "-o", ms=3, color="C0", label=rf"$N_\mathrm{{eff}}$ (final = {neff[-1]:.4f})")
    ax.axhline(3.0, color="k", ls="--", lw=0.5, label="3 (instant decoupling)")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$N_\mathrm{eff}$")
    ax.legend(frameon=False, fontsize=8)
    save_page(fig, file)


def _page_background(file, plot_dict):
    # an em_only run carries the entropy reference, which adds a deviation panel
    import matplotlib.pyplot as plt

    if not plot_dict["march_logx"]:
        return
    x = np.exp(plot_dict["march_logx"])
    ratio = plot_dict["march_T_EM_ratio"]
    T_ref = plot_dict["march_T_ref"]
    if T_ref:
        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(5, 4), sharex=True, gridspec_kw={"height_ratios": [3, 1], "hspace": 0.0}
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
        ref_ratio = np.asarray(T_ref) / plot_dict["T0"]
        ax1.plot(x, ref_ratio, "k--", lw=1, label="entropy reference")
        ax2.set_yscale("log")
        ax2.plot(x, np.abs(np.asarray(ratio) / ref_ratio - 1), "-", color="C0")
        decade_guides(ax2)
        ax2.set_ylim(1e-7, 1e-1)
        ax2.set_ylabel(r"$|T_\mathrm{EM}/T_\mathrm{ref} - 1|$")
    (ax2 if T_ref else ax1).set_xlabel(r"$x$")
    asym = plot_dict["T_EM_asymptote"]
    if np.isfinite(asym):  # nan where entropy is not conserved (neff_reheating's X injection)
        ax1.axhline(asym, color="C3", ls=":", lw=1, label=f"entropy asymptote = {asym:.5f}")
    ax1.set_ylabel(r"$T_\mathrm{EM}/T_\mathrm{EM,0}$")
    ax1.legend(frameon=False, fontsize=8, loc=2)
    save_page(fig, file)


_NEFF_LABELS = {
    "n_eff": r"$N_\mathrm{eff}$",
    "n_over_n_start": r"$n_{\nu_e} / n_{\nu_e}(x_0)$",
    # species 0 against its own e(x0): neutrino heating is physics, so it gets no unit line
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


def _plot_xdependence(plot_path, plot_dict):
    feats = plot_dict["xdependence"][0]  # the walk records nu_e alone
    # T_EM overlays the fitted T_nu page (the decoupling picture), not a page of its own
    overlays = {
        "temperature": (feats["T_EM"]["mean"], dict(color="C1", ls="-", lw=1), r"$T_\mathrm{EM}$")
    }
    plot_xdependence(
        plot_path,
        plot_dict["eval_x"],
        [{k: v for k, v in feats.items() if k != "T_EM"}],
        clock_label=plot_dict["clock_label"],
        log_clock=plot_dict["log_clock"],
        feature_order=_NEFF_ORDER,
        labels=_NEFF_LABELS,
        hlines={"n_over_n_eq": 1.0},
        overlays=overlays,
    )
