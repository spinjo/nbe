"""Neutrino decoupling: rho_EM and the flavour energies rho_nu over x (page 1), and the frozen flavour
spectra with their ratio to the equilibrium-ansatz run (page 2). Reads neff_evolution/, writes
neff_evolution.pdf.
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from scipy.integrate import quad  # noqa: E402
from style import page, save, use_house_style  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

PHOTON_DOFS = 2.0
Y_MAX = 200.0
QUAD = dict(limit=400, epsabs=1e-13, epsrel=1e-13)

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

# set in one row with neff_thermalscalar.py
FONTSIZE = 15
AXES_W = 1.48
GUTTER = (0.88, 0.13)
YLABEL_IN = 0.64
PAGE, MARGINS = page(AXES_W, GUTTER)
YLABEL_X = -YLABEL_IN / AXES_W
use_house_style(FONTSIZE)


def _fermi_rho_P(T, m, dofs):
    """(rho, P) of an ideal Fermi gas at mu = 0."""

    def f(y):
        return 1.0 / (np.exp(np.minimum(np.sqrt(y * y + m * m) / T, 700.0)) + 1.0)

    rho = quad(lambda y: y * y * np.sqrt(y * y + m * m) * f(y), 0.0, Y_MAX, **QUAD)[0]
    P = quad(lambda y: y**4 / (3 * np.sqrt(y * y + m * m)) * f(y), 0.0, Y_MAX, **QUAD)[0]
    return dofs / (2 * np.pi**2) * rho, dofs / (2 * np.pi**2) * P


def em_energy(T, m, dofs_e):
    """Comoving EM energy density, photons plus e+-."""
    rho_e, _ = _fermi_rho_P(T, m, dofs_e)
    return rho_e + PHOTON_DOFS * np.pi**2 / 30 * T**4


def em_energy_ratio(x, T, meta):
    """rho_EM(x) / rho_EM(x[0]) from the marched T_EM."""
    mr, dofs_e = meta["me"] / meta["mass0"], meta["dofs_e"]
    rho = np.array([em_energy(t, xi * mr, dofs_e) for xi, t in zip(x, T, strict=True)])
    return rho / em_energy(1.0, x[0] * mr, dofs_e)


def load(path):
    d = np.load(path)
    meta = json.loads(str(d["meta"]))
    return dict(
        x=d["x"],
        rho_em=em_energy_ratio(d["x"], d["T_EM_over_T0"], meta),
        rho=d["rho_nu"],
        rho0=d["rho_nu0"],
        species=meta["species"],
    )


def load_spectra(path):
    d = np.load(path)
    meta = json.loads(str(d["meta"]))
    return dict(
        y=d["y"],
        f=dict(spectral=d["f_spectral"], ansatz=d["f_ansatz"]),  # (species, y)
        species=meta["species"],
    )


def plot_spectra(spectra, file):
    fig, (ax_g, ax_r) = plt.subplots(
        2, 1, figsize=PAGE, sharex=True, height_ratios=HEIGHTS, gridspec_kw={"hspace": 0.0}
    )
    y = spectra["y"]

    for i, name in enumerate(spectra["species"]):
        g = y**2 * spectra["f"]["spectral"][i]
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
        ax_r.plot(
            y,
            spectra["f"]["spectral"][i] / spectra["f"]["ansatz"][i],
            color=SPECIES_COLOR.get(name, f"C{i}"),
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
    ax.set_ylim(*ylim)
    ax.set_yticks(ticks)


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
    save(fig, file, MARGINS)


def main():
    data = load(os.path.join(HERE, "neff_evolution", "neff_evolution.npz"))
    spectra = load_spectra(os.path.join(HERE, "neff_evolution", "neff_spectra.npz"))
    with PdfPages(os.path.join(HERE, "neff_evolution.pdf")) as file:
        plot_evolution(data, file)
        plot_spectra(spectra, file)


if __name__ == "__main__":
    main()
