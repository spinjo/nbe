"""Neutrino decoupling: rho_EM and the flavour energies rho_nu over m_e/T (page 1), and the frozen
flavour spectra with their ratio to the equilibrium-ansatz run (page 2). Pages 3, 4: the same in the
single-figure geometry of neff_alp.py, page 4's ratio labelled NBE_f / NBE_mu,T (the ansatz = eq_muT
neutrinos). Reads neff_evolution/, writes neff_evolution.pdf.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from scipy.integrate import quad
from style import page, save, use_house_style

HERE = os.path.dirname(os.path.abspath(__file__))

PHOTON_DOFS = 2.0
ELECTRON_DOFS = 4.0
SPECIES = ("nu_e", "nu_mu", "nu_tau")  # order of the npz's flavour axis
Y_MAX = 200.0
QUAD = dict(limit=400, epsabs=1e-13, epsrel=1e-13)

SPECIES_LABEL = {"nu_e": r"$\nu_e$", "nu_mu": r"$\nu_\mu$", "nu_tau": r"$\nu_\tau$"}
SPECIES_COLOR = {"nu_e": "#0B4F8A", "nu_mu": "#3D996B", "nu_tau": "#E8820C"}
SPECIES_STYLE = {
    "nu_e": {},
    "nu_mu": dict(ls=(0, (3.0, 1.5))),
    "nu_tau": dict(ls=(0, (3.4, 1.4, 0.8, 1.4))),
}
EM_COLOR = "k"
REFERENCE_STYLE = dict(color="k", lw=0.9, ls="--", zorder=0)
RHO_EM_YLIM = (0.975, 1.44)
RHO_EM_YREF = (1.0, 1.1, 1.2, 1.3, 1.4)
RHO_YLIM = (0.9995, 1.0085)
RHO_YREF = (1.000, 1.002, 1.004, 1.006)
X_TICKS = (1e-1, 1e0, 1e1)  # inside the march range: ticks beyond it would stretch the axis
RHO_EM_YLABEL = r"$\rho_\mathrm{EM} / \rho_{\mathrm{EM},0}$"
RHO_YLABEL = r"$\rho_{\nu_\alpha} / \rho_{\nu_\alpha,0}$"
LW = 1.3
LEGEND_KW = dict(
    frameon=False, handletextpad=0.25, labelspacing=0.15, borderpad=0.1, borderaxespad=0.35
)
HEIGHTS = (1, 1)

Y_XLIM = (0.0, 12.0)
Y_XLABEL = r"$y$"
Y_TICKS = (0, 4, 8, 12)
H_YLIM = (0.0, 0.53)
H_YREF = (0.15, 0.30, 0.45)
H_YLABEL = r"$h = y^2 f^{(\nu_\alpha)}(y)$"
RATIO_YLIM = (0.9980, 1.0170)
RATIO_YREF = (1.000, 1.005, 1.010, 1.015)

# pages 1, 2: set in one row with neff_thermalscalar.py
AXES_W = 1.48
GUTTER = (0.88, 0.13)
YLABEL_IN = 0.64
_PAGE, _MARGINS = page(AXES_W, GUTTER)
NARROW = dict(
    fontsize=15,
    figsize=_PAGE,
    margins=_MARGINS,
    ylabel_x=-YLABEL_IN / AXES_W,
    lw=LW,
    ratio_ylabel=r"$h / h_\mathrm{eq}$",
)
# pages 3, 4: the single-figure geometry of neff_alp.py, left margin of equilibrium.py for the
# four-decimal ticks
WIDE = dict(
    fontsize=16,
    figsize=(5.6, 3.92),
    margins=dict(left=0.215, right=0.965, top=0.965, bottom=0.165),
    ylabel_x=-0.2,
    lw=1.9,
    ratio_ylabel=r"$h_{\mathrm{NBE}_f} / h_{\mathrm{NBE}_{\mu,T}}$",
)


def _fermi_rho_P(T, m, dofs):
    """(rho, P) of an ideal Fermi gas at mu = 0."""

    def f(y):
        return 1.0 / (np.exp(np.minimum(np.sqrt(y * y + m * m) / T, 700.0)) + 1.0)

    rho = quad(lambda y: y * y * np.sqrt(y * y + m * m) * f(y), 0.0, Y_MAX, **QUAD)[0]
    P = quad(lambda y: y**4 / (3 * np.sqrt(y * y + m * m)) * f(y), 0.0, Y_MAX, **QUAD)[0]
    return dofs / (2 * np.pi**2) * rho, dofs / (2 * np.pi**2) * P


def em_energy(T, m):
    """Comoving EM energy density, photons plus e+-."""
    rho_e, _ = _fermi_rho_P(T, m, ELECTRON_DOFS)
    return rho_e + PHOTON_DOFS * np.pi**2 / 30 * T**4


def em_energy_ratio(x, T):
    """rho_EM(x) / rho_EM(x[0]) from the marched T_EM."""
    rho = np.array([em_energy(t, xi) for xi, t in zip(x, T, strict=True)])
    return rho / em_energy(1.0, x[0])


def load(path):
    d = np.load(path)
    return dict(
        x=d["x"] / d["T"],  # m_e/T, T the photons'; the npz's x = a m_e
        rho_em=em_energy_ratio(d["x"], d["T"]),
        rho=d["rho_nu"],
        rho0=d["rho_nu0"],
    )


def plot_spectra(spectra, file, geo):
    use_house_style(geo["fontsize"])
    fig, (ax_h, ax_r) = plt.subplots(
        2,
        1,
        figsize=geo["figsize"],
        sharex=True,
        height_ratios=HEIGHTS,
        gridspec_kw={"hspace": 0.0},
    )
    y = spectra["y"]

    for i, name in enumerate(SPECIES):
        h = y**2 * spectra["f"][i]
        ax_h.plot(
            y,
            h,
            color=SPECIES_COLOR[name],
            zorder=3,
            label=SPECIES_LABEL[name],
            lw=geo["lw"],
            **SPECIES_STYLE[name],
        )
    ax_h.set(ylim=H_YLIM, yticks=H_YREF)
    ax_h.set_ylabel(H_YLABEL)
    ax_h.legend(loc="upper right", handlelength=1.6, **LEGEND_KW)

    ax_r.axhline(1.0, **REFERENCE_STYLE)
    for i, name in enumerate(SPECIES):
        ax_r.plot(
            y,
            spectra["f"][i] / spectra["muT"][i],
            color=SPECIES_COLOR[name],
            zorder=3,
            lw=geo["lw"],
            **SPECIES_STYLE[name],
        )
    ax_r.set(ylim=RATIO_YLIM, yticks=RATIO_YREF)
    ax_r.set_ylabel(geo["ratio_ylabel"])
    ax_r.set_xlim(*Y_XLIM)
    ax_r.set_xlabel(Y_XLABEL)
    ax_r.set_xticks(Y_TICKS)
    for axis in (ax_h, ax_r):
        axis.yaxis.set_label_coords(geo["ylabel_x"], 0.5)
    save(fig, file, geo["margins"])


def plot_evolution(data, file, geo):
    use_house_style(geo["fontsize"])
    fig, (ax_T, ax_rho) = plt.subplots(
        2,
        1,
        figsize=geo["figsize"],
        sharex=True,
        height_ratios=HEIGHTS,
        gridspec_kw={"hspace": 0.0},
    )
    x, rho, rho0 = data["x"], data["rho"], data["rho0"]

    ax_T.plot(x, data["rho_em"], color=EM_COLOR, lw=geo["lw"])
    ax_T.set(ylim=RHO_EM_YLIM, yticks=RHO_EM_YREF)
    ax_T.set_ylabel(RHO_EM_YLABEL)

    ax_rho.axhline(1.0, **REFERENCE_STYLE)
    for i, name in enumerate(SPECIES):
        ax_rho.plot(
            x,
            rho[:, i] / rho0[i],
            color=SPECIES_COLOR[name],
            label=SPECIES_LABEL[name],
            lw=geo["lw"],
            **SPECIES_STYLE[name],
        )
    ax_rho.set(ylim=RHO_YLIM, yticks=RHO_YREF)
    ax_rho.set_ylabel(RHO_YLABEL)
    ax_rho.legend(loc="upper left", handlelength=0.9, **LEGEND_KW)

    ax_rho.set_xscale("log")
    ax_rho.set_xticks(X_TICKS)
    ax_rho.set_xlim(x[0], x[-1])
    ax_rho.set_xlabel(r"$x_e = m_e/T$")
    for axis in (ax_T, ax_rho):
        axis.yaxis.set_label_coords(geo["ylabel_x"], 0.5)
    save(fig, file, geo["margins"])


def main():
    data = load(os.path.join(HERE, "neff_evolution", "evolution.npz"))
    spectra = np.load(os.path.join(HERE, "neff_evolution", "spectra.npz"))
    with PdfPages(
        os.path.join(HERE, "neff_evolution.pdf"), metadata={"CreationDate": None}
    ) as file:
        for geo in (NARROW, WIDE):
            plot_evolution(data, file, geo)
            plot_spectra(spectra, file, geo)


if __name__ == "__main__":
    main()
