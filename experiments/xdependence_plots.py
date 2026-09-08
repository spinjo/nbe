"""Shared xdependence.pdf builder: one feature-vs-clock page per feature, a mean line per species
with a deferred +/- std band, and optional hline and overlay references.

Feature dicts have the eval_utils.record_feature shape, {name: {"mean": [...], "std": [...]?}};
a per-process feature "coll_over_h[2<->3]" inherits its base feature's label and sorts right
after it."""

import numpy as np

from experiments.plots import save_page

# phi4's feature set, and the default page order; other experiments override via the kwargs
_FEATURE_LABELS = {
    "n_over_n_eq": r"$n / n_\mathrm{eq}$ (relic)",
    "n_over_n_start": r"$n / n(x_0)$ (conservation)",
    "e_over_e_start": r"$e / e(x_0)$ (conservation)",
    "n": r"$n$ (learned)",
    "n_eq": r"$n_\mathrm{eq}$",
    "coll_over_h": r"$\langle |C / H| \rangle$ (net)",
    "gain_over_h": r"$\langle \Gamma_+ / H \rangle$ (gain)",
    "loss_over_h": r"$\langle \Gamma_- / H \rangle$ (loss)",
    "temperature": r"$T_\mathrm{fit}$",
    "chem_potential": r"$\mu_\mathrm{fit}$",
    "m_over_T": r"$m_\mathrm{eff} / T$",
    "eta_density": r"$\eta$ density",
    "energy_density": r"energy density",
    "pressure_density": r"pressure density",
    "hubble": r"$H$ (Hubble)",
}
_LOGY_FEATURES = {
    "gain_over_h",
    "loss_over_h",
    "coll_over_h",
    "n",
    "n_eq",
    "eta_density",
    "energy_density",
    "pressure_density",
    "hubble",
}
_HLINE_FEATURES = {"n_over_n_eq": 1.0, "n_over_n_start": 1.0, "e_over_e_start": 1.0}


def _base_name(name):
    return name.partition("[")[0]


def _expand_order(order, series):
    """Present features in `order`, each base immediately followed by its per-process variants;
    features recorded in the data but missing from `order` fall through last."""
    present = list(dict.fromkeys(name for feats in series for name in feats))
    out = []
    for base in order:
        if base in present:
            out.append(base)
        out += sorted(n for n in present if n.startswith(f"{base}["))
    return out + [n for n in present if n not in out]


def _feature_label(name, labels):
    if name in labels:
        return labels[name]
    base, _, process = name.partition("[")
    return labels.get(base, base) + (f"  {process[:-1]}" if process else "")


def plot_xdependence(
    plot_path,
    x,
    series,
    *,
    clock_label,
    log_clock=True,
    feature_order=None,
    labels=None,
    hlines=None,
    overlays=None,
):
    """Write xdependence.pdf under `plot_path`, one page per feature.

    x: the shared clock values. series: list of per-species feature dicts (single species ->
    [feats]). overlays: {feature: [(y_values, style_dict, label)]} extra same-x reference lines,
    drawn after the data and excluded from the autoscale like the std bands."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    if not x or not any(series):
        return
    labels = {**_FEATURE_LABELS, **(labels or {})}
    hlines = {**_HLINE_FEATURES, **(hlines or {})}
    order = _expand_order(feature_order or list(_FEATURE_LABELS), series)
    multi = sum(1 for feats in series if feats) > 1
    xa = np.asarray(x)
    with PdfPages(f"{plot_path}/xdependence.pdf") as file:
        for name in order:
            if not any(name in feats for feats in series):
                continue
            fig, ax = plt.subplots()
            if log_clock:
                ax.set_xscale("log")
            logy = _base_name(name) in _LOGY_FEATURES
            if logy:
                ax.set_yscale("log")
            bands = []
            for ip, feats in enumerate(series):
                feat = feats.get(name)
                if not feat:
                    continue
                color = f"C{ip}" if multi else "C0"
                mean = np.asarray(feat["mean"], dtype=float)
                ax.plot(xa, mean, "-", color=color, label=rf"$p_{ip}$" if multi else None)
                std = feat.get("std")
                if std is not None:
                    std = np.asarray(std, dtype=float)
                    lower = mean - std
                    if logy:  # mean - std can dip <= 0 near equilibrium
                        lower = np.maximum(lower, np.finfo(float).tiny)
                    bands.append((lower, mean + std, color))
            ylim = ax.get_ylim()  # lock the autoscale to the mean lines, not the bands or overlays
            for lower, upper, color in bands:
                ax.fill_between(xa, lower, upper, color=color, alpha=0.2, lw=0)
            for y_vals, style, olabel in (overlays or {}).get(name, []):
                ax.plot(xa, y_vals, label=olabel, **style)
            ax.set_ylim(ylim)
            hline = hlines.get(_base_name(name))
            if hline is not None:
                ax.axhline(hline, color="k", ls="--", lw=0.5)
            ax.set_xlabel(clock_label)
            ax.set_ylabel(_feature_label(name, labels))
            if multi or (overlays or {}).get(name):
                ax.legend(frameon=False, fontsize=7)
            save_page(fig, file)
