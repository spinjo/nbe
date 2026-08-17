"""Shared xdependence.pdf builder: one feature-vs-clock page per feature, mean line per
species with a deferred +/- std fill band (alpha=0.2, excluded from the autoscale), tab10 colors
when multi-species / C0 when single, optional hline references.

Feature dicts are the eval_utils.record_feature shape: {name: {"mean": [...], "std": [...]?}}.
Per-process features ("coll_over_h[2<->3]") inherit their base feature's label and sort right
after it."""

import numpy as np

from experiments.plots import save_page

# phi4's feature set in relevance order: physics result, conservation meters, abundances, collision
# rates, fit parameters, moments. Experiments extend/override via plot_xdependence's kwargs.
FEATURE_LABELS = {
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
LOGY_FEATURES = {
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
HLINE_FEATURES = {"n_over_n_eq": 1.0, "n_over_n_start": 1.0, "e_over_e_start": 1.0}


def _expand_order(order, series):
    """Present features in `order`, each base immediately followed by its per-process variants
    ("base[...]"); features present in the data but missing from `order` fall through last."""
    present = []
    for feats in series:
        for name in feats:
            if name not in present:
                present.append(name)
    out = []
    for base in order:
        if base in present:
            out.append(base)
        out += sorted(n for n in present if n.startswith(f"{base}["))
    out += [
        n for n in present if n not in out
    ]  # incl. per-process names whose base is not in order
    return out


def _base_name(name):
    return name.split("[", 1)[0]


def _checked(values, xa, name, what):
    # named error rather than a raw matplotlib/broadcast failure: every curve on a page shares xa
    arr = np.asarray(values, dtype=float)
    if arr.shape[0] != xa.shape[0]:
        raise ValueError(
            f"feature {name!r} has {arr.shape[0]} {what} points for {xa.shape[0]} x-values: it was "
            f"not recorded at every x (a per-process feature that appeared mid-walk?)"
        )
    return arr


def _feature_label(name, labels):
    if name in labels:
        return labels[name]
    base = _base_name(name)
    suffix = name[len(base) :]  # "[...]" or ""
    return labels.get(base, base) + (f"  {suffix[1:-1]}" if suffix else "")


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
    [feats]). overlays: {feature: [(y_values, style_dict, label)]} extra same-x reference lines
    (drawn after the data, excluded from the autoscale like the std bands)."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    if not x or not any(series):
        return
    labels = {**FEATURE_LABELS, **(labels or {})}
    hlines = {**HLINE_FEATURES, **(hlines or {})}
    order = _expand_order(feature_order or list(FEATURE_LABELS), series)
    multi = sum(1 for feats in series if feats) > 1
    cmap = plt.get_cmap("tab10")
    xa = np.asarray(x)
    with PdfPages(f"{plot_path}/xdependence.pdf") as file:
        for name in order:
            if not any(name in feats for feats in series):
                continue
            fig, ax = plt.subplots()
            if log_clock:
                ax.set_xscale("log")
            logy = _base_name(name) in LOGY_FEATURES
            if logy:
                ax.set_yscale("log")
            bands = []  # deferred so the mean lines alone drive the autoscale
            for ip, feats in enumerate(series):
                feat = feats.get(name)
                if not feat:
                    continue
                color = cmap(ip) if multi else cmap(0)
                label = rf"$p_{ip}$" if multi else None
                mean = _checked(feat["mean"], xa, name, "mean")
                ax.plot(xa, mean, "-", color=color, label=label)
                std = feat.get("std")
                if std is not None:  # appended on its own branch, so it can be short independently
                    std = _checked(std, xa, name, "std")
                    lower = mean - std
                    if logy:  # mean-std can dip <= 0 near equilibrium
                        lower = np.maximum(lower, np.finfo(float).tiny)
                    bands.append((lower, mean + std, color))
            ylim = ax.get_ylim()  # lock to the mean lines, not the MC band / reference overlays
            for lower, upper, color in bands:
                ax.fill_between(xa, lower, upper, color=color, alpha=0.2, lw=0)
            for y_vals, style, olabel in (overlays or {}).get(name, []):
                ax.plot(xa, _checked(y_vals, xa, name, "overlay"), label=olabel, **style)
            ax.set_ylim(ylim)
            hline = hlines.get(_base_name(name))
            if hline is not None:
                ax.axhline(float(hline), color="k", ls="--", lw=0.5)
            ax.set_xlabel(clock_label)
            ax.set_ylabel(_feature_label(name, labels))
            if multi or (overlays or {}).get(name):
                ax.legend(frameon=False, fontsize=7)
            save_page(fig, file)
