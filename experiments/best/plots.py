"""BEST Fig 3 / Fig 4 reproduction plots: pretraining, stepping, results (distribution snapshots +
N/N0, E/E0 vs t), distribution/density (learned vs. Bose-Einstein endpoint fit), and xdependence
(feature-vs-t) pages. Mirrors the phi4_1 experiment's output layout. The BE fit is a DIAGNOSTIC
overlay only -- beans never trains toward it; for the number-changing Fig 4 (best_2to3) it is pinned
to mu=0 (chemical equilibrium), matching the paper."""

import json
import math

import numpy as np
import torch
from scipy.optimize import brentq, fsolve

from beans.bessel import bessel_z2k2, bessel_zk1
from beans.logger import LOGGER
from experiments.distribution_plots import plot_three_panel
from experiments.plots import plot_training_metric
from experiments.utils import stepping_refs
from experiments.xdependence_plots import plot_xdependence

_N_DIST = 100  # Bose k-series terms (matches beans.particle.EquilibriumParticle default)
_EXACT_2TO3_N_RATIO = 0.900272  # BEST Fig 4's exact N/N0 endpoint (at T = 2.74663)


def _be_moments(T, mu, mass=1.0, dofs=1):
    """(number_density, energy_density) of a `dofs`-dof boson gas at (T, mu, mass) via the exact Bose
    k-series (mirrors beans.particle.EquilibriumParticle._get_equi_moments's boson branch). Unlike
    EquilibriumParticle, mu is allowed up to mass (needed for BEST's fixed-N Fig 3 endpoint)."""
    T = torch.as_tensor(T, dtype=torch.float64)
    mu = torch.as_tensor(mu, dtype=torch.float64)
    mass = torch.as_tensor(mass, dtype=torch.float64)
    k = torch.arange(1, _N_DIST + 1, dtype=torch.float64)
    mass_T = mass / T
    mu_T = mu / T
    arg = k * mass_T
    # dofs enters every moment linearly, so one factor here matches particle.get_*_density()
    common = dofs * torch.exp(k * mu_T) / (2 * math.pi**2)
    zk1 = bessel_zk1(arg)
    z2k2 = bessel_z2k2(arg)
    eta_density = (T**2 * common / (2 * k**2) * zk1).sum()
    number_density = (T**3 * common / k**3 * z2k2).sum()
    pressure_density = (T**4 * common / k**4 * z2k2).sum()
    energy_density = 3 * pressure_density + 2 * mass**2 * eta_density
    return number_density.item(), energy_density.item()


_BE_FIT_TOL = 1e-6  # max |relative residual| of an accepted (T, mu) solution


def fit_be_two_param(n_target, e_target, mass=1.0, dofs=1):
    """Solve (T, mu) so a boson-gas BE reproduces the conserved (n_target, e_target) -- Fig 3's
    endpoint fit. Returns (T, mu) or None if every start fails. fsolve is sensitive to the initial
    guess (a poor T0 lands in a no-convergence pocket), so try a few relativistic-ish starts."""
    mu_max = 0.999 * mass

    def clip(x):
        return max(x[0], 1e-3), min(max(x[1], -10 * mass), mu_max)

    def resid(x):
        n, e = _be_moments(*clip(x), mass, dofs)
        return [n / n_target - 1.0, e / e_target - 1.0]

    en = float(e_target / n_target)
    for T0 in (max(en / 3.0, 0.3), max(en - mass, 0.1), 1.0, 3.0):
        for mu0 in (0.0, -1.0, 0.5):
            sol, _, ier, _ = fsolve(resid, x0=[T0, mu0], full_output=True)
            if ier != 1:
                continue
            # resid clips mu at the Bose limit, so it is FLAT past it and fsolve can converge to a
            # point that does not reproduce the targets; re-check the clipped point itself
            T, mu = clip(sol)
            if max(abs(r) for r in resid([T, mu])) > _BE_FIT_TOL:
                continue
            return float(T), float(mu)
    return None


def fit_be_temperature(e_target, mass=1.0, dofs=1, bracket=(1e-2, 1e2)):
    """Solve T at mu=0 so a boson-gas BE reproduces the conserved e_target -- Fig 4's endpoint fit
    (mu=0 is forced by chemical equilibrium of phi phi <-> phi phi phi)."""

    def resid(T):
        _, e = _be_moments(T, 0.0, mass, dofs)
        return e - e_target

    try:
        return brentq(resid, *bracket)
    except ValueError:
        return None


def setpoint_vals(particle, y):
    """Learned f(y), y^2*f(y) and the number-measure density at the particle's current t (B=1 grid)."""
    yb = y.unsqueeze(0)
    f_learned = particle.get_f(yb).squeeze(0)
    prob_learned = particle.get_log_prob(yb).exp().squeeze(0)
    return {
        "y": y.detach().cpu(),
        "f": f_learned.detach().cpu(),
        "y2f": (y**2 * f_learned).detach().cpu(),
        "prob": prob_learned.detach().cpu(),
    }


# --- coupling axis --------------------------------------------------------------------------------
# Every page except coupling.pdf/pretrain_by_coupling.pdf renders at the reference control point rho=0
# (lambda == model.coupling), so a conditional run stays comparable to an unconditional one.


def _couplings(plot_dict):
    return list(plot_dict.get("couplings") or [])


def _ref_index(couplings):
    """Index of the reference control point rho=0 in the (symmetric, odd-n) grid."""
    return len(couplings) // 2


def _lam_label(lam):
    return rf"$\lambda$ = {lam:.3g}"


def plotter(cfg, plot_path, plot_dict):
    if cfg.train and plot_dict.get("train_loss"):
        _plot_pretraining(plot_path, plot_dict)
        if len(_couplings(plot_dict)) > 1:
            _plot_boundary_by_coupling(cfg, plot_path, plot_dict)
    if plot_dict.get("telemetry") is not None:
        _plot_stepping(cfg, plot_path, plot_dict)
    if len(_couplings(plot_dict)) > 1 and plot_dict.get("march_n_lam"):
        _plot_coupling(cfg, plot_path, plot_dict)
    if cfg.evaluation.plot_results and plot_dict.get("setpoints"):
        be_fit, be_label = _be_fit(cfg, plot_dict)
        _plot_results(cfg, plot_path, plot_dict, be_fit, be_label)
        _plot_distributions(cfg, plot_path, plot_dict, be_fit, be_label)
    if plot_dict.get("eval_t"):
        _plot_xdependence(cfg, plot_path, plot_dict)
    if plot_dict.get("collision_data"):
        _plot_collision(plot_path, plot_dict)


# --- pretraining: sigmoid-IC fit + natgrad diagnostics (same layout as phi4) ------------------------


def _plot_pretraining(plot_path, plot_dict):
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(f"{plot_path}/pretraining.pdf") as file:
        plot_training_metric(
            file=file,
            metrics=[plot_dict["train_loss"], plot_dict["val_loss"]],
            xs=[None, plot_dict["val_step"]],
            metric_label="Pretrain loss (L2 to sigmoid IC)",
            labels=["train", "val"],
            rightmetric=plot_dict["train_lr"],
            rightlabel="Learning rate",
            logy=True,
        )
        for key, vals in plot_dict.get("train_metrics", {}).items():
            if len(vals):
                plot_training_metric(file=file, metrics=[vals], metric_label=key, labels=[key])


# --- stepping: per-ODE-step diagnostics (shared Telemetry.plot; also persists telemetry.npz) ----


def _plot_stepping(cfg, plot_path, plot_dict):
    from matplotlib.backends.backend_pdf import PdfPages

    tel = plot_dict["telemetry"]
    tel.save_npz(f"{plot_path}/telemetry.npz")
    with PdfPages(f"{plot_path}/stepping.pdf") as file:
        tel.plot(file, refs=stepping_refs(cfg))


# --- results: the paper's Fig 3/4 pages over the paper's [0, t_max] window --------------------------


def snapshot_times(t_max):
    """5 evenly spaced snapshot t's; at t_max=2e4 the paper's (0, 5e3, 1e4, 1.5e4, 2e4)."""
    return [i * float(t_max) / 4 for i in range(5)]


def _nearest_keys(available, targets):
    # map each target t to the closest recorded setpoint key (dedup, order preserved)
    out = []
    for tgt in targets:
        key = min(available, key=lambda t: abs(t - tgt))
        if key not in out:
            out.append(key)
    return out


def _be_fit(cfg, plot_dict):
    """((T, mu), label) of the BE endpoint fixed by the conserved boundary (N, E) at t=0. Fig 4
    (2<->3, number-changing) pins mu=0 (chemical equilibrium). (None, None) if the fit fails."""
    mass, dofs = float(cfg.model.mass), int(cfg.model.dofs)
    n_end, e_end = plot_dict["n_start"], plot_dict["e_start"]
    if plot_dict.get("number_changing"):
        fit_T = fit_be_temperature(e_end, mass=mass, dofs=dofs)
        if fit_T is None:
            return None, None
        return (fit_T, 0.0), rf"BE($T$={fit_T:.2f}, $\mu$=0)"
    fit = fit_be_two_param(n_end, e_end, mass=mass, dofs=dofs)
    if fit is None:
        return None, None
    return fit, rf"BE($T$={fit[0]:.2f}, $\mu$={fit[1]:.2f})"


def _be_f(be_fit, y, mass):
    """The BE endpoint distribution on an arbitrary |p| grid. numpy, not torch: under a CUDA
    default-device context a torch factory call would put the result on the device."""
    T, mu = be_fit
    y = np.asarray(y, dtype=float)
    return 1.0 / np.maximum(np.expm1((np.sqrt(y**2 + mass**2) - mu) / T), np.finfo(np.float64).tiny)


def _plot_results(cfg, plot_path, plot_dict, be_fit, be_label):
    # 4 pages: f(p)+BE fit, p^2 f(p) linear/log, N/N0-E/E0 vs t. p^2 f(p) (not f(p)) is the fitted
    # moment g_1 and the measure the Boltzmann moments integrate; best_2to2/best_2to3 share this layout.
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    number_changing = bool(plot_dict.get("number_changing"))
    setpoints = plot_dict["setpoints"]
    if not setpoints:
        return
    # conservation-meter series (t, n/n0, e/e0) reconstructed from the telemetry curves
    tel = plot_dict.get("telemetry")
    steps = []
    if tel is not None:
        for t, n, e in zip(tel.clock, tel.get("n_over_n0"), tel.get("e_over_e0"), strict=False):
            if n is not None:
                steps.append({"t": t, "n_over_n0": n, "e_over_e0": e})
    ts = _nearest_keys(sorted(setpoints), snapshot_times(cfg.evolution.t_max))
    mass = float(cfg.model.mass)
    cmap = plt.get_cmap("viridis")

    def _distribution_page(file, *, use_y2f, ylabel, logy, note=None):
        # one page: the relaxing distribution snapshots (colored by t) + the BE endpoint overlay.
        fig, ax = plt.subplots(figsize=(6, 4.5))
        for i, t in enumerate(ts):
            vals = setpoints[t]
            curve = vals["y2f"] if use_y2f else vals["f"]
            ax.plot(vals["y"], curve, color=cmap(i / max(len(ts) - 1, 1)), label=f"t = {t:.2g}")
        if be_fit is not None:
            y_grid = np.asarray(setpoints[ts[-1]]["y"], dtype=float)
            f_be = _be_f(be_fit, y_grid, mass)
            ax.plot(y_grid, y_grid**2 * f_be if use_y2f else f_be, "k--", lw=1, label=be_label)
        if logy:
            ax.set_yscale("log")
        if note:
            ax.text(0.05, 0.05, note, transform=ax.transAxes, ha="left", va="bottom", fontsize=7)
        ax.set_xlabel(r"$|p|$")
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(file, format="pdf", bbox_inches="tight")
        plt.close(fig)

    def _conservation_page(file):
        fig, ax_c = plt.subplots(figsize=(6, 4.5))
        if steps:
            t = [s["t"] for s in steps]
            n_lab = rf"$N / N_0$ (final {steps[-1]['n_over_n0']:.4f})"
            if number_changing:
                n_lab += " [not conserved by 2<->3: physics + error]"
            ax_c.plot(t, [s["n_over_n0"] for s in steps], "-o", ms=2, label=n_lab)
            ax_c.plot(
                t,
                [s["e_over_e0"] for s in steps],
                "-o",
                ms=2,
                label=rf"$E / E_0$ (final {steps[-1]['e_over_e0']:.4f})",
            )
        ax_c.axhline(1.0, color="k", lw=0.5, ls="--")
        if number_changing:  # 2<->3 relaxes N/N0 to a known endpoint rather than conserving it
            ax_c.axhline(
                _EXACT_2TO3_N_RATIO, color="C3", lw=1, ls=":", label="exact endpoint 0.900272"
            )
        ax_c.set_xlabel(r"$t$ (physical time)")
        ax_c.set_ylabel("conserved quantity / initial value")
        ax_c.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(file, format="pdf", bbox_inches="tight")
        plt.close(fig)

    note = (
        f"exact theory endpoint: T=2.74663, n/n0={_EXACT_2TO3_N_RATIO}" if number_changing else None
    )
    with PdfPages(f"{plot_path}/results.pdf") as file:
        # page 1: f(p), the occupation number the paper plots (log-y).
        _distribution_page(file, use_y2f=False, ylabel=r"$f(p)$", logy=True, note=note)
        # page 2: p^2 f(p), the fitted moment g_1 (the run's own sampling density is ~ y^2 f/E).
        _distribution_page(file, use_y2f=True, ylabel=r"$p^2 f(p)$  (number measure)", logy=False)
        # page 3: p^2 f(p) on a log-y axis -- BEST Fig 4's bottom-left panel style; resolves the
        # low-|p| Bose pile-up and the tail decades that the linear page compresses.
        _distribution_page(file, use_y2f=True, ylabel=r"$p^2 f(p)$", logy=True)
        # page 4: the conserved-quantity meters.
        _conservation_page(file)


# --- distribution/density: phi4's three-panel pages vs the BE endpoint -----------------------------

_FD_LABELS = (
    r"$f(p)$",
    r"$|f_\mathrm{NN} - f_\mathrm{BE}|$",
    r"$|f_\mathrm{NN}/f_\mathrm{BE}-1|$",
)
_PD_LABELS = (
    r"$p(|p|)$ (sampling density)",
    r"$|p_\mathrm{NN} - p_\mathrm{BE}|$",
    r"$|p_\mathrm{NN}/p_\mathrm{BE}-1|$",
)


def _plot_distributions(cfg, plot_path, plot_dict, be_fit, be_label):
    # The reference is the BE ENDPOINT (constant across pages), not a same-t truth: at early t the
    # deviation panels measure distance-from-equilibrium (physics); by the last setpoint they measure
    # endpoint accuracy.
    from matplotlib.backends.backend_pdf import PdfPages

    if be_fit is None:
        return
    true_label = be_label + r" ($t\to\infty$ target)"
    mass = float(cfg.model.mass)
    sp_f, sp_p = {}, {}
    for t, vals in plot_dict["setpoints"].items():
        y = np.asarray(vals["y"])
        f_be = np.asarray(_be_f(be_fit, y, mass))
        # the eta measure the learned prob IS: dofs*y^2*f/(4 pi^2 E eta), i.e. y^2*f/E normalized
        prob_be = y**2 * f_be / np.sqrt(y**2 + mass**2)
        prob_be = prob_be / np.trapezoid(prob_be, y)
        sp_f[t] = {"y": y, "learned": np.asarray(vals["f"]), "true": f_be}
        sp_p[t] = {"y": y, "learned": np.asarray(vals["prob"]), "true": prob_be}
    with PdfPages(f"{plot_path}/distribution.pdf") as file:
        plot_three_panel(
            file,
            sp_f,
            learned_key="learned",
            true_key="true",
            labels=_FD_LABELS,
            grid_key="y",
            xlabel=r"$|p|$",
            clock_name="t",
            true_label=true_label,
        )
    with PdfPages(f"{plot_path}/density.pdf") as file:
        plot_three_panel(
            file,
            sp_p,
            learned_key="learned",
            true_key="true",
            labels=_PD_LABELS,
            grid_key="y",
            xlabel=r"$|p|$",
            clock_name="t",
            true_label=true_label,
            fix_ylim=True,
        )


# --- xdependence: feature-vs-t pages (phi4 style, linear clock; H=0 so rates are absolute) ----------

# raw process reprs (beans/bath.py CollisionTerm.__repr__) -> display labels; eval_utils.
# process_labels joins them onto the breakdown's process_keys()
PROC_LABELS = {
    "00<->00": "2<->2",
    "00<->000": "2<->3 (C2 side)",
    "000<->00": "3<->2 (C3 side)",
}
_XDEP_ORDER = [
    "temperature",
    "chem_potential",
    "n_over_n_start",
    "e_over_e_start",
    "coll_over_h",
    "gain_over_h",
    "loss_over_h",
    "n",
    "energy_density",
    "pressure_density",
    "eta_density",
]


def _plot_xdependence(cfg, plot_path, plot_dict):
    from matplotlib.backends.backend_pdf import PdfPages

    t = plot_dict.get("eval_t")
    xd = plot_dict.get("xdependence")
    if not t or not xd:
        return
    # H=0 box, so drop the recorded H==1 placeholder
    series = [{k: v for k, v in feats.items() if k != "hubble"} for feats in xd]
    number_changing = bool(plot_dict.get("number_changing"))
    labels = {
        "coll_over_h": r"$\langle |C| \rangle$ (net rate)",
        "gain_over_h": r"$\langle \Gamma_+ \rangle$ (gain rate)",
        "loss_over_h": r"$\langle \Gamma_- \rangle$ (loss rate)",
        "temperature": r"$T_\mathrm{fit}$ ($\Phi$ fit; BE endpoint as $t\to\infty$)",
        "chem_potential": r"$\mu_\mathrm{fit}$ ($\Phi$ fit; BE endpoint as $t\to\infty$)",
        "n_over_n_start": (
            r"$N/N_0$ (not conserved by 2<->3: physics + error)"
            if number_changing
            else r"$N/N_0$ (conserved: deviation = solver error)"
        ),
        "e_over_e_start": r"$E/E_0$ (conserved: deviation = solver error)",
    }
    with PdfPages(f"{plot_path}/xdependence.pdf") as file:
        plot_xdependence(
            file,
            t,
            series,
            clock_label=r"$t$ (physical time)",
            log_clock=False,
            feature_order=_XDEP_ORDER,
            labels=labels,
            # 2<->3 moves N by physics, so the unit line would assert a law this run does not have
            hlines={"n_over_n_start": None} if number_changing else None,
        )


# --- coupling: the per-lambda march curves, and their collapse under the exact time rescaling ------


def _collapse_dev(x, curve, t_ref, ref):
    """max |curve - ref(x)| over the SHARED rescaled-clock window. Outside [t_ref[0], t_ref[-1]] the
    reference has no data and np.interp clamps flat, so points there measure the clamp, not the fit."""
    m = (x >= t_ref[0]) & (x <= t_ref[-1])
    if m.sum() < 2:
        return float("nan")
    return float(np.max(np.abs(curve[m] - np.interp(x[m], t_ref, ref))))


def _plot_coupling(cfg, plot_path, plot_dict):
    """coupling.pdf: each relaxing meter vs t, then vs lambda^2*t.

    |M|^2 = coupling^2 is a flat rate factor, so f(t; lambda) == f(lambda^2*t; 1) exactly and the
    rescaled page's spread IS the conditional fit's error, with no reference run. A meter has to
    relax to carry that: T_fit does in both experiments, N/N0 only for 2<->3."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    lams = _couplings(plot_dict)
    t = np.asarray(plot_dict.get("march_t") or [], dtype=float)
    if len(lams) < 2 or t.size == 0:
        return
    number_changing = bool(plot_dict.get("number_changing"))
    i_ref = _ref_index(lams)
    lam2 = (np.asarray(lams, dtype=float) / lams[i_ref]) ** 2  # rate factor vs the reference
    cmap = plt.get_cmap("viridis")
    n_lab = (
        r"$N / N_0$ (2<->3 depletion)"
        if number_changing
        else r"$N / N_0$ (conserved: solver error)"
    )
    meters = []  # (curves (n_steps, n_couplings), name, ylabel, collapses)
    densities = [
        ("march_n_lam", "n_start_lam", "n_over_n0", n_lab, number_changing),
        # energy is conserved by BOTH baths, so its collapse page would be flat by construction
        ("march_e_lam", "e_start_lam", "e_over_e0", r"$E / E_0$ (conserved)", False),
    ]
    for rows_key, start_key, name, label, collapses in densities:
        rows, start = plot_dict.get(rows_key), plot_dict.get(start_key)
        if rows and start is not None:
            curves = np.asarray(rows, float) / np.asarray(start, float)
            meters.append((curves, name, label, collapses))
    if plot_dict.get("march_T_lam"):
        meters.append(
            (np.asarray(plot_dict["march_T_lam"], float), "T_fit", r"$T_\mathrm{fit}$", True)
        )
    if not meters:
        return

    def _page(file, curves, ylabel, *, rescaled, name=None):
        n = min(len(t), curves.shape[0])
        if rescaled:
            fig, (ax, ax_r) = plt.subplots(
                2, 1, figsize=(6, 5.5), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
            )
        else:
            fig, ax = plt.subplots(figsize=(6, 4.5))
            ax_r = None
        ref, devs = curves[:n, i_ref], []
        for k, lam in enumerate(lams):
            x = t[:n] * lam2[k] if rescaled else t[:n]
            color = cmap(k / max(len(lams) - 1, 1))
            ax.plot(x, curves[:n, k], color=color, lw=1, label=_lam_label(lam))
            if ax_r is not None:
                # same window _collapse_dev reports over: outside it np.interp clamps flat, so the
                # residual there measures the clamp, and on the fast arms that tail dominates the page
                m = (x >= t[0]) & (x <= t[n - 1])
                ax_r.plot(
                    x[m], np.abs(curves[:n, k][m] - np.interp(x[m], t[:n], ref)), color=color, lw=1
                )
                devs.append((lam, _collapse_dev(x, curves[:n, k], t[:n], ref)))
        if devs:
            LOGGER.info(
                f"Collapse {name}: max |dev. from ref| = "
                + " ".join(f"{lam:.3g}:{d:.2e}" for lam, d in devs)
            )
        ax.set_xscale("log")  # the prior spans 10^(2w) in rate; a linear clock hides the fast arms
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False, fontsize=7)
        ax.set_title(
            "collapse onto the exact time rescaling" if rescaled else "relaxation per coupling",
            fontsize=9,
        )
        if ax_r is not None:
            ax_r.set_yscale("log")
            ax_r.set_ylabel("|dev. from ref|")
            ax_r.set_xlabel(r"$\lambda^2 t$ (rescaled clock)")
        else:
            ax.set_xlabel(r"$t$ (physical time)")
        fig.tight_layout()
        fig.savefig(file, format="pdf", bbox_inches="tight")
        plt.close(fig)

    with PdfPages(f"{plot_path}/coupling.pdf") as file:
        for curves, name, ylabel, collapses in meters:
            _page(file, curves, ylabel, rescaled=False)
            if collapses:
                _page(file, curves, ylabel, rescaled=True, name=name)
    # the curves themselves, so the figure can be rebuilt without re-running the march
    meta = dict(
        exp_type=str(cfg.exp_type),
        exp_name=str(cfg.exp_name),
        seed=int(cfg.seed),
        mass=float(cfg.model.mass),
        coupling=float(cfg.model.coupling),
        log_coupling_width=float(cfg.model.log_coupling_width),
        t_max=float(cfg.evolution.t_max),
        # the MC budget behind the curves: a paper artifact must carry it, the shipped values are
        # not the only ones this config gets run at
        batchsize=int(cfg.training.batchsize),
        nsamples=int(cfg.collision.nsamples),
        accumulate_nsamples=int(cfg.collision.accumulate_nsamples),
    )
    starts = {
        f"{k}0": np.asarray(plot_dict[f"{k}_start_lam"], dtype=float)
        for k in ("n", "e")
        if plot_dict.get(f"{k}_start_lam") is not None
    }
    np.savez(
        f"{plot_path}/coupling.npz",
        couplings=np.asarray(lams, dtype=float),
        lam2=lam2,
        t=t,
        meta=json.dumps(meta),
        **starts,
        **{name: curves for curves, name, _, _ in meters},
    )


# --- pretrain boundary condition across the coupling grid (f0 is coupling-independent) -------------


def _plot_boundary_by_coupling(cfg, plot_path, plot_dict):
    """The t=0 boundary condition f0 does not depend on the coupling, so a conditional net must fit
    it at EVERY control point. The gate rejects on the worst one; this page shows the whole curve,
    on the full-span grid, so the degradation toward the prior's edges is visible."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    lams = list(plot_dict.get("gate_couplings") or []) or _couplings(plot_dict)
    rel = plot_dict.get("gate_rel_by_coupling") or []
    val = plot_dict.get("gate_val_by_coupling") or []
    if len(lams) < 2 or len(rel) != len(lams):
        return
    with PdfPages(f"{plot_path}/pretrain_by_coupling.pdf") as file:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(lams, rel, "-o", ms=3, color="C0", label=r"rel. $L_2(p^2 f, p^2 f_0)$")
        ax.axhline(float(cfg.pretrain.gate_tol), color="C0", ls="--", lw=0.8, label="gate_tol")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"$\lambda$")
        ax.set_ylabel("relative boundary residual")
        handles = ax.get_lines()
        if val:  # the val loss lives on its own decade range, so it needs the right-hand axis
            ax_r = ax.twinx()
            handles += ax_r.plot(lams, val, "-s", ms=3, color="C1", label="pretrain val loss")
            val_tol = cfg.pretrain.gate_val_tol
            if val_tol is not None:
                ax_r.axhline(float(val_tol), color="C1", ls="--", lw=0.8)
            ax_r.set_yscale("log")
            ax_r.set_ylabel("pretrain val loss", color="C1")
        ax.legend(handles=handles, frameon=False, fontsize=8, loc="best")
        fig.tight_layout()
        fig.savefig(file, format="pdf", bbox_inches="tight")
        plt.close(fig)


# --- collision: BEST Fig 2 |C[f](p)| MC benchmark at t=0, swept over nsamples_collision, vs the ------
# --- semi-analytical solid-line overlay + ratio panel ----------------------------------------------


def _plot_collision(plot_path, plot_dict):
    # BEST Fig 2 style. Page 1: |C[f](p)| vs |p| (log-log) per MC budget, plus the semi-analytical
    # curve and MC/analytical ratio panels (falls back to just the top panel if no analytic curve is
    # present). Page 2: the signed net rate on a linear y-axis. The in-run diagnostic view; the
    # publication figure, which adds BEST's own points, is paper/best_collision.py.
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    data = plot_dict["collision_data"]
    analytic = data.get("analytic")  # on-grid: what the ratio panels divide by
    line = data.get("analytic_dense", analytic)  # denser copy when present: smoother line only
    ns_sorted = sorted(k for k in data if not isinstance(k, str))  # the MC budgets
    cmap = plt.get_cmap("viridis")

    with PdfPages(f"{plot_path}/collision.pdf") as file:
        if analytic is not None:
            fig, (ax, ax_ratio, ax_logratio) = plt.subplots(
                3,
                1,
                figsize=(6, 7.5),
                sharex=True,
                height_ratios=[3, 1, 1],
                gridspec_kw={"hspace": 0.08},
            )
        else:
            fig, ax = plt.subplots(figsize=(6, 4.5))
            ax_ratio = ax_logratio = None

        for i, ns in enumerate(ns_sorted):
            d = data[ns]
            color = cmap(i / max(len(ns_sorted) - 1, 1))
            ax.errorbar(
                d["y"],
                d["net"].abs(),
                yerr=d["net_std"],
                fmt="o",
                ms=1.5,
                lw=0.5,
                color=color,
                alpha=0.8,
                label=f"nsamples={ns}",
            )
            if ax_ratio is not None:
                ratio = d["net"] / analytic["net"]
                ratio_err = d["net_std"] / analytic["net"].abs()
                ax_ratio.errorbar(
                    d["y"], ratio, yerr=ratio_err, fmt="o", ms=1.5, lw=0.5, color=color, alpha=0.8
                )
                ax_logratio.errorbar(
                    d["y"],
                    (ratio - 1.0).abs(),
                    yerr=ratio_err,
                    fmt="o",
                    ms=1.5,
                    lw=0.5,
                    color=color,
                    alpha=0.8,
                )

        if analytic is not None:
            ax.plot(line["y"], line["net"].abs(), "r-", lw=1, label="semi-analytical")
            ax_ratio.axhline(1.0, color="k", lw=0.5, ls="--")
            ax_ratio.set_ylim(
                0.5, 1.5
            )  # matches besthep's Vegas/Analytical panel range; near C[f]'s
            # zero crossings the ratio scatters widely (both MC and analytic pass through ~0 there).
            ax_ratio.set_ylabel("MC / analytical")
            ax_logratio.set_yscale("log")
            ax_logratio.set_xlabel(r"$|p|$")
            # NOT a pure MC-convergence meter: `analytic` is evaluated on the closed-form f0 while
            # the MC integrates the LEARNED fit, so this floors at the pretrain fit error
            # (data["analytic_fit"], exported in the npz, is the same quadrature on that fit).
            ax_logratio.set_ylabel("|MC / analytical - 1|")
        else:
            ax.set_xlabel(r"$|p|$")

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylabel(r"$|C[f](p)|$")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(file, format="pdf", bbox_inches="tight")
        plt.close(fig)

        # page 2: signed net rate, linear y-axis (scale/direction hidden by the log-|C| panel above).
        fig2, ax2 = plt.subplots(figsize=(6, 4.5))
        for i, ns in enumerate(ns_sorted):
            d = data[ns]
            color = cmap(i / max(len(ns_sorted) - 1, 1))
            ax2.errorbar(
                d["y"],
                d["net"],
                yerr=d["net_std"],
                fmt="o",
                ms=1.5,
                lw=0.5,
                color=color,
                alpha=0.8,
                label=f"nsamples={ns}",
            )
        if analytic is not None:
            ax2.plot(line["y"], line["net"], "r-", lw=1, label="semi-analytical")
        ax2.axhline(0.0, color="k", lw=0.5, ls="--")
        ax2.set_xscale("log")
        ax2.set_xlabel(r"$|p|$")
        ax2.set_ylabel(r"$C[f](p)$")
        ax2.legend(frameon=False, fontsize=8)
        fig2.tight_layout()
        fig2.savefig(file, format="pdf", bbox_inches="tight")
        plt.close(fig2)
