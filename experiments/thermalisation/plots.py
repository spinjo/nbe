"""BEST Fig 3 / Fig 4 plots. The BE endpoint fit is an overlay only; every page but coupling.pdf and
pretrain_by_coupling.pdf is at the reference coupling."""

import numpy as np
import torch
from scipy.optimize import brentq, fsolve

from experiments.logger import LOGGER
from experiments.plots import plot_common, plot_setpoints, plot_xdependence, save_page
from experiments.thermalisation.export import save_coupling_npz
from nbe.particle import kseries_moments

_N_DIST = 100  # Bose k-series terms
_BE_FIT_TOL = 1e-6  # max |relative residual| of an accepted (T, mu) solution


def _be_moments(T, mu, mass, dofs):
    """(n, e) of a boson gas at (T, mu, mass); mu may reach the mass, as Fig 3's endpoint needs."""
    args = [torch.as_tensor(v, dtype=torch.float64) for v in (T, mu, mass)]
    k = torch.arange(1, _N_DIST + 1, dtype=torch.float64)
    _, number_density, energy_density, _ = kseries_moments(*args, dofs, k)
    return number_density.item(), energy_density.item()


def _fit_be_two_param(n_target, e_target, mass, dofs):
    """(T, mu) of the BE gas with (n_target, e_target), None if every start fails; fsolve stalls
    from a poor T0, hence several starts."""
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
            # resid is flat past the Bose limit, so fsolve can converge off-target: re-check
            T, mu = clip(sol)
            if max(abs(r) for r in resid([T, mu])) > _BE_FIT_TOL:
                continue
            return float(T), float(mu)
    return None


def train_plotter(cfg, plot_path, plot_dict):
    plot_common(cfg, plot_path, plot_dict)
    if len(plot_dict["couplings"]) > 1:
        if plot_dict["gate_rel_by_coupling"]:
            _plot_boundary_by_coupling(cfg, plot_path, plot_dict)
        if plot_dict["march_n_lam"]:
            _plot_coupling(cfg, plot_path, plot_dict)
    if len(plot_dict["setpoints"]) > 1:
        be_fit = _be_fit(cfg, plot_dict)
        be_label = None if be_fit is None else rf"BE($T$={be_fit[0]:.2f}, $\mu$={be_fit[1]:.2f})"
        _plot_results(cfg, plot_path, plot_dict, be_fit, be_label)
        _plot_distributions(cfg, plot_path, plot_dict, be_fit, be_label)


def eval_plotter(cfg, plot_path, plot_dict):
    if plot_dict["eval_x"]:
        _plot_xdependence(plot_path, plot_dict)


def _be_fit(cfg, plot_dict):
    """(T, mu) of the BE endpoint from the t=0 (N, E), None if the fit fails; 2<->3 pins mu=0."""
    mass, dofs = float(cfg.model.mass), int(cfg.model.dofs)
    e_start = plot_dict["e_start"]
    if not plot_dict["number_changing"]:
        return _fit_be_two_param(plot_dict["n_start"], e_start, mass, dofs)
    try:
        T = brentq(lambda T: _be_moments(T, 0.0, mass, dofs)[1] - e_start, 1e-2, 1e2)
    except ValueError:
        return None
    return T, 0.0


def _be_f(be_fit, y, mass):
    """The BE endpoint f, in numpy so it stays off the CUDA default device."""
    T, mu = be_fit
    y = np.asarray(y, dtype=float)
    return 1.0 / np.expm1((np.sqrt(y**2 + mass**2) - mu) / T)


def _plot_results(cfg, plot_path, plot_dict, be_fit, be_label):
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    setpoints = plot_dict["setpoints"]
    ts = sorted(setpoints)
    mass = float(cfg.model.mass)
    cmap = plt.get_cmap("viridis")

    def _distribution_page(file, *, use_y2f, ylabel, logy):
        fig, ax = plt.subplots(figsize=(6, 4.5))
        for i, t in enumerate(ts):
            vals = setpoints[t]
            curve = vals["y2f_learned"] if use_y2f else vals["f_learned"]
            ax.plot(vals["y"], curve, color=cmap(i / max(len(ts) - 1, 1)), label=f"t = {t:.2g}")
        if be_fit is not None:
            y_grid = np.asarray(setpoints[ts[-1]]["y"], dtype=float)
            f_be = _be_f(be_fit, y_grid, mass)
            ax.plot(y_grid, y_grid**2 * f_be if use_y2f else f_be, "k--", lw=1, label=be_label)
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel(r"$|p|$")
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        save_page(fig, file)

    with PdfPages(f"{plot_path}/results.pdf") as file:
        _distribution_page(file, use_y2f=False, ylabel=r"$f(p)$", logy=True)
        _distribution_page(file, use_y2f=True, ylabel=r"$p^2 f(p)$  (number measure)", logy=False)
        _distribution_page(file, use_y2f=True, ylabel=r"$p^2 f(p)$", logy=True)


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
    # the reference is the BE endpoint, not a same-t truth
    if be_fit is None:
        return
    mass = float(cfg.model.mass)
    sp = {}
    for t, vals in plot_dict["setpoints"].items():
        y = np.asarray(vals["y"])
        f_be = _be_f(be_fit, y, mass)
        # the learned prob's measure: y^2*f/E, normalized
        prob_be = y**2 * f_be / np.sqrt(y**2 + mass**2)
        prob_be = prob_be / np.trapezoid(prob_be, y)
        sp[t] = {
            "y": y,
            "f_learned": np.asarray(vals["f_learned"]),
            "f_true": f_be,
            "prob_learned": np.asarray(vals["prob_learned"]),
            "prob_true": prob_be,
        }
    plot_setpoints(
        plot_path,
        sp,
        [
            ("distribution", "f", _FD_LABELS, False),
            ("density", "prob", _PD_LABELS, True),
        ],
        clock_name="t",
        grid_key="y",
        xlabel=r"$|p|$",
        true_label=be_label + r" ($t\to\infty$ target)",
    )


_NO_BOX_MEANING = ("hubble", "n_eq", "n_over_n_eq", "m_over_T")  # H=0, no equilibrium, m/T fixed


def _plot_xdependence(plot_path, plot_dict):
    t = plot_dict["eval_x"]
    series = [
        {k: v for k, v in feats.items() if k not in _NO_BOX_MEANING}
        for feats in plot_dict["xdependence"]
    ]
    number_changing = plot_dict["number_changing"]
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
    plot_xdependence(
        plot_path,
        t,
        series,
        clock_label=plot_dict["clock_label"],
        log_clock=plot_dict["log_clock"],
        feature_order=[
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
        ],
        labels=labels,
        hlines={"e_over_e_start": 1.0} | ({} if number_changing else {"n_over_n_start": 1.0}),
    )


def _plot_coupling(cfg, plot_path, plot_dict):
    """coupling.pdf: each meter vs t, then the relaxing ones vs lambda^2*t, where they collapse
    exactly (f(t; lambda) == f(lambda^2*t; 1)), so the spread is the conditional fit's error."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    lams = plot_dict["couplings"]
    t = np.asarray(plot_dict["march_logx"], dtype=float)
    number_changing = plot_dict["number_changing"]
    i_ref = len(lams) // 2  # condition=0 in the symmetric, odd-n grid
    lam2 = (np.asarray(lams, dtype=float) / lams[i_ref]) ** 2  # rate factor vs the reference
    cmap = plt.get_cmap("viridis")
    n_lab = (
        r"$N / N_0$ (2<->3 depletion)"
        if number_changing
        else r"$N / N_0$ (conserved: solver error)"
    )
    rows = {k: np.asarray(plot_dict[f"march_{k}_lam"], dtype=float) for k in ("n", "e", "T")}
    n0 = np.asarray(plot_dict["n_start_lam"], dtype=float)
    e0 = np.asarray(plot_dict["e_start_lam"], dtype=float)
    meters = [  # (curves (n_steps, n_couplings), name, ylabel, collapses)
        (rows["n"] / n0, "n_over_n0", n_lab, number_changing),
        (rows["e"] / e0, "e_over_e0", r"$E / E_0$ (conserved)", False),
        (rows["T"], "T_fit", r"$T_\mathrm{fit}$", True),
    ]

    def _page(file, curves, name, ylabel, *, rescaled):
        if rescaled:
            fig, (ax, ax_r) = plt.subplots(
                2, 1, figsize=(6, 5.5), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
            )
        else:
            fig, ax = plt.subplots(figsize=(6, 4.5))
        ref, devs = curves[:, i_ref], []
        for k, lam in enumerate(lams):
            x = t * lam2[k] if rescaled else t
            color = cmap(k / max(len(lams) - 1, 1))
            ax.plot(x, curves[:, k], color=color, lw=1, label=rf"$\lambda$ = {lam:.3g}")
            if rescaled:
                # the shared window only: outside it np.interp clamps
                m = (x >= t[0]) & (x <= t[-1])
                resid = np.abs(curves[m, k] - np.interp(x[m], t, ref))
                ax_r.plot(x[m], resid, color=color, lw=1)
                devs.append((lam, float(np.max(resid)) if resid.size >= 2 else float("nan")))
        ax.set_xscale("log")  # the prior spans 10^(2w) in rate; a linear clock hides fast couplings
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False, fontsize=7)
        ax.set_title(
            "collapse onto the exact time rescaling" if rescaled else "relaxation per coupling",
            fontsize=9,
        )
        if rescaled:
            LOGGER.info(
                f"Collapse {name}: max |dev. from ref| = "
                + " ".join(f"{lam:.3g}:{d:.2e}" for lam, d in devs)
            )
            ax_r.set_yscale("log")
            ax_r.set_ylabel("|dev. from ref|")
            ax_r.set_xlabel(r"$\lambda^2 t$ (rescaled clock)")
        else:
            ax.set_xlabel(r"$t$ (physical time)")
        fig.tight_layout()
        save_page(fig, file)

    with PdfPages(f"{plot_path}/coupling.pdf") as file:
        for curves, name, ylabel, collapses in meters:
            _page(file, curves, name, ylabel, rescaled=False)
            if collapses:
                _page(file, curves, name, ylabel, rescaled=True)
    save_coupling_npz(
        cfg,
        plot_path,
        couplings=np.asarray(lams, dtype=float),
        lam2=lam2,
        t=t,
        n0=n0,
        e0=e0,
        **{name: curves for curves, name, _, _ in meters},
    )


def _plot_boundary_by_coupling(cfg, plot_path, plot_dict):
    """The coupling-independent f0 fit at every gate row; the gate rejects on the worst."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    lams = plot_dict["gate_couplings"]
    rel = plot_dict["gate_rel_by_coupling"]
    val = plot_dict["gate_val_by_coupling"]
    with PdfPages(f"{plot_path}/pretrain_by_coupling.pdf") as file:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(lams, rel, "-o", ms=3, color="C0", label=r"rel. $L_2(p^2 f, p^2 f_0)$")
        ax.axhline(float(cfg.pretrain.gate_tol), color="C0", ls="--", lw=0.8, label="gate_tol")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"$\lambda$")
        ax.set_ylabel("relative boundary residual")
        handles = ax.get_lines()
        ax_r = ax.twinx()
        handles += ax_r.plot(lams, val, "-s", ms=3, color="C1", label="pretrain val loss")
        val_tol = cfg.pretrain.gate_val_tol
        if val_tol is not None:
            ax_r.axhline(float(val_tol), color="C1", ls="--", lw=0.8)
        ax_r.set_yscale("log")
        ax_r.set_ylabel("pretrain val loss", color="C1")
        ax.legend(handles=handles, frameon=False, fontsize=8, loc="best")
        fig.tight_layout()
        save_page(fig, file)
