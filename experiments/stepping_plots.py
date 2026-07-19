"""Shared stepping.pdf builder for experiments/{best,phi4,phi4_n}. Consumes march_steps/
march_history/march_totals/monitor_history; beans/ stays plotting-free. `steps_per_species` is one
march_steps list per species (best/phi4 pass `[march_steps]`; phi4_n passes its list-of-lists
as-is). A page whose data is entirely absent is skipped silently; money/z-trace pages also need
`monitor_history` and are skipped when it's None (telemetry.enabled=false).
"""

import math

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize


def _clock(step):
    return step["t"] if "t" in step else step["x"]


def _dt(step):
    return step.get("dt", step.get("dlogx"))


def _simple_page(
    file,
    series,
    *,
    clock_label,
    log_clock,
    ylabel,
    logy=False,
    hline=None,
    labels=None,
    scatter=False,
):
    """series: [[(x, y), ...], ...], one line/scatter per entry. >1 non-empty entries draw
    tab10-colored with a legend (labels, default $p_i$); exactly one draws in neutral C0, no
    legend."""
    if not any(series):
        return
    multi = sum(1 for s in series if s) > 1
    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots()
    if log_clock:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    for i, pts in enumerate(series):
        if not pts:
            continue
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        color = cmap(i) if multi else "C0"
        lab = labels[i] if labels else (rf"$p_{i}$" if multi else None)
        if scatter:
            ax.scatter(xs, ys, s=10, color=color, label=lab)
        else:
            ax.plot(xs, ys, "-o", ms=3, color=color, label=lab)
    if hline is not None:
        ax.axhline(float(hline), color="k", ls="--", lw=0.5)
    ax.set_xlabel(clock_label)
    ax.set_ylabel(ylabel)
    if multi or (labels is not None and any(labels)):
        ax.legend(frameon=False, fontsize=7)
    fig.savefig(file, format="pdf", bbox_inches="tight")
    plt.close(fig)


def _cumsum(history):
    ts, vals, total = [], [], 0.0
    for t, v, _se in history:
        total += v
        ts.append(t)
        vals.append(total)
    return ts, vals


def _cumsum_from_steps(steps, key):
    # like _cumsum but sourced directly from march_steps (per-step, no _se) -- res_n/res_E's shadow-
    # pin magnitude never reaches monitor_history, only the actually-applied gn/pin do.
    ts, vals, total = [], [], 0.0
    for s in steps:
        v = s.get(key)
        if v is None:
            continue
        total += v
        ts.append(_clock(s))
        vals.append(total)
    return ts, vals


def _cusum_trace(history):
    # running S_k/sqrt(k) as a full per-step trace (monitor.py exposes only raw history; this
    # derived curve is the plotting module's job per the §5.6 gap note)
    ts, sig, s = [], [], 0.0
    for k, (t, v, se) in enumerate(history, start=1):
        s += v / se if se and se > 0 else 0.0
        ts.append(t)
        sig.append(s / math.sqrt(k))
    return ts, sig


_TOTALS_KEY = {"n": "n_total_over_n0", "E": "e_total_over_e0"}
_STEP_KEY = {"n": "n_over_n0", "E": "e_over_e0"}


def _page_conservation(
    file, steps_per_species, totals, *, clock_label, log_clock, n_conserved, e_conserved
):
    multi = len(steps_per_species) > 1
    labels = {
        "n_over_n0": (
            r"$n/n_0$ (conserved: deviation = solver error)"
            if n_conserved
            else r"$n/n_0$ (not conserved by this process: physics + error)"
        ),
        "e_over_e0": (
            r"$E/E_0$ (conserved: deviation = solver error)"
            if e_conserved
            else r"$E/E_0$ (not conserved by this process: physics + error)"
        ),
        "n_over_neq": r"$n/n_\mathrm{eq}$ (relic)",
    }
    for key, label in labels.items():
        series = [
            [(_clock(s), s[key]) for s in sp if s.get(key) is not None] for sp in steps_per_species
        ]
        if not any(series):
            continue
        _simple_page(
            file,
            series,
            clock_label=clock_label,
            log_clock=log_clock,
            ylabel=label,
            hline=(1.0 if key != "n_over_neq" else None),
            labels=[rf"$p_{i}$" for i in range(len(series))] if multi else None,
        )
    if totals:
        for key, tot_label in (
            (_TOTALS_KEY["n"], r"$\sum n_i/\sum n_i(x_0)$ (conserved total)"),
            (_TOTALS_KEY["E"], r"$\sum \rho_i/\sum \rho_i(x_0)$ (conserved total)"),
        ):
            pts = [(s["x"], s[key]) for s in totals if s.get(key) is not None]
            if pts:
                _simple_page(
                    file,
                    [pts],
                    clock_label=clock_label,
                    log_clock=log_clock,
                    ylabel=tot_label,
                    hline=1.0,
                )


def _page_budget(file, steps_per_species, totals, monitor_history, *, clock_label, log_clock):
    if not monitor_history:
        return
    multi = len(steps_per_species) > 1
    for c in ("n", "E"):
        inj_h = monitor_history.get(f"joint_inj_{c}")
        gn_h = monitor_history.get(f"joint_gn_{c}")
        pin_h = monitor_history.get(f"joint_pin_{c}")
        if not (inj_h and gn_h and pin_h):
            continue
        t_inj, sum_inj = _cumsum(inj_h)
        t_gn, sum_gn = _cumsum(gn_h)
        _, sum_pin = _cumsum(pin_h)  # co-ingested with gn (monitor.py:update), same length/order
        closure = [a + b for a, b in zip(sum_gn, sum_pin, strict=True)]
        if multi:
            m_t = [s["x"] for s in totals or [] if s.get(_TOTALS_KEY[c]) is not None]
            m_v = [
                s[_TOTALS_KEY[c]] - 1.0 for s in totals or [] if s.get(_TOTALS_KEY[c]) is not None
            ]
        else:
            key = _STEP_KEY[c]
            steps0 = steps_per_species[0]
            m_t = [_clock(s) for s in steps0 if s.get(key) is not None]
            m_v = [s[key] - 1.0 for s in steps0 if s.get(key) is not None]
        fig, ax = plt.subplots()
        if log_clock:
            ax.set_xscale("log")
        ax.plot(t_inj, sum_inj, "-", lw=1, label=r"$\Sigma$ inj")
        ax.plot(t_gn, sum_gn, "-", lw=1, label=r"$\Sigma$ gn")
        ax.plot(t_gn, sum_pin, "-", lw=1, label=r"$\Sigma$ pin")
        ax.plot(t_gn, closure, "--", lw=1, color="k", label=r"$\Sigma$(gn+pin) closure")
        t_res, sum_res = _cumsum_from_steps(steps_per_species[0], f"res_{c}")
        if t_res:
            # cumulative shadow pin: what a pin would apply this step even when pins are off (or, with
            # pins on, the fresh-target noise-walk null reference the applied pin already absorbs)
            ax.plot(t_res, sum_res, ":", lw=1, color="0.5", label=r"$\Sigma$ res (shadow pin)")
        if m_t:
            ax.plot(m_t, m_v, "r:", lw=1.5, label=rf"measured ${c}/{c}_0-1$")
        ax.axhline(0.0, color="k", lw=0.5, ls="--")
        ax.set_xlabel(clock_label)
        ax.set_ylabel(f"cumulative fractional {c} budget")
        ax.legend(frameon=False, fontsize=7)
        fig.savefig(file, format="pdf", bbox_inches="tight")
        plt.close(fig)


_ZTRACE_KEYS = (
    "joint_flux_n",
    "joint_flux_E",
    "joint_inj_n",
    "joint_inj_E",
    "joint_gn_n",
    "joint_gn_E",
    "joint_pin_n",
    "joint_pin_E",
    "jack_n",
    "jack_E",
    "rich_n",
    "shadow_n",
    "shadow_E",
)


def _page_ztrace(file, monitor_history, *, clock_label, log_clock, n_conserved=True):
    if not monitor_history:
        return
    for key in _ZTRACE_KEYS:
        hist = monitor_history.get(key)
        if not hist:
            continue
        ts, sig = _cusum_trace(hist)
        fig, ax = plt.subplots()
        if log_clock:
            ax.set_xscale("log")
        ax.plot(ts, sig, "-", lw=1, color="C0")
        ax.axhline(3.0, color="k", ls="--", lw=0.5)
        ax.axhline(-3.0, color="k", ls="--", lw=0.5)
        ax.set_xlabel(clock_label)
        label = f"cusum_sig[{key}]"
        if key == "joint_flux_n" and not n_conserved:
            # number flux is secular (not a null quantity) for number-changing processes, so a
            # +-3 crossing here is expected physics, not an alarm
            label += "\n(secular for number-changing processes -- not a null test)"
        ax.set_ylabel(label)
        fig.savefig(file, format="pdf", bbox_inches="tight")
        plt.close(fig)


_REASON_ORDER = ["drift", "n-conv", "mc-floor", "plateau", "diverged", "max-iters", "cfl"]


def _page_flag_timeline(file, pts, *, clock_label, log_clock):
    cats = sorted(
        {c for _, c in pts},
        key=lambda c: (
            _REASON_ORDER.index(c.split("/", 1)[1])
            if c.split("/", 1)[1] in _REASON_ORDER
            else len(_REASON_ORDER),
            c,
        ),
    )
    y = {c: i for i, c in enumerate(cats)}
    fig, ax = plt.subplots()
    if log_clock:
        ax.set_xscale("log")
    ax.scatter([t for t, _ in pts], [y[c] for _, c in pts], s=10, color="C0")
    ax.set_yticks(range(len(cats)))
    ax.set_yticklabels(cats, fontsize=7)
    ax.set_xlabel(clock_label)
    ax.set_ylabel("[flag/reason]")
    fig.savefig(file, format="pdf", bbox_inches="tight")
    plt.close(fig)


def _page_cost(file, steps_per_species, *, clock_label, log_clock):
    steps = steps_per_species[0]  # shared across species -- plot once
    pts = [(t, v) for t, v in ((_clock(s), _dt(s)) for s in steps) if v is not None and v > 0]
    if pts:
        _simple_page(
            file,
            [pts],
            clock_label=clock_label,
            log_clock=log_clock,
            ylabel=r"committed step ($\Delta t$ / $\Delta\log x$)",
            logy=True,
        )
    pts = [(_clock(s), s["iters"]) for s in steps if s.get("iters") is not None]
    if pts:
        _simple_page(
            file, [pts], clock_label=clock_label, log_clock=log_clock, ylabel="Picard iterations"
        )
    shrink = [
        (_clock(s), s["retries_shrink"]) for s in steps if s.get("retries_shrink") is not None
    ]
    resample = [
        (_clock(s), s["retries_resample"]) for s in steps if s.get("retries_resample") is not None
    ]
    if shrink or resample:
        _simple_page(
            file,
            [shrink, resample],
            clock_label=clock_label,
            log_clock=log_clock,
            ylabel="step retries",
            labels=["shrink", "resample"],
        )
    pts = [
        (_clock(s), f"{s['flag']}/{s.get('reason') or '-'}")
        for s in steps
        if s.get("flag") is not None
    ]
    if pts:
        _page_flag_timeline(file, pts, clock_label=clock_label, log_clock=log_clock)


def _page_health(
    file, steps_per_species, march_history, *, clock_label, log_clock, guard, snr_min, pi_tol
):
    steps = steps_per_species[0]
    # fres gets a custom page: the shared line style plus red crosses on not-converged steps
    pts = [
        (_clock(s), s["fres"], s.get("converged"))
        for s in steps
        if s.get("fres") is not None and s["fres"] > 0
    ]
    if pts:
        fig, ax = plt.subplots()
        if log_clock:
            ax.set_xscale("log")
        ax.set_yscale("log")
        ax.plot([t for t, _, _ in pts], [v for _, v, _ in pts], "-o", ms=3, color="C0")
        bad = [(t, v) for t, v, c in pts if c is False]
        if bad:
            ax.plot([t for t, _ in bad], [v for _, v in bad], "rx", ms=8, label="not converged")
            ax.legend(frameon=False, fontsize=7)
        ax.axhline(1.0, color="k", ls="--", lw=0.5)
        ax.set_xlabel(clock_label)
        ax.set_ylabel("fres: normalized fit residual (1 = noise/tol floor)")
        fig.savefig(file, format="pdf", bbox_inches="tight")
        plt.close(fig)
    for key, label, logy, hline in (
        ("cfl", "Fisher-Rao step length", True, guard),
        ("drift_z", "drift_z: median per-sample |C/H|/std", True, snr_min),
        ("err", "err: embedded local error / tol (PI signal)", True, pi_tol),
        ("pin_frac", "pin_frac: residual overlap with pin direction (W-cosine)", False, None),
        (
            "pin_frac_E",
            "pin_frac_E: residual overlap with energy pin direction (W-cosine)",
            False,
            None,
        ),
    ):
        pts = [(_clock(s), s[key]) for s in steps if s.get(key) is not None]
        if logy:
            pts = [(t, v) for t, v in pts if v > 0]
        if pts:
            _simple_page(
                file,
                [pts],
                clock_label=clock_label,
                log_clock=log_clock,
                ylabel=label,
                logy=logy,
                hline=hline,
            )
    for key, label in (
        ("pin_n", r"$\mathrm{pin}_n$ per-step (species 0)"),
        ("pin_E", r"$\mathrm{pin}_E$ per-step (species 0)"),
    ):
        pts = [(_clock(s), s[key]) for s in steps if s.get(key) is not None]
        if pts:
            _simple_page(
                file,
                [pts],
                clock_label=clock_label,
                log_clock=log_clock,
                ylabel=label,
                scatter=True,
            )
    for key, label in (("dn", r"$dn$ per-step (species 0)"), ("dE", r"$dE$ per-step (species 0)")):
        pts = [(_clock(s), s[key][0]) for s in steps if s.get(key) is not None]
        if pts:
            _simple_page(
                file,
                [pts],
                clock_label=clock_label,
                log_clock=log_clock,
                ylabel=label,
                scatter=True,
            )
    if march_history:
        pts = []
        for s, h in zip(steps, march_history, strict=True):
            vals = [e["step_scale"] for e in h if e.get("step_scale") is not None]
            if vals:
                pts.append((_clock(s), sum(vals) / len(vals)))
        if pts:
            _simple_page(
                file,
                [pts],
                clock_label=clock_label,
                log_clock=log_clock,
                ylabel="mean line-search step scale per step",
            )


# DROP grad_norm/loss: line_search can't produce them
_ITER_METRICS = [
    ("fres", "fres: normalized fit residual (1 = noise/tol floor)", True, 1.0),
    ("dn_iter", r"$|\Delta n / n|$ per iter", True, None),
    ("step_scale", "line-search step scale", False, None),
    ("sigma_max", r"$\sigma_\mathrm{max}$", True, None),
    ("sigma_min", r"$\sigma_\mathrm{min}$", True, None),
    ("rank", "solver rank", False, None),
    ("gn_n", r"$\mathrm{gn}_n$ per iteration (species 0)", False, None),
    ("gn_E", r"$\mathrm{gn}_E$ per iteration (species 0)", False, None),
    ("pin_n", r"$\mathrm{pin}_n$ per iteration (species 0)", False, None),
    ("pin_E", r"$\mathrm{pin}_E$ per iteration (species 0)", False, None),
]


def _page_iterations(file, steps_per_species, march_history, *, clock_label, log_clock):
    if not march_history:
        return
    steps0 = steps_per_species[0]
    paired = [(_clock(s), h) for s, h in zip(steps0, march_history, strict=True) if h]
    if not paired:
        return
    clocks = [c for c, _ in paired]
    if log_clock:
        norm = (
            LogNorm(vmin=min(clocks), vmax=max(clocks)) if max(clocks) > min(clocks) > 0 else None
        )
    else:
        norm = Normalize(vmin=min(clocks), vmax=max(clocks)) if max(clocks) > min(clocks) else None
    cmap = plt.get_cmap("viridis")

    def color(c):
        return cmap(norm(c)) if norm else cmap(0.5)

    for key, label, logy, hline in _ITER_METRICS:
        lines = [(c, [(e["iter"], e[key]) for e in h if e.get(key) is not None]) for c, h in paired]
        lines = [(c, pts) for c, pts in lines if pts]
        if not lines:
            continue
        fig, ax = plt.subplots()
        if logy:
            ax.set_yscale("log")
        for c, pts in lines:
            ax.plot([i for i, _ in pts], [v for _, v in pts], "-o", ms=3, color=color(c))
        if hline is not None:
            ax.axhline(hline, color="k", ls="--", lw=0.5)
        ax.set_xlabel("Picard iteration")
        ax.set_ylabel(label)
        if norm:
            sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
            sm.set_array([])
            fig.colorbar(sm, ax=ax, label=clock_label)
        fig.savefig(file, format="pdf", bbox_inches="tight")
        plt.close(fig)


_ITER_SPECIES_METRICS = [
    ("step_scale_by", "line-search step scale"),
    ("rank_by", "solver rank"),
]


def _page_iterations_by_species(file, steps_per_species, march_history, *, clock_label, log_clock):
    # per-species twin of _page_iterations for the *_by lists: one axis per marched species so the
    # neutrino/EM split is visible (the folded step_scale mean = the spurious "1/3", rank min = the
    # EM scalar's flat "1"). One line per committed step, coloured by the march clock.
    if not march_history:
        return
    steps0 = steps_per_species[0]
    paired = [(_clock(s), h) for s, h in zip(steps0, march_history, strict=True) if h]
    if not paired:
        return
    nsp = max(
        (len(e[k]) for _, h in paired for e in h for k, _ in _ITER_SPECIES_METRICS if e.get(k)),
        default=0,
    )
    if nsp <= 1:
        return  # single species -> the folded scalar page already tells the whole story
    clocks = [c for c, _ in paired]
    if log_clock and max(clocks) > min(clocks) > 0:
        norm = LogNorm(vmin=min(clocks), vmax=max(clocks))
    elif not log_clock and max(clocks) > min(clocks):
        norm = Normalize(vmin=min(clocks), vmax=max(clocks))
    else:
        norm = None
    cmap = plt.get_cmap("viridis")

    def color(c):
        return cmap(norm(c)) if norm else cmap(0.5)

    for key, label in _ITER_SPECIES_METRICS:
        fig, axes = plt.subplots(nsp, 1, sharex=True, figsize=(6, 2.2 * nsp), squeeze=False)
        drew = False
        for sp in range(nsp):
            ax = axes[sp, 0]
            for c, h in paired:
                pts = [
                    (e["iter"], e[key][sp])
                    for e in h
                    if e.get(key) and len(e[key]) > sp and e[key][sp] is not None
                ]
                if pts:
                    ax.plot([i for i, _ in pts], [v for _, v in pts], "-o", ms=3, color=color(c))
                    drew = True
            ax.set_ylabel(f"species {sp}")
        if not drew:
            plt.close(fig)
            continue
        axes[-1, 0].set_xlabel("Picard iteration")
        axes[0, 0].set_title(f"{label} (per species)")
        if norm:
            sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
            sm.set_array([])
            fig.colorbar(sm, ax=list(axes[:, 0]), label=clock_label)
        fig.savefig(file, format="pdf", bbox_inches="tight")
        plt.close(fig)


def plot_stepping(
    file,
    steps_per_species,
    *,
    clock_label,
    log_clock,
    cfg,
    totals=None,
    march_history=None,
    monitor_history=None,
    n_conserved=True,
    e_conserved=True,
):
    """Render every §6 stepping.pdf page into the already-open `file` (a PdfPages instance the
    caller owns). `steps_per_species`: list of one march_steps list per species. `totals`:
    phi4_n's march_totals, else None. `n_conserved`/`e_conserved`: caller-supplied physics
    knowledge (species-changing processes don't conserve per-species n/E) -- this module only
    formats the label, stays physics-agnostic otherwise."""
    guard = cfg.evolution.cfl_guard
    snr_min = cfg.picard.snr_min
    pi_tol = float(cfg.evolution.pi.tol) if cfg.evolution.step_control == "pi" else None
    _page_conservation(
        file,
        steps_per_species,
        totals,
        clock_label=clock_label,
        log_clock=log_clock,
        n_conserved=n_conserved,
        e_conserved=e_conserved,
    )
    _page_budget(
        file,
        steps_per_species,
        totals,
        monitor_history,
        clock_label=clock_label,
        log_clock=log_clock,
    )
    _page_ztrace(
        file, monitor_history, clock_label=clock_label, log_clock=log_clock, n_conserved=n_conserved
    )
    _page_cost(file, steps_per_species, clock_label=clock_label, log_clock=log_clock)
    _page_health(
        file,
        steps_per_species,
        march_history,
        clock_label=clock_label,
        log_clock=log_clock,
        guard=guard,
        snr_min=snr_min,
        pi_tol=pi_tol,
    )
    _page_iterations(
        file, steps_per_species, march_history, clock_label=clock_label, log_clock=log_clock
    )
    _page_iterations_by_species(
        file, steps_per_species, march_history, clock_label=clock_label, log_clock=log_clock
    )
