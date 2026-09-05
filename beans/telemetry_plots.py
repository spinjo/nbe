"""stepping.pdf rendering for beans.telemetry; matplotlib is imported lazily to stay headless."""

import math

from .telemetry import REASONS

_FIGSIZE = (7.0, 4.0)


def _unzip(points):
    return [p[0] for p in points], [p[1] for p in points]


def _xy(clock, vals):
    # [] = never recorded; anything else is clock-aligned, so strict= catches a desync
    if not vals:
        return [], []
    pts = [
        (x, float(v))
        for x, v in zip(clock, vals, strict=True)
        if v is not None and not math.isnan(v)
    ]
    return _unzip(pts)


def _cumsum(clock, vals, skip=None):
    if not vals:
        return [], []
    drop = {i for i, h in enumerate(skip or ()) if h}
    xs, ys, total = [], [], 0.0
    for i, (x, v) in enumerate(zip(clock, vals, strict=True)):
        if i in drop or v is None or math.isnan(v):
            continue
        total += float(v)
        xs.append(x)
        ys.append(total)
    return xs, ys


def _positive(xs, ys):
    return _unzip([(x, y) for x, y in zip(xs, ys, strict=True) if y > 0])


def _split_signed(xs, ys):
    # (positive branch, |negative| branch): a log axis readable through zero without symlog
    return _positive(xs, ys), _unzip([(x, -y) for x, y in zip(xs, ys, strict=True) if y < 0])


def _draw(ax, xs, ys, *, color="C0", label=None, ls="-"):
    # a marker only for <=2-point curves, which are invisible as a line
    if not xs:
        return False
    kw = {"color": color, "lw": 1.4, "ls": ls}
    if len(xs) <= 2:
        kw.update(marker="o", ms=3)
    ax.plot(xs, ys, label=label, **kw)
    return True


def _draw_signed(ax, xs, ys, *, color="C0", label=None):
    (px, py), (nx, ny) = _split_signed(xs, ys)
    drew = _draw(ax, px, py, color=color, label=label)
    drew |= _draw(ax, nx, ny, color=color, ls="--")
    return drew


def _hlines(ax, values):
    for h in values:
        if h is not None:
            ax.axhline(float(h), color="k", ls="--", lw=0.5)


class _Pages:
    """Page factory for one stepping.pdf: `page` renders, `multi` and its delegates build the
    `draw(ax)` callables it takes, and `refs` holds the guide-line values."""

    def __init__(self, tel, pdf, plt, refs):
        self.tel = tel
        self.pdf = pdf
        self.plt = plt
        self.refs = refs
        self.clock = tel.clock
        self.xlabel = tel.clock_label
        self.logx = tel.log_clock
        self.ns = tel.n_species
        self.cmap = plt.get_cmap("tab10")

    def page(self, cls, subtitle, draw, *, xlabel=None, logx=None):
        # draw(ax) returns True iff it plotted finite data; an empty curve emits no page
        if logx is None:
            logx = self.logx
        fig, ax = self.plt.subplots(figsize=_FIGSIZE)
        if not draw(ax):
            self.plt.close(fig)
            return
        if logx:
            ax.set_xscale("log")
        ax.grid(True, which="major", alpha=0.25)
        ax.set_xlabel(xlabel or self.xlabel)
        fig.suptitle(cls, fontsize=12, fontweight="bold")
        if subtitle:
            ax.set_title(subtitle, fontsize=9)
        if ax.get_legend_handles_labels()[1]:
            ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        self.pdf.savefig(fig)
        self.plt.close(fig)

    def multi(self, series, *, ylabel, scale="linear", hlines=(), signed=False):
        # an entry is a curve name, or (label, values) for a curve computed by the caller
        def draw(ax):
            drew = False
            for i, entry in enumerate(series):
                lbl, vals = (
                    (entry, self.tel.step.get(entry, [])) if isinstance(entry, str) else entry
                )
                xs, ys = _xy(self.clock, vals)
                if signed:
                    drew |= _draw_signed(ax, xs, ys, color=self.cmap(i), label=lbl)
                else:
                    if scale == "log":
                        xs, ys = _positive(xs, ys)
                    drew |= _draw(ax, xs, ys, color=self.cmap(i), label=lbl)
            if drew and (signed or scale == "log"):
                ax.set_yscale("log")
            _hlines(ax, hlines)
            ax.set_ylabel(ylabel)
            return drew

        return draw

    def scalar(self, name, **kw):
        return self.multi([(None, self.tel.step.get(name, []))], **kw)

    def species(self, name, **kw):
        lines = [
            (rf"$p_{j}$" if self.ns > 1 else None, self.tel.get_species_line(name, j))
            for j in range(self.ns)
        ]
        return self.multi(lines, **kw)


def plot_stepping(tel, pdf, refs):
    import matplotlib.pyplot as plt

    if not tel.clock:
        return
    pg = _Pages(tel, pdf, plt, refs)
    _outcome_pages(pg)
    _mc_variance_pages(pg)
    _flux_pages(pg)
    _time_pages(pg)
    _fit_quality_pages(pg)
    _picard_pages(pg)
    _invariant_drift_pages(pg)
    _pin_tracking_pages(pg)
    _stepper_health_pages(pg)
    _flag_timeline(pg)


def _outcome_pages(pg):
    pg.page(
        "Outcome",
        "number density relative to its initial value (conservation meter)",
        pg.scalar("n_over_n0", ylabel=r"$n/n_0$", hlines=(1.0,)),
    )
    pg.page(
        "Outcome",
        "energy density relative to its initial value",
        pg.scalar("e_over_e0", ylabel=r"$e/e_0$", hlines=(1.0,)),
    )
    pg.page(
        "Outcome",
        "number density relative to equilibrium (the freeze-out relic)",
        pg.scalar("n_over_neq", ylabel=r"$n/n_{eq}$", scale="log", hlines=(1.0,)),
    )
    pg.page(
        "Outcome",
        "per-species number density relative to its initial value",
        pg.species("n_over_n0_species", ylabel=r"$n/n_0$", hlines=(pg.refs.get("n_species_unit"),)),
    )
    pg.page(
        "Outcome",
        "per-species number density relative to equilibrium (per-species relic)",
        pg.species("n_over_neq_species", ylabel=r"$n/n_{eq}$", scale="log", hlines=(1.0,)),
    )

    def cumdrift(name, ylabel):
        # a held slot's Picard motion was rolled back, so it must not enter the running sum
        held = pg.tel.step.get("held", [])

        def draw(ax):
            xs, ys = _cumsum(pg.clock, pg.tel.get_species_line(name, 0), skip=held)
            drew = _draw(ax, xs, ys)
            ax.axhline(0.0, color="k", ls="--", lw=0.5)
            ax.set_ylabel(ylabel)
            return drew

        return draw

    pg.page(
        "Outcome",
        "cumulative per-step number drift (running sum over committed slots only, species 0)",
        cumdrift("drift_n", r"$\Sigma\,\mathrm{drift}_n$"),
    )
    pg.page(
        "Outcome",
        "cumulative per-step energy drift (running sum over committed slots only, species 0)",
        cumdrift("drift_E", r"$\Sigma\,\mathrm{drift}_E$"),
    )


def _mc_variance_pages(pg):
    batch = pg.tel.batchsize
    ess_guides = [batch, 0.1 * batch] if batch else ()
    pg.page(
        "MC variance",
        "effective sample size of the collision-flux weights s/q (draws carrying the committed step)",
        pg.species("ess", ylabel="ess", scale="log", hlines=ess_guides),
    )
    pg.page(
        "MC variance",
        "PSIS k̂ tail reliability of the same s/q weights; k>0.7 ⇒ variance untrustworthy",
        pg.species("tail_k", ylabel="pareto-k", hlines=(0.7,)),
    )
    pg.page(
        "MC variance",
        "median per-draw z-score of the collision term, median(|C/H| / std) over the outer samples "
        "(~0.67 at detailed balance; the integral's SNR is ~sqrt(B) larger)",
        pg.species("snr", ylabel="median |C/H| / std (per draw)", scale="log"),
    )
    pg.page(
        "MC variance",
        "IS-integrated MC std over integrated |C/H| (per-sample sampling quality; compare across "
        "runs at equal collision.nsamples — the madnis variance-reduction meter)",
        pg.species("sigma_rel", ylabel="sigma_rel", scale="log"),
    )
    pg.page(
        "MC variance",
        "largest single draw's share of the flux, max|s/q| / Σ|s/q|",
        pg.species("max_share", ylabel="max weight share"),
    )
    pg.page(
        "MC variance",
        "ess of the per-sample solve loss w·r²",
        pg.species("fit_ess", ylabel="fit_ess", scale="log", hlines=ess_guides),
    )


def _flux_pages(pg):
    tel = pg.tel

    def rel_se(channel):
        rate, se = tel.step.get(f"rate_{channel}", []), tel.step.get(f"rate_{channel}_se", [])
        if not rate or not se:
            return []
        return [
            (s / abs(f) if s is not None and f else None) for f, s in zip(rate, se, strict=True)
        ]

    pg.page(
        "Flux",
        "relative MC precision of the collision flux, se/|rate| (the meter that responds to batchsize)",
        pg.multi(
            [(f"rel_se_{c}", rel_se(c)) for c in ("n", "E")],
            ylabel="se / |rate|",
            scale="log",
        ),
    )
    for c, phys in (("n", "number"), ("E", "energy")):
        pg.page(
            "Flux",
            f"fitted {phys}-flux estimate (rate); solid: >0, dashed: <0",
            pg.scalar(f"rate_{c}", ylabel=f"rate_{c}", signed=True),
        )


def _time_pages(pg):
    refs = pg.refs
    pg.page(
        "Time discretization",
        f"step size in {pg.xlabel}; guide lines = dlogx_min / dlogx_max",
        pg.scalar(
            "dt", ylabel="dt", scale="log", hlines=(refs.get("dlogx_min"), refs.get("dlogx_max"))
        ),
    )
    pg.page(
        "Time discretization",
        "embedded local error in the atol/rtol/noise scale; guide = pi tol (accept if err <= tol)",
        pg.scalar(
            "err", ylabel="err (WRMS embedded error)", scale="log", hlines=(refs.get("pi_tol"),)
        ),
    )


def _fit_quality_pages(pg):
    tel = pg.tel

    def fres(ax):
        curve = pg.scalar("fres", ylabel="fres (1 = noise/tol floor)", scale="log", hlines=(1.0,))
        drew = curve(ax)
        conv = tel.step.get("converged", [])
        if drew and conv:
            # npz round-trip stores converged as 0.0/1.0, so test truthiness
            bad = [
                (x, v)
                for x, v, c in zip(pg.clock, tel.step["fres"], conv, strict=True)
                if v is not None and v > 0 and not c
            ]
            if bad:
                ax.plot(*_unzip(bad), "rx", ms=8, label="not converged")
        return drew

    pg.page("Fit quality", "Picard-exit fit residual, normalized so 1 = the noise/tol floor", fres)
    pg.page(
        "Fit quality",
        "number of Picard iterations taken this step",
        pg.scalar("iters", ylabel="Picard iterations"),
    )


def _invariant_drift_pages(pg):
    pg.page(
        "Invariant drift",
        "per-step per-species fractional number drift (solid: >0, dashed: <0)",
        pg.species("drift_n", ylabel="drift_n (dn)", signed=True),
    )
    pg.page(
        "Invariant drift",
        "per-step per-species fractional energy drift (solid: >0, dashed: <0)",
        pg.species("drift_E", ylabel="drift_E (dE)", signed=True),
    )
    pg.page(
        "Invariant drift",
        "worst control point's fractional energy drift over the coupled species -- the per-row "
        "companion to drift_E, which is a prior average and hides a drift that cancels across rows",
        pg.scalar("drift_E_max", ylabel="drift_E_max", scale="log"),
    )
    pg.page(
        "Invariant drift",
        "row spread of the committed energy transfer, max|Δρ-⟨Δρ⟩|/|⟨Δρ⟩| over the coupled species "
        "-- what any meter that averages over the control points first cannot see",
        pg.scalar("drift_E_spread", ylabel="drift_E_spread", scale="log"),
    )
    for c, phys in (("n", "number"), ("E", "energy")):
        pg.page(
            "Invariant drift",
            f"{phys}-moment shift from reject-and-resample, the bias of discarding draws "
            "(solid: >0, dashed: <0)",
            pg.scalar(f"select_bias_{c}", ylabel=f"select_bias_{c}", signed=True),
        )


def _pin_tracking_pages(pg):
    tel, clock, cmap, ns = pg.tel, pg.clock, pg.cmap, pg.ns

    def solve_mot(c):
        motion = pg.species(f"solve_mot_{c}", ylabel=f"solve_mot_{c} / pin_{c}", signed=True)

        def draw(ax):
            drew = motion(ax)
            for j in range(ns):
                xs, ys = _xy(clock, tel.get_species_line(f"pin_{c}", j))
                pts = [(x, abs(y)) for x, y in zip(xs, ys, strict=True) if y]
                if pts:
                    ax.plot(*_unzip(pts), ":", lw=1, color=cmap(j), alpha=0.6)
                    drew = True  # the pin series alone is worth a page
            if drew:
                ax.set_yscale("log")
            return drew

        return draw

    for c, phys in (("n", "number"), ("E", "energy")):
        pg.page(
            "Pin tracking",
            f"{phys} motion of the shape solve (its second-order curvature leak) vs what the pin "
            "then transported (dotted); solid: >0, dashed: <0",
            solve_mot(c),
        )
    pg.page(
        "Pin tracking",
        "Fisher-Rao length of the pin move and the solve iterations it took, species 0 "
        "(physics-scale correction vs runaway)",
        pg.multi(["pin_len", "pin_iters"], ylabel="pin_len / pin_iters"),
    )
    if ns <= 1:
        return

    for c, phys in (("n", "number"), ("E", "energy")):
        pg.page(
            "Pin tracking",
            f"cross-species joint {phys} flux / pin / rate (solid: >0, dashed: <0)",
            pg.multi(
                [f"joint_solve_mot_{c}", f"joint_pin_{c}", f"joint_rate_{c}"],
                ylabel=f"joint {c} (cross-species)",
                signed=True,
            ),
        )


def _stepper_health_pages(pg):
    pg.page(
        "Stepper health",
        "reject-and-retry counts (shrink dt / resample the MC draw)",
        pg.multi(["n_retry_shrink", "n_retry_resample"], ylabel="retries"),
    )
    pg.page(
        "Stepper health",
        "Fisher-Rao step length (distribution-space CFL); guide = cfl_guard",
        pg.scalar("cfl", ylabel="cfl", scale="log", hlines=(pg.refs.get("cfl_guard"),)),
    )
    pg.page(
        "Stepper health",
        "wall-clock seconds spent on the slot",
        pg.scalar("wall_dt", ylabel="wall-clock / slot (s)", scale="log"),
    )
    pg.page(
        "Stepper health",
        "wall split of the committed attempt: collision sampling+integrand vs madnis flow training",
        pg.multi(["wall_coll", "wall_train"], ylabel="wall (s)", scale="log"),
    )
    pg.page(
        "Stepper health",
        "GPU memory: device-wide used (incl. madspace's own allocations) and torch allocator peak",
        pg.multi(["gpu_used_gb", "gpu_peak_gb"], ylabel="GB"),
    )
    pg.page(
        "Stepper health",
        "h·κ Patankar stiffness product (damping 1/(1+c·h·κ)), median over draws",
        pg.species("hkappa", ylabel="h·kappa", scale="log"),
    )


_PICARD_METRICS = [
    ("fres", "fres (fit residual)", True),
    ("cond", "worst cross-species sigma_max / sigma_min", True),
    ("rank_kept", "retained rank of the Fisher design", False),
    ("rank_trunc", "truncated directions of the Fisher design", False),
    ("dof", "damped dof tr(F(F+lambda)^-1); tracks diag_shift where rank cannot", True),
    ("step_scale", "line-search step scale", False),
    ("redchi2", "robust reduced chi^2", True),
    ("sval", "Fisher solve loss", True),
    ("madnis_loss_pre", "madnis flow loss before the step", True),
    ("madnis_loss_post", "madnis flow loss after the step", True),
    # gd reports the raw gradient norm, natgrad the applied update norm -- not comparable
    ("madnis_gnorm", "madnis flow gradient norm", True),
    ("madnis_ess", "madnis regression-weight ESS", False),
]


def _picard_pages(pg):
    from matplotlib.colors import LogNorm, Normalize

    tel, plt, clock = pg.tel, pg.plt, pg.clock
    metrics = [(k, lab, logy) for k, lab, logy in _PICARD_METRICS if tel.picard.get(k, [])]
    if not metrics:
        return
    finite = [c for c in clock if c is not None and not math.isnan(c)]
    lo, hi = (min(finite), max(finite)) if finite else (0.0, 0.0)
    norm = LogNorm(lo, hi) if hi > lo > 0 else Normalize(lo, hi) if hi > lo else None
    cmap = plt.get_cmap("viridis")

    def trajectories(key, label, logy):
        def draw(ax):
            drew = False
            for c, traj in zip(clock, tel.picard.get(key, []), strict=True):
                pts = [
                    (i, v)
                    for i, v in enumerate(traj or ())  # a slot that recorded nothing holds None
                    if v is not None and not math.isnan(v)
                ]
                if logy:
                    pts = [(i, v) for i, v in pts if v > 0]
                if pts:
                    col = cmap(norm(c)) if (norm and c is not None) else cmap(0.5)
                    ax.plot(*_unzip(pts), "-", lw=1.0, color=col)
                    drew = True
            if not drew:
                return False
            if logy:
                ax.set_yscale("log")
            ax.set_ylabel(label)
            if norm:
                sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
                sm.set_array([])
                ax.figure.colorbar(sm, ax=ax, label=pg.xlabel)
            return True

        return draw

    for key, label, logy in metrics:
        pg.page(
            "Picard trajectories",
            "one line per step, coloured by the march clock",
            trajectories(key, label, logy),
            xlabel="Picard iteration",
            logx=False,
        )


def _flag_timeline(pg):
    tel = pg.tel
    flags, reasons = tel.step.get("flag", []), tel.step.get("reason", [])
    if not flags or not reasons:
        return
    held = tel.step.get("held", []) or [None] * len(pg.clock)
    pts = [
        (x, f"{f}/{r or '-'}", bool(h))
        for x, f, r, h in zip(pg.clock, flags, reasons, held, strict=True)
        if f is not None
    ]
    if not pts:
        return
    order = {r: i for i, r in enumerate(REASONS)}
    cats = sorted(
        {c for _, c, _ in pts}, key=lambda c: (order.get(c.split("/", 1)[1], len(order)), c)
    )
    rows = {c: i for i, c in enumerate(cats)}

    def draw(ax):
        # held slots are committed for curve alignment but did not advance the clock; ring them
        for keep, kw in (
            (False, {"s": 10, "color": "C0"}),
            (True, {"s": 34, "fc": "none", "ec": "C3"}),
        ):
            sel = [p for p in pts if p[2] is keep]
            if sel:
                xs, ys = [p[0] for p in sel], [rows[p[1]] for p in sel]
                ax.scatter(xs, ys, label="held" if keep else None, **kw)
        ax.set_yticks(range(len(cats)))
        ax.set_yticklabels(cats, fontsize=7)
        ax.set_ylabel("[flag/reason]")
        return True

    pg.page("Stepper health", "exit flag / reason per step", draw)
