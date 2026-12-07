"""stepping.pdf rendering for experiments.telemetry; matplotlib is imported lazily (headless)."""

import math

_FIGSIZE = (7.0, 4.0)

# Picard exit reasons, healthiest first; cfl and err are post-loop gates that overwrite the rest.
REASONS = (
    "fixed-iters",
    "lag",
    "nonfinite",
    "unstable",
    "unphysical",
    "pin-refused",
    "max-iters",
    "cfl",
    "err",
)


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


def _positive(xs, ys):
    return _unzip([(x, y) for x, y in zip(xs, ys, strict=True) if y > 0])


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
    # |negative| branch dashed: a log axis readable through zero without symlog
    px, py = _positive(xs, ys)
    nx, ny = _unzip([(x, -y) for x, y in zip(xs, ys, strict=True) if y < 0])
    drew = _draw(ax, px, py, color=color, label=label)
    drew |= _draw(ax, nx, ny, color=color, ls="--")
    return drew


def _hlines(ax, values):
    for h in values:
        if h is not None:
            ax.axhline(float(h), color="k", ls="--", lw=0.5)


class Pages:
    """Page factory for one stepping.pdf: page renders, multi and its delegates build the draw(ax)
    callables it takes, and refs holds the guide-line values."""

    def __init__(self, tel, pdf, plt, refs):
        self.tel = tel
        self.pdf = pdf
        self.plt = plt
        self.refs = refs
        self.clock = tel.clock
        self.xlabel = refs["clock_label"]
        self.logx = refs["log_clock"]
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

    def species_lines(self, name, prefix=""):
        tags = [rf"$p_{j}$" for j in range(self.ns)] if self.ns > 1 else [""]
        return [
            (f"{prefix} {tag}".strip() or None, self.tel.species_line(name, j))
            for j, tag in enumerate(tags)
        ]

    def species(self, name, **kw):
        return self.multi(self.species_lines(name), **kw)


def plot_stepping(tel, pdf, refs):
    import matplotlib.pyplot as plt

    if not tel.clock:
        return
    pg = Pages(tel, pdf, plt, refs)
    _outcome_pages(pg)
    _mc_variance_pages(pg)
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
        "number and energy density relative to their initial values",
        pg.multi(
            [
                (r"$n/n_0$", pg.tel.step.get("n_over_n0", [])),
                (r"$e/e_0$", pg.tel.step.get("e_over_e0", [])),
            ],
            ylabel="relative to initial",
            hlines=(1.0,),
        ),
    )


def _mc_variance_pages(pg):
    batch = pg.tel.batchsize
    ess_guides = [batch, 0.1 * batch] if batch else ()
    pg.page(
        "MC variance",
        "effective sample size of the collision-flux weights s/q of the committed step",
        pg.species("ess", ylabel="ess", scale="log", hlines=ess_guides),
    )
    pg.page(
        "MC variance",
        "IS-integrated MC std over integrated |C/H|, comparable at equal collision.nsamples",
        pg.species("sigma_rel", ylabel="sigma_rel", scale="log"),
    )


def _time_pages(pg):
    refs = pg.refs
    pg.page(
        "Time discretization",
        f"step size in {pg.xlabel}; guide lines = dlogx_min / dlogx_max",
        pg.scalar("dt", ylabel="dt", scale="log", hlines=(refs["dlogx_min"], refs["dlogx_max"])),
    )
    pg.page(
        "Time discretization",
        "error estimate in the atol/rtol/noise scale; guide = pi tol (accept if err <= tol)",
        pg.scalar("err", ylabel="err (WRMS error estimate)", scale="log", hlines=(refs["pi_tol"],)),
    )


def _fit_quality_pages(pg):
    pg.page(
        "Fit quality",
        "Picard-exit fit residual, normalized so 1 = the noise/tol floor",
        pg.scalar("fres", ylabel="fres (1 = noise/tol floor)", scale="log", hlines=(1.0,)),
    )
    pg.page(
        "Fit quality",
        "number of Picard iterations taken this step",
        pg.scalar("iters", ylabel="Picard iterations"),
    )


def _invariant_drift_pages(pg):
    for c, phys in (("n", "number"), ("e", "energy")):
        pg.page(
            "Invariant drift",
            f"per-step per-species fractional {phys} drift (solid: >0, dashed: <0)",
            pg.species(f"drift_{c}", ylabel=f"drift_{c} (d{c})", signed=True),
        )
    pg.page(
        "Invariant drift",
        "coupled species: the worst control point's fractional energy drift and the row spread of "
        "the committed energy transfer, both hidden by drift_e's average over the control points",
        pg.multi(
            ["drift_e_max", "drift_e_spread"], ylabel="drift_e_max / drift_e_spread", scale="log"
        ),
    )


def _pin_tracking_pages(pg):
    for c, phys in (("n", "number"), ("e", "energy")):
        pg.page(
            "Pin tracking",
            f"{phys} motion of the shape solve (its curvature leak) vs what the pin then "
            "transported; solid: >0, dashed: <0",
            pg.multi(
                pg.species_lines(f"solve_mot_{c}", "solve") + pg.species_lines(f"pin_{c}", "pin"),
                ylabel=f"solve_mot_{c} / pin_{c}",
                signed=True,
            ),
        )
    pg.page(
        "Pin tracking",
        "Fisher-Rao length of the pin move and the solve iterations it took, worst species "
        "(physics-scale correction vs runaway)",
        pg.multi(["pin_len", "pin_iters"], ylabel="pin_len / pin_iters"),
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
        pg.scalar("cfl", ylabel="cfl", scale="log", hlines=(pg.refs["cfl_guard"],)),
    )
    pg.page(
        "Stepper health",
        "wall-clock per slot, and the committed attempt's collision, madnis-training and pin share",
        pg.multi(
            ["wall_dt", "wall_coll", "wall_train", "wall_pin"], ylabel="wall (s)", scale="log"
        ),
    )
    pg.page(
        "Stepper health",
        "GPU memory: device-wide used (incl. madspace's own allocations) and torch allocator peak",
        pg.multi(["gpu_used_gb", "gpu_peak_gb"], ylabel="GB"),
    )


_PICARD_METRICS = [
    ("fres", "fres (fit residual)", True),
    ("cond", "worst cross-species sigma_max / sigma_min", True),
    ("step_scale", "line-search step scale", False),
    ("rejects", "failed loss tests per step, worst species", False),
    ("redchi2", "robust reduced chi^2", True),
    ("sval", "Fisher solve loss", True),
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
