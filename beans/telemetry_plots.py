"""stepping.pdf rendering for beans.telemetry.

matplotlib is imported lazily inside each entry point so `import beans` stays light and
headless-safe. Every page is ONE standalone plot of a single quantity, all the same size/layout
(differing only in x/y axes and content). The page title is the plain "class" (MC variance, Time
discretization, ...); a subtitle explains the y-quantity when not obvious.
"""

import math

from .telemetry import REASONS

# Signed quantities are drawn as log|y| split into a positive and a negative coloured line (rather
# than symlog through zero). A curve with no finite data is skipped rather than emitting a blank page.

_FIGSIZE = (7.0, 4.0)  # every page, so the pdf is a uniform list of plots
_LW = 1.4


def _xy(clock, vals):
    # (xs, ys) dropping slots whose value is None or NaN, so a sparse curve still plots cleanly.
    # [] = never recorded; anything else is clock-aligned by end_step, so strict= catches a desync.
    if not vals:
        return [], []
    xs, ys = [], []
    for x, v in zip(clock, vals, strict=True):
        if v is None:
            continue
        try:
            if math.isnan(float(v)):
                continue
        except (TypeError, ValueError):
            continue
        xs.append(x)
        ys.append(float(v))
    return xs, ys


def _cumsum(clock, vals, skip=None):
    # running sum of a per-step curve, skipping None/NaN holes (for the cumulative-drift meters).
    # `skip` is an optional per-slot curve; truthy entries contribute nothing to the sum.
    if not vals:
        return [], []
    drop = {i for i, h in enumerate(skip or ()) if h}
    pairs = [(x, v) for i, (x, v) in enumerate(zip(clock, vals, strict=True)) if i not in drop]
    xs, ys, tot = [], [], 0.0
    for x, y in zip(*_xy([p[0] for p in pairs], [p[1] for p in pairs]), strict=True):
        tot += y
        xs.append(x)
        ys.append(tot)
    return xs, ys


def _derived(tel, fn, *names):
    """fn(v1, v2, ...) per slot over named step curves; None where an input is missing/NaN or fn is
    undefined there. [] if any curve is absent."""
    cols = [tel.get(n) for n in names]
    if any(not c for c in cols):
        return []
    out = []
    for row in zip(*cols, strict=True):
        try:
            vals = [float(v) for v in row]
        except (TypeError, ValueError):
            out.append(None)
            continue
        if any(math.isnan(v) for v in vals):
            out.append(None)
            continue
        try:
            out.append(fn(*vals))
        except (ValueError, ZeroDivisionError):
            out.append(None)
    return out


def _positive(xs, ys):
    pts = [(x, y) for x, y in zip(xs, ys, strict=True) if y > 0]
    return [p[0] for p in pts], [p[1] for p in pts]


def _split_signed(xs, ys):
    # (positive branch, |negative| branch): a log axis readable through zero without symlog.
    pos = [(x, y) for x, y in zip(xs, ys, strict=True) if y > 0]
    neg = [(x, -y) for x, y in zip(xs, ys, strict=True) if y < 0]
    return ([p[0] for p in pos], [p[1] for p in pos]), ([p[0] for p in neg], [p[1] for p in neg])


def _draw(ax, xs, ys, *, color="C0", label=None, ls="-"):
    # one clean line (no per-point dot); a marker only for <=2-point curves so they stay visible.
    if not xs:
        return False
    kw = {"color": color, "lw": _LW, "ls": ls}
    if len(xs) <= 2:
        kw.update(marker="o", ms=3)
    ax.plot(xs, ys, label=label, **kw)
    return True


def _draw_signed(ax, xs, ys, *, c_pos="C0", c_neg="C3", prefix="", ls_neg="-"):
    # ls_neg dashes the negative branch, for callers that separate the signs by linestyle not colour
    (px, py), (nx, ny) = _split_signed(xs, ys)
    lp, ln = (f"{prefix} > 0", f"{prefix} < 0") if prefix else ("> 0", "< 0")
    drew = _draw(ax, px, py, color=c_pos, label=lp)
    drew |= _draw(ax, nx, ny, color=c_neg, label=ln, ls=ls_neg)
    if drew:
        ax.set_yscale("log")
    return drew


def _hlines(ax, values):
    for h in values:
        if h is not None:
            ax.axhline(float(h), color="k", ls="--", lw=0.5)


def plot_pretrain(tel, pdf):
    # pretrain loss history on the iteration axis. train = Fisher-weighted half-sum over the MC
    # batch, val = UNWEIGHTED half-sum over the deterministic val grid: same fit, different
    # reductions, so the two levels are not comparable (only their trends are).
    import matplotlib.pyplot as plt

    train, val, val_step = (
        tel.get_aux("pretrain_train_loss"),
        tel.get_aux("pretrain_val_loss"),
        tel.get_aux("pretrain_val_step"),
    )
    if not train and not val:
        return
    fig, ax = plt.subplots(figsize=_FIGSIZE)
    val_x = [int(s) for s in val_step]  # recorded alongside val, so index-aligned to it
    drew = False
    series = (
        (range(len(train)), train, "C0", r"train: $\frac{1}{2}\sum w\,r^2$ (MC batch)"),
        (val_x, val, "C1", r"val: $\frac{1}{2}\sum r^2$ (grid, unweighted)"),
    )
    for xs, ys, col, lbl in series:
        drew |= _draw(ax, *_positive(*_xy(list(xs), ys)), color=col, label=lbl)
    if not drew:
        plt.close(fig)
        return
    ax.set_yscale("log")
    ax.grid(True, which="major", alpha=0.25)
    ax.set_xlabel("pretrain iteration")
    ax.set_ylabel(r"$\frac{1}{2}\sum w\,r^2$  /  $\frac{1}{2}\sum r^2$")
    ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Pretrain", fontsize=12, fontweight="bold")
    ax.set_title("equilibrium fit loss at the x0 boundary condition", fontsize=9)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


class _Pages:
    """Page factory for one stepping.pdf: every page is one standalone plot, same size and layout.

    `page` renders; `scalar`/`species`/`multi` return the `draw(ax)` callables it takes.
    """

    def __init__(self, tel, pdf, plt):
        self.tel = tel
        self.pdf = pdf
        self.plt = plt
        self.clock = tel.clock
        self.xlabel = tel.clock_label
        self.logx = tel.log_clock
        self.ns = tel.n_species
        self.cmap = plt.get_cmap("tab10")

    def page(self, cls, subtitle, draw):
        # draw(ax) returns True iff it plotted finite data; an empty curve emits no page
        fig, ax = self.plt.subplots(figsize=_FIGSIZE)
        if not draw(ax):
            self.plt.close(fig)
            return
        if self.logx:
            ax.set_xscale("log")
        ax.grid(True, which="major", alpha=0.25)
        ax.set_xlabel(self.xlabel)
        fig.suptitle(cls, fontsize=12, fontweight="bold")
        if subtitle:
            ax.set_title(subtitle, fontsize=9)
        if ax.get_legend_handles_labels()[1]:
            ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        self.pdf.savefig(fig)
        self.plt.close(fig)

    def scalar(self, name, *, ylabel, scale="linear", hlines=(), signed=False, vals=None):
        # `vals` overrides tel.get(name), for a derived curve
        def draw(ax):
            xs, ys = _xy(self.clock, self.tel.get(name) if vals is None else vals)
            if signed:
                drew = _draw_signed(ax, xs, ys)
            else:
                if scale == "log":
                    xs, ys = _positive(xs, ys)
                drew = _draw(ax, xs, ys)
                if scale == "log" and drew:
                    ax.set_yscale("log")
            _hlines(ax, hlines)
            ax.set_ylabel(ylabel)
            return drew

        return draw

    def species(self, name, *, ylabel, scale="linear", hlines=(), signed=False):
        def draw(ax):
            drew = False
            for j in range(self.ns):
                xs, ys = _xy(self.clock, self.tel.get_species_line(name, j))
                lbl = rf"$p_{j}$" if self.ns > 1 else None
                if signed:
                    # species colour + solid(+)/dashed(-); label the positive branch by species.
                    (px, py), (nx, ny) = _split_signed(xs, ys)
                    d = _draw(ax, px, py, color=self.cmap(j), label=lbl)
                    d |= _draw(ax, nx, ny, color=self.cmap(j), ls="--")
                    drew |= d
                else:
                    if scale == "log":
                        xs, ys = _positive(xs, ys)
                    drew |= _draw(ax, xs, ys, color=self.cmap(j), label=lbl)
            if drew and (scale == "log" or signed):
                ax.set_yscale("log")
            _hlines(ax, hlines)
            ax.set_ylabel(ylabel)
            return drew

        return draw

    def multi(self, series, *, ylabel, scale="linear", hlines=()):
        # series = [(label, colour, vals)], vals None -> tel.get(label)
        def draw(ax):
            drew = False
            for lbl, col, vals in series:
                xs, ys = _xy(self.clock, self.tel.get(lbl) if vals is None else vals)
                if scale == "log":
                    xs, ys = _positive(xs, ys)
                drew |= _draw(ax, xs, ys, color=col, label=lbl)
            if drew and scale == "log":
                ax.set_yscale("log")
            _hlines(ax, hlines)
            ax.set_ylabel(ylabel)
            return drew

        return draw


def plot_stepping(tel, pdf, refs):
    """Render every stepping.pdf page, one section at a time (see the module docstring)."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, Normalize

    if not tel.clock:
        return
    pg = _Pages(tel, pdf, plt)
    _outcome_pages(pg, refs)
    _mc_variance_pages(pg)
    _flux_pages(pg)
    _time_pages(pg, refs)
    _fit_quality_pages(pg)
    # x = Picard iteration, one polyline per step, coloured by clock
    _picard_pages(tel, pdf, plt, LogNorm, Normalize)
    _invariant_drift_pages(pg)
    _pin_tracking_pages(pg)
    _stepper_health_pages(pg, refs)
    _flag_timeline(tel, pdf, plt)


def _outcome_pages(pg, refs):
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
        pg.species("n_over_n0_species", ylabel=r"$n/n_0$", hlines=(refs.get("n_species_unit"),)),
    )
    pg.page(
        "Outcome",
        "per-species number density relative to equilibrium (per-species relic)",
        pg.species("n_over_neq_species", ylabel=r"$n/n_{eq}$", scale="log", hlines=(1.0,)),
    )

    def cumdrift(name, ylabel):
        # a held slot's Picard motion was rolled back, so it must not enter the running sum
        held = pg.tel.get("held")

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
        "median PER-DRAW z-score of the collision term, median(|C/H| / std) over the outer samples "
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
    """The collision-flux estimator and its MC precision."""
    tel = pg.tel
    channels = (("n", "C0"), ("E", "C1"))
    rel_se = {
        c: _derived(tel, lambda f, se: se / abs(f), f"rate_{c}", f"rate_{c}_se")
        for c, _ in channels
    }
    pg.page(
        "Flux",
        "relative MC precision of the collision flux, se/|rate| (the meter that responds to batchsize)",
        pg.multi(
            [(f"rel_se_{c}", col, rel_se[c]) for c, col in channels],
            ylabel="se / |rate|",
            scale="log",
        ),
    )
    for c, phys in (("n", "number"), ("E", "energy")):
        pg.page(
            "Flux",
            f"fitted {phys}-flux estimate (rate); + / − branches on a log axis",
            pg.scalar(f"rate_{c}", ylabel=f"rate_{c}", signed=True),
        )
        # NOT the flux estimator's bias, and not the same ratio in the two channels: see the writer
        # (ODEStepper._record_flux). Both are relative (divided by |a_full|).
        jack_of = {
            "n": r"the step's number ratio $\sum t/\sum g^-$",
            "E": "the target-weighted mean energy per particle",
        }[c]
        pg.page(
            "Flux",
            f"relative jackknife O(1/B) ratio bias of {jack_of}",
            pg.scalar(f"jack_{c}", ylabel=f"jack_{c}", signed=True),
        )


def _time_pages(pg, refs):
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
    tel, clock = pg.tel, pg.clock

    def fres(ax):
        # line points and the not-converged crosses in ONE pass: _xy drops empty slots, so pairing a
        # compacted series against the full converged column would misalign every marker
        xs, ys, bad = [], [], []
        fres = tel.get("fres")
        conv = tel.get("converged") or [None] * len(fres)  # absent curve -> no crosses, not a crash
        for x, v, cc in zip(clock, fres, conv, strict=True):
            if v is None or not (v > 0):
                continue
            xs.append(x)
            ys.append(v)
            if not cc:  # npz round-trip stores converged as 0.0/1.0, so test truthiness
                bad.append((x, v))
        if not xs:
            return False
        _draw(ax, xs, ys)
        if bad:
            ax.plot([b[0] for b in bad], [b[1] for b in bad], "rx", ms=8, label="not converged")
        ax.set_yscale("log")
        ax.axhline(1.0, color="k", ls="--", lw=0.5)
        ax.set_ylabel("fres (1 = noise/tol floor)")
        return True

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
    for c, phys in (("n", "number"), ("E", "energy")):
        pg.page(
            "Invariant drift",
            f"signed {phys}-moment shift from reject-and-resample (bias of discarding draws)",
            pg.scalar(f"select_bias_{c}", ylabel=f"select_bias_{c}", signed=True),
        )
    pg.page(
        "Invariant drift",
        "residual overlap with the number/energy moment direction -- what the shape solve left for "
        "the moment channel (species 0; computed with the pins off too)",
        pg.multi(
            [("pin_load_n", "C0", None), ("pin_load_E", "C1", None)],
            ylabel="pin load (W-cosine)",
        ),
    )


def _pin_tracking_pages(pg):
    tel, clock, cmap, ns = pg.tel, pg.clock, pg.cmap, pg.ns

    def solve_mot(c):
        def draw(ax):
            drew = False
            for j in range(ns):
                xs, ys = _xy(clock, tel.get_species_line(f"solve_mot_{c}", j))
                (sx, sy), (nx, ny) = _split_signed(xs, ys)
                lbl = rf"$p_{j}$" if ns > 1 else "solve_mot > 0"
                drew |= _draw(ax, sx, sy, color=cmap(j), label=lbl)
                drew |= _draw(ax, nx, ny, color=cmap(j), ls="--")
                px, py = _xy(clock, tel.get_species_line(f"pin_{c}", j))
                pp = [(x, abs(y)) for x, y in zip(px, py, strict=True) if y != 0]
                if pp:
                    ax.plot(
                        [p[0] for p in pp], [p[1] for p in pp], ":", lw=1, color=cmap(j), alpha=0.6
                    )
                    drew = True  # the pin series alone is worth a page
            if drew:
                ax.set_yscale("log")
            ax.set_ylabel(f"solve_mot_{c} / pin_{c}")
            return drew

        return draw

    for c, phys in (("n", "number"), ("E", "energy")):
        pg.page(
            "Pin tracking",
            f"solved {phys} method-of-templates flux vs pinned value (dotted); "
            "solid: >0, dashed: <0",
            solve_mot(c),
        )
    pg.page(
        "Pin tracking",
        "Fisher-Rao length of the moment channel's move, species 0 (physics-scale correction vs "
        "runaway)",
        pg.scalar("mom_len", ylabel="mom_len", scale="log"),
    )
    if ns <= 1:
        return

    def joint(c):
        def draw(ax):
            drew = False
            for name, col in (
                (f"joint_solve_mot_{c}", "C0"),
                (f"joint_pin_{c}", "C1"),
                (f"joint_rate_{c}", "C2"),
            ):
                xs, ys = _xy(clock, tel.get(name))
                # one colour per series, so the sign must be carried by the linestyle
                drew |= _draw_signed(ax, xs, ys, c_pos=col, c_neg=col, prefix=name, ls_neg="--")
            ax.set_ylabel(f"joint {c} (cross-species)")
            return drew

        return draw

    for c, phys in (("n", "number"), ("E", "energy")):
        pg.page(
            "Pin tracking",
            f"cross-species joint {phys} flux / pin / rate (solid: >0, dashed: <0)",
            joint(c),
        )


def _stepper_health_pages(pg, refs):
    pg.page(
        "Stepper health",
        "reject-and-retry counts (shrink dt / resample the MC draw)",
        pg.multi(
            [("n_retry_shrink", "C0", None), ("n_retry_resample", "C1", None)], ylabel="retries"
        ),
    )
    pg.page(
        "Stepper health",
        "Fisher-Rao step length (distribution-space CFL); guide = cfl_guard",
        pg.scalar("cfl", ylabel="cfl", scale="log", hlines=(refs.get("cfl_guard"),)),
    )
    pg.page(
        "Stepper health",
        "wall-clock seconds spent on the slot",
        pg.scalar("wall_dt", ylabel="wall-clock / slot (s)", scale="log"),
    )
    pg.page(
        "Stepper health",
        "wall split of the committed attempt: collision sampling+integrand vs madnis flow training",
        pg.multi(
            [("wall_coll", "C0", None), ("wall_train", "C1", None)],
            ylabel="wall (s)",
            scale="log",
        ),
    )
    pg.page(
        "Stepper health",
        "GPU memory: device-wide used (incl. madspace's own allocations) and torch allocator peak",
        pg.multi([("gpu_used_gb", "C0", None), ("gpu_peak_gb", "C1", None)], ylabel="GB"),
    )
    pg.page(
        "Stepper health",
        "h·κ Patankar stiffness product (damping 1/(1+c·h·κ)), median over draws",
        pg.species("hkappa", ylabel="h·kappa", scale="log"),
    )


_PICARD_SPAGHETTI = [
    ("fres", "fres (fit residual)", True),
    ("cond", "worst cross-species sigma_max / sigma_min", True),
    ("rank_kept", "retained rank of the Fisher design", False),
    ("rank_trunc", "truncated directions of the Fisher design", False),
    ("dof", "damped dof tr(F(F+lambda)^-1); tracks diag_shift where rank cannot", True),
    ("step_scale", "line-search step scale", False),
    ("redchi2", "robust reduced chi^2", True),
    ("sval", "Fisher solve loss", True),
    # recorded only under step_control="norm_constraint"; _picard_pages skips absent metrics
    ("tr_norm", "trust-region metric norm of the step", True),
    ("tr_scale", "trust-region scale applied", False),
    ("tr_capped", "trust-region cap active (1 = capped)", False),
    # recorded only when a collision flow is enabled
    ("madnis_loss_pre", "madnis flow loss before the step", True),
    ("madnis_loss_post", "madnis flow loss after the step", True),
    ("madnis_loss_val", "madnis flow held-out loss after the step", True),
    # gd reports the raw grad norm and a constant Adam lr; natgrad the APPLIED update norm
    # (0 on rejection) and the backtracking scale in [0, 1] -- not comparable across modes
    ("madnis_gnorm", "madnis flow gradient / applied-update norm (mode-dependent)", True),
    ("madnis_step_scale", "madnis flow step scale (gd: lr; natgrad: backtracking)", False),
    ("madnis_rank", "madnis flow retained rank", False),
    ("madnis_diag_shift", "madnis LM diag_shift", True),
    ("madnis_cap_frac", "madnis trust-region cap active fraction", False),
    ("madnis_ess", "madnis regression-weight ESS", False),
]


def _picard_pages(tel, pdf, plt, LogNorm, Normalize):
    # One standalone page per Picard metric: a polyline per step over the Picard iterations,
    # coloured by the march clock (colorbar). x-axis is the iteration index, not the clock.
    clock = tel.clock
    metrics = [(k, lab, logy) for k, lab, logy in _PICARD_SPAGHETTI if tel.get_picard(k)]
    if not metrics:
        return
    finite = [c for c in clock if isinstance(c, (int, float)) and not math.isnan(c)]
    if finite and max(finite) > min(finite) > 0:
        norm = LogNorm(vmin=min(finite), vmax=max(finite))
    elif finite and max(finite) > min(finite):
        norm = Normalize(vmin=min(finite), vmax=max(finite))
    else:
        norm = None
    cmap = plt.get_cmap("viridis")
    for key, label, logy in metrics:
        fig, ax = plt.subplots(figsize=_FIGSIZE)
        drew = False
        for c, traj in zip(clock, tel.get_picard(key), strict=True):
            pts = [
                (i, v)
                for i, v in enumerate(traj or ())  # a slot that recorded nothing holds None
                if v is not None and not (isinstance(v, float) and math.isnan(v))
            ]
            if logy:
                pts = [(i, v) for i, v in pts if v > 0]
            if pts:
                col = cmap(norm(c)) if (norm and c is not None) else cmap(0.5)
                ax.plot([p[0] for p in pts], [p[1] for p in pts], "-", lw=1.0, color=col)
                drew = True
        if not drew:
            plt.close(fig)
            continue
        if logy:
            ax.set_yscale("log")
        ax.grid(True, which="major", alpha=0.25)
        ax.set_xlabel("Picard iteration")
        ax.set_ylabel(label)
        fig.suptitle("Picard trajectories", fontsize=12, fontweight="bold")
        ax.set_title("one line per step, coloured by the march clock", fontsize=9)
        if norm:
            sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
            sm.set_array([])
            fig.colorbar(sm, ax=ax, label=tel.clock_label)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)


def _flag_timeline(tel, pdf, plt):
    # Event scatter: markers are the point here (not per-point dots on a curve), so they stay.
    clock = tel.clock
    flags, reasons = tel.get("flag"), tel.get("reason")
    if not flags or not reasons:
        return
    held = tel.get("held") or [None] * len(clock)
    pts = []
    for x, f, r, h in zip(clock, flags, reasons, held, strict=True):
        if f is None:
            continue
        pts.append((x, f"{f}/{r or '-'}", bool(h)))
    if not pts:
        return
    cats = sorted(
        {c for _, c, _ in pts},
        key=lambda c: (
            REASONS.index(c.split("/", 1)[1]) if c.split("/", 1)[1] in REASONS else len(REASONS),
            c,
        ),
    )
    y = {c: i for i, c in enumerate(cats)}
    fig, ax = plt.subplots(figsize=_FIGSIZE)
    if tel.log_clock:
        ax.set_xscale("log")
    # held slots are committed for curve alignment but did not advance the clock; ring them
    for keep, kw in (
        (False, {"s": 10, "color": "C0"}),
        (True, {"s": 34, "fc": "none", "ec": "C3"}),
    ):
        sel = [p for p in pts if p[2] is keep]
        if sel:
            ax.scatter(
                [p[0] for p in sel],
                [y[p[1]] for p in sel],
                label="held" if keep else None,
                **kw,
            )
    ax.set_yticks(range(len(cats)))
    ax.set_yticklabels(cats, fontsize=7)
    ax.grid(True, which="major", axis="x", alpha=0.25)
    ax.set_xlabel(tel.clock_label)
    ax.set_ylabel("[flag/reason]")
    if ax.get_legend_handles_labels()[1]:
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Stepper health", fontsize=12, fontweight="bold")
    ax.set_title("exit flag / reason per step", fontsize=9)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)
