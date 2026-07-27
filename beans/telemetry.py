"""Single-run stepping telemetry: collect every per-step / per-Picard metric curve, format the
per-step log line, render stepping.pdf, and persist run.npz.

One instance per march, owned by the experiment and passed to ODEStepper + run_march. The class is
GENERIC w.r.t. conservation (it never knows or labels which quantities are conserved) and single-run
(no cross-run/seed aggregation). It stores only curves -- every whole-run number (min/max/fraction/
significance) is a report-time derivation of these.

Slot lifecycle:
  begin_step()            # ODEStepper.run_step entry; re-begin DISCARDS the open scratch, so a
                          # rejected retry attempt's records vanish (only the committed slot lands)
  rec(name, value)        # per-step scalar (float/int/bool/str), last-write-wins within the slot
  rec_species(name, seq)  # per-step per-species vector (list; None holes allowed)
  rec_iter(name, value)   # append one value to this slot's Picard trajectory for `name` (scalar)
  end_step(clock)         # experiment call, once per yielded slot: commits the scratch and pads
                          # every known curve to keep all curves index-aligned to `clock`

Curves auto-register on first `rec`; there is no fixed schema (the metric names in TELEMETRY_PLAN
are convention). Held slots ARE committed (with held=True) so curves stay aligned and the flag
timeline still shows them.
"""

import math

import torch

# fractional-drift values are O(1); a stored magnitude beyond this is a numerical blowup. The
# selection-bias ingest winsorizes at this so downstream sd/plot arithmetic can't overflow.
_SANITY_ABS = 1e3


def max_share(weights):
    """Largest single-sample weight fraction max(w)/sum(w) of an importance-sampling weight vector
    ("one draw carries X% of the estimate"). Companion to ess/pareto_k from the same weights."""
    w = torch.as_tensor(weights).reshape(-1).double().abs()
    w = w[torch.isfinite(w)]
    s = float(w.sum())
    return float(w.max()) / s if (w.numel() and s > 0) else float("nan")


def _gpdfit(x):
    # Generalized-Pareto shape k for the positive exceedances x (ascending), Zhang & Stephens (2009)
    # empirical-Bayes profile estimator (the PSIS `khat` fit; ~arviz._gpdfit). k>0.7 => the IS
    # estimator's variance is unreliable.
    n = int(x.numel())
    m = 30 + int(math.isqrt(n))
    j = torch.arange(1, m + 1, dtype=torch.double)
    b = 1.0 - torch.sqrt(m / (j - 0.5))
    b = b / (3.0 * x[int(n / 4 + 0.5) - 1])  # scale by the lower-quartile exceedance
    b = b + 1.0 / x[-1]
    k = torch.log1p(-b[:, None] * x[None, :]).mean(dim=1)  # k(b) per grid point
    length = n * (torch.log(-(b / k)) - k - 1.0)  # profile log-likelihood (up to a constant)
    weights = 1.0 / torch.exp(length - length[:, None]).sum(dim=1)
    weights = weights / weights.sum()
    b_post = float((b * weights).sum())
    k_post = float(torch.log1p(-b_post * x).mean())
    prior_k = 10.0
    return (n * k_post + prior_k * 0.5) / (n + prior_k)  # weak prior toward 0.5


def pareto_k(weights, tail_frac=0.2):
    """PSIS Pareto-k (khat) of the importance weights w = 1/(q*g): fit a generalized Pareto to the
    upper tail. k <~ 0.5 reliable, 0.5-0.7 marginal, > 0.7 the IS estimator is unreliable (a fat
    tail one ess can miss). Returns nan when the batch is too small to fit."""
    w = torch.as_tensor(weights).reshape(-1).double()
    w = w[torch.isfinite(w)]
    n = w.numel()
    if n < 20:
        return float("nan")
    x, _ = torch.sort(w)
    m = int(min(tail_frac * n, 3.0 * math.sqrt(n)))
    if m < 5:
        return float("nan")
    threshold = x[n - m - 1]
    exc = x[n - m :] - threshold
    exc = exc[exc > 0]
    if exc.numel() < 5:
        return float("nan")
    return _gpdfit(exc)


class Telemetry:
    """Per-march metric-curve collector (see module docstring). Stores step scalars, per-species
    step vectors, and per-Picard ragged trajectories; nothing else."""

    def __init__(self, n_species, *, clock_label="clock", log_clock=False):
        self.n_species = int(n_species)
        self.clock_label = clock_label
        self.log_clock = log_clock
        self.clock = []
        self.step = {}  # name -> [scalar|None, ...]  (len == len(clock))
        self.species = {}  # name -> [ [per-species...]|None, ... ]
        self.picard = {}  # name -> [ [per-iter scalar...], ... ]  (one trajectory per slot)
        self._reset_scratch()

    def _reset_scratch(self):
        self._sstep = {}
        self._sspec = {}
        self._spic = {}

    # --- collection ---------------------------------------------------------------------------

    def begin_step(self):
        """Open a fresh slot scratch. Re-calling before end_step discards the previous scratch (a
        rejected retry attempt): only committed slots reach the stored curves."""
        self._reset_scratch()

    def rec(self, name, value):
        self._sstep[name] = value

    def rec_species(self, name, seq):
        self._sspec[name] = list(seq) if seq is not None else None

    def rec_iter(self, name, value):
        self._spic.setdefault(name, []).append(value)

    def end_step(self, clock):
        """Commit the open scratch as one slot at march-time `clock`, back-padding any newly-seen
        curve with None so every curve stays aligned to the clock axis."""
        n = len(self.clock)
        for store, scratch in (
            (self.step, self._sstep),
            (self.species, self._sspec),
            (self.picard, self._spic),
        ):
            for name in scratch:
                if name not in store:
                    store[name] = [None] * n  # back-pad to the current slot count
            for name, col in store.items():
                col.append(scratch.get(name))
        self.clock.append(clock)
        self._reset_scratch()

    # --- access -------------------------------------------------------------------------------

    def n_steps(self):
        return len(self.clock)

    def get(self, name):
        return self.step.get(name, [])

    def get_species(self, name):
        return self.species.get(name, [])

    def get_species_line(self, name, j):
        """Column j of a per-species curve as a flat list (None where the slot/species is absent)."""
        return [
            (v[j] if v is not None and j < len(v) else None) for v in self.species.get(name, [])
        ]

    def get_picard(self, name):
        return self.picard.get(name, [])

    def current(self, name):
        """The open (not-yet-committed) slot's step scalar for `name` (None if unset)."""
        return self._sstep.get(name)

    def current_species(self, name):
        """The open slot's per-species vector for `name` (None if unset)."""
        return self._sspec.get(name)

    def current_picard(self, name):
        """The open slot's Picard trajectory for `name` (empty list if unset)."""
        return self._spic.get(name, [])

    def has(self, name):
        return name in self.step or name in self.species or name in self.picard

    # --- logging ------------------------------------------------------------------------------

    def step_line(self, clock_str, extra=""):
        """Canonical per-step INFO line from the OPEN slot scratch: n/n0, e/e0 (axis A) plus one
        meter per other axis (ess, err, fres, dn/dE, dt/it/flag). Fields absent from the scratch
        are omitted. `extra` is a caller-built physics suffix inserted after e/e0."""
        s, sp = self._sstep, self._sspec

        def spec0(name):
            v = sp.get(name)
            return v[0] if v else None

        parts = [clock_str]
        if s.get("dt") is not None:
            parts.append(f"dt={s['dt']:.3g}")
        if s.get("iters") is not None:
            parts.append(f"it={s['iters']}")
        parts.append(f"[{s.get('flag')}/{s.get('reason') or '-'}]")
        parts.append(f"n/n0={s.get('n_over_n0', float('nan')):.5f}")
        parts.append(f"e/e0={s.get('e_over_e0', float('nan')):.5f}")
        if extra:
            parts.append(extra)
        dn, dE = spec0("drift_n"), spec0("drift_E")
        if dn is not None:
            parts.append(f"dn={dn:+.1e}")
        if dE is not None:
            parts.append(f"dE={dE:+.1e}")
        ess = [e for e in (sp.get("ess") or []) if e is not None]
        if ess:
            parts.append(f"ess={min(ess):.0f}")
        if s.get("err") is not None:
            parts.append(f"err={s['err']:.2g}")
        if s.get("fres") is not None:
            parts.append(f"fres={s['fres']:.3g}")
        return " ".join(parts)

    # --- persistence --------------------------------------------------------------------------

    @staticmethod
    def _to_float(v):
        if v is None:
            return math.nan
        if isinstance(v, bool):
            return 1.0 if v else 0.0
        return float(v)

    def save_npz(self, path):
        """Persist every curve to a single npz. Scalar step curves -> float64 with NaN holes;
        string curves (flag/reason) -> int16 codes + a `legend/<name>` string array; per-species
        curves -> (n_steps, n_species) NaN-padded; per-Picard curves -> flat `<name>_vals` +
        per-slot `<name>_lens`. Strictly single-run."""
        import numpy as np

        out = {
            "clock": np.asarray([self._to_float(c) for c in self.clock], dtype=np.float64),
            "meta/n_species": np.asarray(self.n_species),
            "meta/clock_label": np.asarray(self.clock_label),
            "meta/log_clock": np.asarray(1 if self.log_clock else 0),
        }
        n = len(self.clock)
        for name, col in self.step.items():
            if any(isinstance(v, str) for v in col if v is not None):
                legend = sorted({v for v in col if isinstance(v, str)})
                code = {v: i for i, v in enumerate(legend)}
                out[f"step/{name}"] = np.asarray([code.get(v, -1) for v in col], dtype=np.int16)
                out[f"legend/{name}"] = np.asarray(legend, dtype=object)
            else:
                out[f"step/{name}"] = np.asarray([self._to_float(v) for v in col], dtype=np.float64)
        for name, col in self.species.items():
            arr = np.full((n, self.n_species), np.nan, dtype=np.float64)
            for i, row in enumerate(col):
                if row is None:
                    continue
                for j, v in enumerate(row[: self.n_species]):
                    arr[i, j] = self._to_float(v)
            out[f"spec/{name}"] = arr
        for name, col in self.picard.items():
            lens = np.asarray([len(traj) for traj in col], dtype=np.int64)
            flat = [self._to_float(v) for traj in col for v in traj]
            out[f"picard/{name}_vals"] = np.asarray(flat, dtype=np.float64)
            out[f"picard/{name}_lens"] = lens
        np.savez_compressed(path, **out)

    @classmethod
    def load_npz(cls, path):
        """Reconstruct a Telemetry from save_npz output (post-hoc analysis + round-trip tests).
        NaN holes become None; coded string curves are decoded via their legend."""
        import numpy as np

        data = np.load(path, allow_pickle=True)
        n_species = int(data["meta/n_species"])
        clock_label = str(data["meta/clock_label"])
        log_clock = bool(int(data["meta/log_clock"]))
        tel = cls(n_species, clock_label=clock_label, log_clock=log_clock)
        tel.clock = [None if math.isnan(c) else float(c) for c in data["clock"]]
        n = len(tel.clock)
        for key in data.files:
            if key.startswith("step/"):
                name = key[len("step/") :]
                if f"legend/{name}" in data.files:
                    legend = [str(v) for v in data[f"legend/{name}"]]
                    tel.step[name] = [(legend[int(c)] if int(c) >= 0 else None) for c in data[key]]
                else:
                    tel.step[name] = [None if math.isnan(v) else float(v) for v in data[key]]
            elif key.startswith("spec/"):
                name = key[len("spec/") :]
                arr = data[key]
                tel.species[name] = [
                    [None if math.isnan(v) else float(v) for v in arr[i]] for i in range(n)
                ]
            elif key.startswith("picard/") and key.endswith("_vals"):
                name = key[len("picard/") : -len("_vals")]
                lens = data[f"picard/{name}_lens"]
                flat = [None if math.isnan(v) else float(v) for v in data[key]]
                col, pos = [], 0
                for length in lens:
                    col.append(flat[pos : pos + int(length)])
                    pos += int(length)
                tel.picard[name] = col
        return tel

    # --- plotting (implemented in _plot.py-style body below) ----------------------------------

    def plot(self, pdf, *, refs=None):
        """Render stepping.pdf into the caller-owned PdfPages `pdf`: one standalone plot per page,
        every page the same size/layout. `refs` is an optional dict of reference values for guide
        lines (batchsize, pi_tol, dlogx_min/max, cfl_guard); telemetry never reads
        cfg itself. Implemented in the plotting section below (matplotlib imported lazily so
        `import beans` stays light/headless-safe)."""
        _plot_stepping(self, pdf, refs or {})


# ==================================================================================================
# Plotting (stepping.pdf). matplotlib is imported lazily inside the body so `import beans` stays
# light and headless-safe. Every page is ONE standalone plot of a single quantity, all the same
# size/layout (differing only in x/y axes and content). The page title is the plain "class"
# (MC variance, Time discretization, ...); a subtitle explains the y-quantity when not obvious.
# Signed quantities are drawn as log|y| split into a positive and a negative coloured line (rather
# than symlog through zero). A curve with no finite data is skipped rather than emitting a blank page.
# ==================================================================================================

_FIGSIZE = (7.0, 4.0)  # every page, so the pdf is a uniform list of plots
_LW = 1.4


def _xy(clock, vals):
    # (xs, ys) dropping slots whose value is None or NaN, so a sparse curve still plots cleanly.
    xs, ys = [], []
    for x, v in zip(clock, vals, strict=False):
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


def _cumsum(clock, vals):
    # running sum of a per-step curve, skipping None/NaN holes (for the cumulative-drift meters).
    xs, ys, tot = [], [], 0.0
    for x, v in zip(clock, vals, strict=False):
        if v is None:
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if math.isnan(fv):
            continue
        tot += fv
        xs.append(x)
        ys.append(tot)
    return xs, ys


def _draw(ax, xs, ys, *, color="C0", label=None, ls="-"):
    # one clean line (no per-point dot); a marker only for <=2-point curves so they stay visible.
    if not xs:
        return False
    kw = {"color": color, "lw": _LW, "ls": ls}
    if len(xs) <= 2:
        kw.update(marker="o", ms=3)
    ax.plot(xs, ys, label=label, **kw)
    return True


def _draw_signed(ax, xs, ys, *, c_pos="C0", c_neg="C3", prefix=""):
    # log|y| split into a positive and a |negative| line (readable through zero without symlog).
    pos = [(x, y) for x, y in zip(xs, ys, strict=True) if y > 0]
    neg = [(x, -y) for x, y in zip(xs, ys, strict=True) if y < 0]
    lp, ln = (f"{prefix} > 0", f"{prefix} < 0") if prefix else ("> 0", "< 0")
    drew = _draw(ax, [p[0] for p in pos], [p[1] for p in pos], color=c_pos, label=lp)
    drew |= _draw(ax, [p[0] for p in neg], [p[1] for p in neg], color=c_neg, label=ln)
    if drew:
        ax.set_yscale("log")
    return drew


def _hlines(ax, values):
    for h in values:
        if h is not None:
            ax.axhline(float(h), color="k", ls="--", lw=0.5)


def _plot_stepping(tel, pdf, refs):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, Normalize

    clock = tel.clock
    if not clock:
        return
    xlabel = tel.clock_label
    logx = tel.log_clock
    ns = tel.n_species
    cmap = plt.get_cmap("tab10")

    def page(cls, subtitle, draw):
        # standardised single-plot page; draw(ax) returns True iff it plotted finite data.
        fig, ax = plt.subplots(figsize=_FIGSIZE)
        if not draw(ax):
            plt.close(fig)
            return
        if logx:
            ax.set_xscale("log")
        ax.grid(True, which="major", alpha=0.25)
        ax.set_xlabel(xlabel)
        fig.suptitle(cls, fontsize=12, fontweight="bold")
        if subtitle:
            ax.set_title(subtitle, fontsize=9)
        if ax.get_legend_handles_labels()[1]:
            ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

    def step_line(name, *, ylabel, scale="linear", hlines=(), signed=False):
        def draw(ax):
            xs, ys = _xy(clock, tel.get(name))
            if signed:
                drew = _draw_signed(ax, xs, ys)
            else:
                if scale == "log":
                    xy = [(x, y) for x, y in zip(xs, ys, strict=True) if y > 0]
                    xs2, ys2 = ([p[0] for p in xy], [p[1] for p in xy]) if xy else ([], [])
                else:
                    xs2, ys2 = xs, ys
                drew = _draw(ax, xs2, ys2)
                if scale == "log" and drew:
                    ax.set_yscale("log")
            _hlines(ax, hlines)
            ax.set_ylabel(ylabel)
            return drew

        return draw

    def species_line(name, *, ylabel, scale="linear", hlines=(), signed=False):
        def draw(ax):
            drew = False
            for j in range(ns):
                xs, ys = _xy(clock, tel.get_species_line(name, j))
                lbl = rf"$p_{j}$" if ns > 1 else None
                if signed:
                    # species colour + solid(+)/dashed(-); label the positive branch by species.
                    pos = [(x, y) for x, y in zip(xs, ys, strict=True) if y > 0]
                    neg = [(x, -y) for x, y in zip(xs, ys, strict=True) if y < 0]
                    d = _draw(
                        ax, [p[0] for p in pos], [p[1] for p in pos], color=cmap(j), label=lbl
                    )
                    d |= _draw(ax, [p[0] for p in neg], [p[1] for p in neg], color=cmap(j), ls="--")
                    drew |= d
                else:
                    if scale == "log":
                        xy = [(x, y) for x, y in zip(xs, ys, strict=True) if y > 0]
                        xs, ys = ([p[0] for p in xy], [p[1] for p in xy]) if xy else ([], [])
                    drew |= _draw(ax, xs, ys, color=cmap(j), label=lbl)
            if drew and (scale == "log" or signed):
                ax.set_yscale("log")
            _hlines(ax, hlines)
            ax.set_ylabel(ylabel)
            return drew

        return draw

    # === Outcome ===============================================================================
    page(
        "Outcome",
        "number density relative to its initial value (conservation meter)",
        step_line("n_over_n0", ylabel=r"$n/n_0$", hlines=(1.0,)),
    )
    page(
        "Outcome",
        "energy density relative to its initial value",
        step_line("e_over_e0", ylabel=r"$e/e_0$", hlines=(1.0,)),
    )

    def _cumdrift(name, ylabel):
        def draw(ax):
            xs, ys = _cumsum(clock, tel.get_species_line(name, 0))
            drew = _draw(ax, xs, ys)
            ax.axhline(0.0, color="k", ls="--", lw=0.5)
            ax.set_ylabel(ylabel)
            return drew

        return draw

    page(
        "Outcome",
        "cumulative per-step number drift (running sum, species 0)",
        _cumdrift("drift_n", r"$\Sigma\,\mathrm{drift}_n$"),
    )
    page(
        "Outcome",
        "cumulative per-step energy drift (running sum, species 0)",
        _cumdrift("drift_E", r"$\Sigma\,\mathrm{drift}_E$"),
    )

    # === MC variance ===========================================================================
    batch = refs.get("batchsize")
    page(
        "MC variance",
        "effective sample size of the IS weights (how many draws effectively contribute)",
        species_line(
            "ess", ylabel="ess", scale="log", hlines=([batch, 0.1 * batch] if batch else ())
        ),
    )
    page(
        "MC variance",
        "PSIS k̂ tail reliability of the IS weights; k>0.7 ⇒ variance untrustworthy",
        species_line("tail_k", ylabel="pareto-k", hlines=(0.7,)),
    )
    page(
        "MC variance",
        "|C/H| / MC-std of the collision-integral estimate (flux above its noise)",
        species_line("snr", ylabel="snr", scale="log"),
    )
    page(
        "MC variance",
        "largest single draw's weight fraction max(w)/Σw",
        species_line("max_share", ylabel="max weight share"),
    )

    # === Flux reproducibility (rate and its independent shadow recomputation) ===================
    for c, phys in (("n", "number"), ("E", "energy")):
        page(
            "Flux reproducibility",
            f"fitted {phys}-flux estimate (rate); + / − branches on a log axis",
            step_line(f"rate_{c}", ylabel=f"rate_{c}", signed=True),
        )
        page(
            "Flux reproducibility",
            f"independent recomputation of the {phys} flux (reproducibility check vs rate)",
            step_line(f"shadow_{c}", ylabel=f"shadow_{c}", signed=True),
        )
        page(
            "Flux reproducibility",
            f"jackknife ratio-bias of the {phys}-flux IS ratio estimator",
            step_line(f"jack_{c}", ylabel=f"jack_{c}", signed=True),
        )

    # === Time discretization ===================================================================
    page(
        "Time discretization",
        "step size Δ(logx); guide lines = dlogx_min / dlogx_max",
        step_line(
            "dt", ylabel="dt", scale="log", hlines=(refs.get("dlogx_min"), refs.get("dlogx_max"))
        ),
    )
    page(
        "Time discretization",
        "embedded local-error estimate / tol (the PI-controller accept/reject quantity)",
        step_line("err", ylabel="err (embedded / tol)", scale="log", hlines=(refs.get("pi_tol"),)),
    )

    # === Fit quality ===========================================================================
    def _fres(ax):
        fx, fy = _xy(clock, tel.get("fres"))
        fxy = [(x, y) for x, y in zip(fx, fy, strict=True) if y > 0]
        if not fxy:
            ax.set_ylabel("fres (1 = noise/tol floor)")
            return False
        _draw(ax, [p[0] for p in fxy], [p[1] for p in fxy])
        conv = tel.get("converged")
        bad = [
            (x, y)
            for (x, y), cc in zip(zip(fx, fy, strict=True), conv, strict=False)
            if cc is False and y > 0
        ]
        if bad:
            ax.plot([p[0] for p in bad], [p[1] for p in bad], "rx", ms=8, label="not converged")
        ax.set_yscale("log")
        ax.axhline(1.0, color="k", ls="--", lw=0.5)
        ax.set_ylabel("fres (1 = noise/tol floor)")
        return True

    page("Fit quality", "Picard-exit fit residual, normalized so 1 = the noise/tol floor", _fres)
    page(
        "Fit quality",
        "number of Picard iterations taken this step",
        step_line("iters", ylabel="Picard iterations"),
    )

    # === Picard trajectories (x = Picard iteration, one polyline per step, coloured by clock) ===
    _picard_pages(tel, pdf, plt, LogNorm, Normalize)

    # === Invariant drift =======================================================================
    page(
        "Invariant drift",
        "per-step per-species fractional number drift (solid: >0, dashed: <0)",
        species_line("drift_n", ylabel="drift_n (dn)", signed=True),
    )
    page(
        "Invariant drift",
        "per-step per-species fractional energy drift (solid: >0, dashed: <0)",
        species_line("drift_E", ylabel="drift_E (dE)", signed=True),
    )
    for c, phys in (("n", "number"), ("E", "energy")):
        page(
            "Invariant drift",
            f"signed {phys}-moment shift from reject-and-resample (bias of discarding draws)",
            step_line(f"select_bias_{c}", ylabel=f"select_bias_{c}", signed=True),
        )

    def _pin_load(ax):
        drew = False
        for c, col in (("n", "C0"), ("E", "C1")):
            xs, ys = _xy(clock, tel.get(f"pin_load_{c}"))
            drew |= _draw(ax, xs, ys, color=col, label=f"pin_load_{c}")
        ax.set_ylabel("pin load (W-cosine)")
        return drew

    page(
        "Invariant drift",
        "how hard the conservation pin (Lagrange constraint) is pulling",
        _pin_load,
    )

    # === Pin tracking ==========================================================================
    def _solve_mot(ax):
        drew = False
        for j in range(ns):
            xs, ys = _xy(clock, tel.get_species_line("solve_mot_n", j))
            pos = [(x, y) for x, y in zip(xs, ys, strict=True) if y > 0]
            neg = [(x, -y) for x, y in zip(xs, ys, strict=True) if y < 0]
            lbl = rf"$p_{j}$" if ns > 1 else "solve_mot > 0"
            drew |= _draw(ax, [p[0] for p in pos], [p[1] for p in pos], color=cmap(j), label=lbl)
            drew |= _draw(ax, [p[0] for p in neg], [p[1] for p in neg], color=cmap(j), ls="--")
            px, py = _xy(clock, tel.get_species_line("pin_n", j))
            pp = [(x, abs(y)) for x, y in zip(px, py, strict=True) if y != 0]
            if pp:
                ax.plot([p[0] for p in pp], [p[1] for p in pp], ":", lw=1, color=cmap(j), alpha=0.6)
        if drew:
            ax.set_yscale("log")
        ax.set_ylabel("solve_mot_n / pin_n")
        return drew

    page(
        "Pin tracking",
        "solved method-of-templates flux vs pinned value (dotted); solid: >0, dashed: <0",
        _solve_mot,
    )

    if ns > 1:

        def _joint(ax):
            drew = False
            for name, col in (
                ("joint_solve_mot_n", "C0"),
                ("joint_pin_n", "C1"),
                ("joint_rate_n", "C2"),
            ):
                xs, ys = _xy(clock, tel.get(name))
                drew |= _draw_signed(ax, xs, ys, c_pos=col, c_neg=col, prefix=name)
            ax.set_ylabel("joint (cross-species)")
            return drew

        page(
            "Pin tracking", "cross-species joint flux / pin / rate (solid: >0, dashed: <0)", _joint
        )

    # === Stepper health ========================================================================
    def _retries(ax):
        drew = False
        for name, col in (("n_retry_shrink", "C0"), ("n_retry_resample", "C1")):
            xs, ys = _xy(clock, tel.get(name))
            drew |= _draw(ax, xs, ys, color=col, label=name)
        ax.set_ylabel("retries")
        return drew

    page("Stepper health", "reject-and-retry counts (shrink dt / resample the MC draw)", _retries)
    page(
        "Stepper health",
        "Fisher-Rao step length (distribution-space CFL); guide = cfl_guard",
        step_line("cfl", ylabel="cfl", scale="log", hlines=(refs.get("cfl_guard"),)),
    )
    page(
        "Stepper health",
        "wall-clock seconds spent on the slot",
        step_line("wall_dt", ylabel="wall-clock / slot (s)", scale="log"),
    )
    page(
        "Stepper health",
        "h·κ Patankar stiffness product (damping 1/(1+c·h·κ)); κ is a smooth rate, so a jump here "
        "is dt -- a retry shrink or a held slot, not the physics",
        species_line("hkappa", ylabel="h·kappa", scale="log"),
    )
    _flag_timeline(tel, pdf, plt)


_PICARD_SPAGHETTI = [
    ("fres", "fres (fit residual)", True),
    ("cond", "linear-solve condition number", True),
    ("rank_kept", "retained rank of the Fisher design", False),
    ("step_scale", "line-search step scale", False),
    ("redchi2", "robust reduced chi^2", True),
    ("sval", "Fisher solve loss", True),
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
        for c, traj in zip(clock, tel.get_picard(key), strict=False):
            pts = [
                (i, v)
                for i, v in enumerate(traj)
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


_REASON_ORDER = ["drift", "n-conv", "mc-floor", "plateau", "diverged", "max-iters", "cfl"]


def _flag_timeline(tel, pdf, plt):
    # Event scatter: markers are the point here (not per-point dots on a curve), so they stay.
    clock = tel.clock
    flags, reasons = tel.get("flag"), tel.get("reason")
    pts = []
    for x, f, r in zip(clock, flags, reasons, strict=False):
        if f is None:
            continue
        pts.append((x, f"{f}/{r or '-'}"))
    if not pts:
        return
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
    fig, ax = plt.subplots(figsize=_FIGSIZE)
    if tel.log_clock:
        ax.set_xscale("log")
    ax.scatter([p[0] for p in pts], [y[p[1]] for p in pts], s=10, color="C0")
    ax.set_yticks(range(len(cats)))
    ax.set_yticklabels(cats, fontsize=7)
    ax.grid(True, which="major", axis="x", alpha=0.25)
    ax.set_xlabel(tel.clock_label)
    ax.set_ylabel("[flag/reason]")
    fig.suptitle("Stepper health", fontsize=12, fontweight="bold")
    ax.set_title("exit flag / reason per step", fontsize=9)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)
