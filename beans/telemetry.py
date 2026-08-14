"""Single-run stepping telemetry: collect every per-step / per-Picard metric curve, format the
per-step log line, render stepping.pdf, and persist telemetry.npz.

One instance per march, owned by the experiment and passed to ODEStepper + run_march. The collector
class below is GENERIC w.r.t. conservation (it never knows or labels which quantities are conserved)
-- the rendering half in telemetry_plots does hardcode number/energy semantics. Single-run either
way (no cross-run/seed aggregation): it stores only curves, and every whole-run number (min/max/
fraction/significance) is a report-time derivation of these.

Slot lifecycle:
  begin_step()            # ODEStepper.run_step entry; re-begin DISCARDS the open scratch, so a
                          # rejected retry attempt's records vanish (only the committed slot lands)
  rec(name, value)        # per-step scalar (float/int/bool/str), last-write-wins within the slot
  rec_species(name, seq)  # per-step per-species vector (list; None holes allowed)
  rec_iter(name, value)   # append one value to this slot's Picard trajectory for `name` (scalar)
  end_step(clock)         # experiment call, once per yielded slot: commits the scratch and pads
                          # every known curve to keep all curves index-aligned to `clock`

Curves on their own iteration axis (the pretrain loss history) go through set_aux(), outside the
clock alignment.

Curves auto-register on first `rec`; there is no fixed schema (the metric names are convention).
Held slots ARE committed (with held=True) so curves stay aligned and the flag timeline still
shows them.
"""

import math

# Picard exit reasons, in report order (healthiest first). ODEStepper derives its broadcast codes
# from this tuple and _flag_timeline its row order, so there is one place to add a reason.
REASONS = (
    "fixed-iters",
    "tol-conv",
    "mc-floor",
    "plateau",
    "diverged",
    "max-iters",
    # post-loop gates; both OVERWRITE whichever inner-loop reason the Picard exit stamped
    "cfl",
    "err",
)


class Telemetry:
    """Per-march metric-curve collector (see module docstring). Stores step scalars, per-species
    step vectors, and per-Picard ragged trajectories; nothing else."""

    def __init__(self, n_species, *, clock_label="clock", log_clock=False, batchsize=None):
        self.n_species = int(n_species)
        self.clock_label = clock_label
        self.log_clock = log_clock
        # reference scale for the ess curves; None -> raw counts and no guide lines
        self.batchsize = int(batchsize) if batchsize else None
        self.clock = []
        self.step = {}  # name -> [scalar|None, ...]  (len == len(clock))
        self.species = {}  # name -> [ [per-species...]|None, ... ]
        self.picard = {}  # name -> [ [per-iter scalar...], ... ]  (one trajectory per slot)
        self.aux = {}  # name -> [scalar, ...]  (own axis, not clock-aligned)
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

    def set_aux(self, name, values):
        """Store a whole curve at once on its own axis, outside the slot lifecycle. Last-write-wins."""
        self.aux[name] = list(values)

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

    def get_aux(self, name):
        return self.aux.get(name, [])

    def current(self, name):
        """The open (not-yet-committed) slot's step scalar for `name` (None if unset)."""
        return self._sstep.get(name)

    def current_species(self, name):
        """The open slot's per-species vector for `name` (None if unset)."""
        return self._sspec.get(name)

    def current_picard(self, name):
        """The open slot's Picard trajectory for `name` (empty list if unset)."""
        return self._spic.get(name, [])

    # --- logging ------------------------------------------------------------------------------

    def step_line(self, clock_str, extra=""):
        """Canonical per-step INFO line from the OPEN slot scratch: n/n0, e/e0 (axis A) plus one
        meter per other axis (ess, err, fres, dn/dE, dt/it). Fields absent from the scratch are
        omitted. `extra` is a caller-built physics suffix inserted after e/e0. Ends with the Picard
        exit [flag/reason] when the slot recorded one, so EVERY step line carries it exactly once --
        the caller's held / floor-commit tags must not repeat it."""
        s, sp = self._sstep, self._sspec

        def num(name, default=None):
            # a missing key and a recorded None are both "absent"
            v = s.get(name)
            return default if v is None else float(v)

        def spec0(name):
            v = sp.get(name)
            return v[0] if v else None

        parts = [clock_str]
        dt, iters = num("dt"), num("iters")
        if dt is not None:
            parts.append(f"dt={dt:.3g}")
        if iters is not None:
            parts.append(f"it={iters:.0f}")
        parts.append(f"n/n0={num('n_over_n0', math.nan):.5f}")
        parts.append(f"e/e0={num('e_over_e0', math.nan):.5f}")
        if extra:
            parts.append(extra)
        dn, dE = spec0("drift_n"), spec0("drift_E")
        if dn is not None:
            parts.append(f"dn={dn:+.1e}")
        if dE is not None:
            parts.append(f"dE={dE:+.1e}")
        ess_vals = [e for e in (sp.get("ess") or []) if e is not None]
        if ess_vals:
            worst = min(ess_vals)
            parts.append(
                f"ess={100 * worst / self.batchsize:.0f}%" if self.batchsize else f"ess={worst:.0f}"
            )
        err, fres = num("err"), num("fres")
        if err is not None:
            parts.append(f"err={err:.2g}")
        if fres is not None:
            parts.append(f"fres={fres:.3g}")
        flag, reason = s.get("flag"), s.get("reason")
        if flag is not None:
            parts.append(f"[{flag}/{reason}]")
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
        per-slot `<name>_lens`; set_aux curves -> `aux/<name>` on their own axis. Strictly
        single-run."""
        import numpy as np

        out = {
            "clock": np.asarray([self._to_float(c) for c in self.clock], dtype=np.float64),
            "meta/n_species": np.asarray(self.n_species),
            "meta/clock_label": np.asarray(self.clock_label),
            "meta/log_clock": np.asarray(1 if self.log_clock else 0),
            "meta/batchsize": np.asarray(self.batchsize or 0),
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
            # a slot that recorded nothing for this curve holds None, not []
            lens = np.asarray([len(traj or ()) for traj in col], dtype=np.int64)
            flat = [self._to_float(v) for traj in col for v in (traj or ())]
            out[f"picard/{name}_vals"] = np.asarray(flat, dtype=np.float64)
            out[f"picard/{name}_lens"] = lens
        for name, col in self.aux.items():
            out[f"aux/{name}"] = np.asarray([self._to_float(v) for v in col], dtype=np.float64)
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
        batchsize = int(data["meta/batchsize"]) if "meta/batchsize" in data.files else None
        tel = cls(n_species, clock_label=clock_label, log_clock=log_clock, batchsize=batchsize)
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
            elif key.startswith("aux/"):
                tel.aux[key[len("aux/") :]] = [
                    None if math.isnan(v) else float(v) for v in data[key]
                ]
        return tel

    # --- plotting -----------------------------------------------------------------------------

    def plot(self, pdf, *, refs=None):
        """Render stepping.pdf into the caller-owned PdfPages `pdf`: one standalone plot per page,
        every page the same size/layout. `refs` is an optional dict of reference values for guide
        lines (pi_tol, dlogx_min/max, cfl_guard; the batch guides come from self.batchsize), so
        telemetry never reads cfg itself."""
        from .telemetry_plots import plot_pretrain, plot_stepping

        plot_pretrain(self, pdf)  # before plot_stepping, which returns early on an empty clock
        plot_stepping(self, pdf, refs or {})
