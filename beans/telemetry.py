"""Single-run stepping telemetry: the per-step and per-Picard metric curves, the per-step log line,
stepping.pdf, and telemetry.npz."""

import math

# Picard exit reasons, healthiest first: ODEStepper's broadcast codes and telemetry_plots' row order
# both follow this order. The last two are post-loop gates and overwrite the inner-loop reason.
REASONS = (
    "fixed-iters",
    "tol-conv",
    "res-conv",
    "mc-floor",
    "plateau",
    "diverged",
    "max-iters",
    "cfl",
    "err",
)


def _to_float(v):
    return math.nan if v is None else float(v)


class Telemetry:
    """Per-march curve collector: step scalars, per-species step vectors, ragged per-Picard
    trajectories, and aux curves on their own axis."""

    def __init__(self, n_species, *, clock_label="clock", log_clock=False, batchsize=None):
        self.n_species = int(n_species)
        self.clock_label = clock_label
        self.log_clock = log_clock
        self.batchsize = int(batchsize) if batchsize else None  # ess scale; None -> raw counts
        self.clock = []
        self.step = {}  # name -> [scalar|None, ...], one entry per clock slot
        self.species = {}  # name -> [ [per-species...]|None, ... ]
        self.picard = {}  # name -> [ [per-iter scalar...]|None, ... ], one trajectory per slot
        self.aux = {}  # name -> [scalar, ...] on its own axis, not clock-aligned
        self.begin_step()

    def begin_step(self):
        """Open a slot; re-beginning discards the scratch, so a rejected retry's records go."""
        self._open_step = {}
        self._open_species = {}
        self._open_picard = {}

    def rec(self, name, value):
        self._open_step[name] = value

    def rec_species(self, name, seq):
        self._open_species[name] = list(seq) if seq is not None else None

    def rec_iter(self, name, value):
        self._open_picard.setdefault(name, []).append(value)

    def set_aux(self, name, values):
        self.aux[name] = list(values)

    def end_step(self, clock):
        """Commit the scratch at clock. Held slots commit too, so every curve stays aligned."""
        n = len(self.clock)
        for store, scratch in (
            (self.step, self._open_step),
            (self.species, self._open_species),
            (self.picard, self._open_picard),
        ):
            for name in scratch:
                if name not in store:
                    store[name] = [None] * n  # back-pad to the current slot count
            for name, col in store.items():
                col.append(scratch.get(name))
        self.clock.append(clock)
        self.begin_step()

    def get_species_line(self, name, j):
        """Column j of a per-species curve, None where the slot or the species is absent."""
        return [
            (v[j] if v is not None and j < len(v) else None) for v in self.species.get(name, [])
        ]

    def step_line(self, clock_str, extra=""):
        """The per-step info line from the open slot. Absent fields are omitted, extra is a
        caller-built physics suffix, and the trailing [flag/reason] is the Picard exit, so the
        caller's held and floor-commit tags must not repeat it."""
        s, sp = self._open_step, self._open_species

        def scalars(*spec):
            # a missing key and a recorded None are both absent
            return [
                f"{label}={float(s[name]):{fmt}}"
                for label, name, fmt in spec
                if s.get(name) is not None
            ]

        def species0(*spec):
            return [
                f"{label}={sp[name][0]:{fmt}}"
                for label, name, fmt in spec
                if sp.get(name) and sp[name][0] is not None
            ]

        parts = [clock_str]
        parts += scalars(
            ("dt", "dt", ".3g"),
            ("it", "iters", ".0f"),
            ("n/n0", "n_over_n0", ".5f"),
            ("e/e0", "e_over_e0", ".5f"),
        )
        if extra:
            parts.append(extra)
        parts += species0(("dn", "drift_n", "+.1e"), ("dE", "drift_E", "+.1e"))
        # coupled species only; dE is a prior average over the control points, these two are not
        parts += scalars(("dEmax", "drift_E_max", ".1e"), ("dEspr", "drift_E_spread", ".1e"))
        ess_vals = [e for e in (sp.get("ess") or []) if e is not None]
        if ess_vals:
            worst = min(ess_vals)
            parts.append(
                f"ess={100 * worst / self.batchsize:.0f}%" if self.batchsize else f"ess={worst:.0f}"
            )
        parts += scalars(("err", "err", ".2g"), ("fres", "fres", ".3g"))
        if s.get("flag") is not None:
            parts.append(f"[{s['flag']}/{s.get('reason')}]")
        return " ".join(parts)

    def save_npz(self, path):
        """Persist every curve to one npz. Step scalars -> step/<name> float64 with NaN holes;
        string curves -> int16 codes plus a legend/<name> array; per-species -> spec/<name>
        (n_steps, n_species); per-Picard -> flat picard/<name>_vals plus picard/<name>_lens;
        set_aux -> aux/<name>. Scan and paper scripts read this layout with a plain np.load."""
        import numpy as np

        def floats(values):
            return np.asarray([_to_float(v) for v in values], dtype=np.float64)

        out = {"clock": floats(self.clock)}
        n = len(self.clock)
        for name, col in self.step.items():
            if any(isinstance(v, str) for v in col if v is not None):
                legend = sorted({v for v in col if isinstance(v, str)})
                code = {v: i for i, v in enumerate(legend)}
                out[f"step/{name}"] = np.asarray([code.get(v, -1) for v in col], dtype=np.int16)
                out[f"legend/{name}"] = np.asarray(legend, dtype=object)
            else:
                out[f"step/{name}"] = floats(col)
        for name, col in self.species.items():
            arr = np.full((n, self.n_species), np.nan, dtype=np.float64)
            for i, row in enumerate(col):
                if row is None:
                    continue
                for j, v in enumerate(row[: self.n_species]):
                    arr[i, j] = _to_float(v)
            out[f"spec/{name}"] = arr
        for name, col in self.picard.items():
            # a slot that recorded nothing for this curve holds None, not []
            out[f"picard/{name}_lens"] = np.asarray(
                [len(traj or ()) for traj in col], dtype=np.int64
            )
            out[f"picard/{name}_vals"] = floats(v for traj in col for v in (traj or ()))
        for name, col in self.aux.items():
            out[f"aux/{name}"] = floats(col)
        np.savez_compressed(path, **out)

    def plot(self, pdf, *, refs=None):
        """Render stepping.pdf into the caller-owned PdfPages; refs supplies guide-line values, so
        telemetry never reads cfg itself."""
        from .telemetry_plots import plot_stepping

        plot_stepping(self, pdf, refs or {})
