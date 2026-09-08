"""Single-run stepping telemetry: the curves behind the per-step log line and telemetry.npz."""

# Picard exit reasons, healthiest first; cfl and err are post-loop gates that overwrite the rest.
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


class Telemetry:
    """Per-march curve collector: step scalars, per-species vectors, per-Picard trajectories."""

    def __init__(self, n_species, batchsize, *, clock_label="clock", log_clock=False):
        self.n_species = int(n_species)
        self.batchsize = int(batchsize)  # ess scale
        self.clock_label = clock_label
        self.log_clock = log_clock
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
        self._open_species[name] = None if seq is None else list(seq)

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
            for name in scratch.keys() - store.keys():
                store[name] = [None] * n  # back-pad to the current slot count
            for name, col in store.items():
                col.append(scratch.get(name))
        self.clock.append(clock)
        self.begin_step()

    def species_line(self, name, j):
        """Column j of a per-species curve, None where the slot or the species is absent."""
        return [
            (v[j] if v is not None and j < len(v) else None) for v in self.species.get(name, [])
        ]

    def step_line(self, clock_str, extra=""):
        """The per-step info line from the open slot; extra is a caller-built physics suffix. The
        trailing [flag/reason] is the Picard exit, so the caller's tags must not repeat it."""
        s, sp = self._open_step, self._open_species
        first = {name: vals[0] for name, vals in sp.items() if vals}

        def fields(source, *spec):
            # a missing key and a recorded None are both absent
            return [
                f"{label}={float(source[name]):{fmt}}"
                for label, name, fmt in spec
                if source.get(name) is not None
            ]

        parts = [clock_str]
        parts += fields(
            s,
            ("dt", "dt", ".3g"),
            ("it", "iters", ".0f"),
            ("n/n0", "n_over_n0", ".5f"),
            ("e/e0", "e_over_e0", ".5f"),
        )
        if extra:
            parts.append(extra)
        parts += fields(first, ("dn", "drift_n", "+.1e"), ("dE", "drift_E", "+.1e"))
        # coupled species only; dE is a prior average over the control points, these two are not
        parts += fields(s, ("dEmax", "drift_E_max", ".1e"), ("dEspr", "drift_E_spread", ".1e"))
        ess_vals = [e for e in (sp.get("ess") or []) if e is not None]
        if ess_vals:
            parts.append(f"ess={100 * min(ess_vals) / self.batchsize:.0f}%")
        parts += fields(s, ("err", "err", ".2g"), ("fres", "fres", ".3g"))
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
            return np.asarray([np.nan if v is None else float(v) for v in values], dtype=np.float64)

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
                if row is not None:
                    row = row[: self.n_species]
                    arr[i, : len(row)] = floats(row)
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
