"""Single-run stepping telemetry: the curves behind the per-step log line and telemetry.npz."""

import time

import torch

# Picard exit reasons, healthiest first; cfl and err are post-loop gates that overwrite the rest.
REASONS = (
    "fixed-iters",
    "tol-conv",
    "mc-floor",
    "plateau",
    "diverged",
    "max-iters",
    "cfl",
    "err",
)


class Telemetry:
    """Per-march curve collector: step scalars, per-species vectors, per-Picard trajectories."""

    def __init__(self, n_species, batchsize):
        self.n_species = int(n_species)
        self.batchsize = int(batchsize)  # ess scale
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


def _fold(values, reduce):
    values = [v for v in (values or []) if v is not None]
    return reduce(values) if values else None


def _mean(values):
    return float(sum(values) / len(values))


def _ess(weights):
    # rescaled by the peak so the squares cannot underflow; all-zero weights give nan
    w = weights.abs()
    w = w / w.amax()
    return float(w.sum() ** 2 / w.square().sum())


def _record(tel, stats):
    # a list is one value per species
    for name, value in stats.items():
        (tel.rec_species if isinstance(value, list) else tel.rec)(name, value)


def _mean_densities(particles):
    # per-species mean (number, energy) densities in one fetch
    vals = [p.get_number_density() for p in particles] + [p.get_energy_density() for p in particles]
    out = torch.stack([v.mean() for v in vals]).tolist()
    return out[: len(particles)], out[len(particles) :]


class StepRecorder:
    """ODEStepper observer filling the open Telemetry slot; the collision and flow-training walls
    are timed around the bath's own calls, so build one recorder per bath. meters are extra
    callables(stepper) -> stats dict."""

    def __init__(self, telemetry, bath, meters=()):
        self.tel = telemetry
        self.meters = tuple(meters)
        self.walls = {}
        self.returns = {}  # the wrapped calls' latest results, by method name
        self._timed(bath, "get_collision_step_term", "wall_coll")
        if bath.madnis.enabled:
            self._timed(bath.madnis, "training_step", "wall_train")
        self._densities_old = None

    def _timed(self, owner, name, key):
        call = getattr(owner, name)
        self.walls[key] = 0.0

        def timed(*args, **kwargs):
            t0 = time.monotonic()
            try:
                self.returns[name] = call(*args, **kwargs)
                return self.returns[name]
            finally:
                self.walls[key] += time.monotonic() - t0

        setattr(owner, name, timed)

    @torch.no_grad()
    def on_step_begin(self, stepper):
        self.tel.begin_step()  # a retry re-opens, so only the committed attempt records
        self.walls = dict.fromkeys(self.walls, 0.0)
        self._densities_old = _mean_densities(stepper.particles)

    def on_iterate(self, stepper, info, redchi2, fres, sval):
        # this iteration's fit/conditioning, optimizer diagnostics folded worst-species
        tel = self.tel
        tel.rec_iter("redchi2", redchi2)
        tel.rec_iter("fres", fres)
        tel.rec_iter("sval", sval)
        tel.rec_iter("step_scale", _fold(info.get("step_scale"), _mean))
        # per species, then folded: sigma_max and sigma_min belong to one spectrum
        conds = [
            (a / b)
            for a, b in zip(info.get("sigma_max") or [], info.get("sigma_min") or [], strict=False)
            if a and b and b > 0
        ]
        tel.rec_iter("cond", _fold(conds, max))
        if not stepper.bath.madnis.enabled:
            return
        # a process whose batch was skipped contributes None
        mad = [d for d in self.returns["training_step"].values() if d is not None]
        for key in ("gnorm", "ess"):
            tel.rec_iter(f"madnis_{key}", _fold([d[key] for d in mad], _mean))

    @torch.no_grad()
    def on_step_end(self, stepper, condition, itr, cfl, result):
        tel, eps = self.tel, stepper.eps
        _record(tel, stepper.pins.stats())
        for meter in self.meters:
            _record(tel, meter(stepper))
        # this step's per-species relative moment deltas (exact quadrature, no MC). Both ends are
        # means over the control points, and on_step_begin took the first at the ATTEMPT's draw --
        # on a conditional march the terminal iterate's rows are a DIFFERENT draw of the prior and
        # the difference is dominated by that, not by the step. Record nothing rather than a
        # misleading number; the row-resolved drift_E_max / drift_E_spread come from the flux
        # coupling's own replay, which follows the rows, and stay valid.
        if not stepper.condition_prior.dim:
            pairs = zip(self._densities_old, _mean_densities(stepper.particles), strict=True)
            for name, (old, new) in zip(("drift_n", "drift_E"), pairs, strict=True):
                tel.rec_species(
                    name, [(a - b) / max(abs(b), eps) for a, b in zip(new, old, strict=True)]
                )
        if torch.cuda.is_initialized():
            # mem_get_info sees madspace's own allocations, which the torch allocator peak misses
            free_b, total_b = torch.cuda.mem_get_info()
            tel.rec("gpu_used_gb", (total_b - free_b) / 1024**3)
            tel.rec("gpu_peak_gb", torch.cuda.max_memory_allocated() / 1024**3)
        # reliability of the flux weights s/q, clamped since outer_log_prob underflows in the tail
        qs = [q.reshape(-1).clamp(min=eps) for q in itr.qs]
        tel.rec_species(
            "ess", [_ess(s.step_term.reshape(-1) / q) for s, q in zip(itr.live, qs, strict=True)]
        )
        # the in-march analogue of the paper sigma_bar, comparable at equal collision.nsamples; a
        # noise-free species has none, it would read as the clamp
        sigma_rel = []
        for s, q in zip(itr.live, qs, strict=True):
            if s.std.abs().max() <= eps:
                sigma_rel.append(None)
                continue
            sigma_rel.append(
                float(
                    (s.std.reshape(-1) / q).sum()
                    / (s.step_term.reshape(-1).abs() / q).sum().clamp(min=eps)
                )
            )
        tel.rec_species("sigma_rel", sigma_rel)
        for key, wall in self.walls.items():
            tel.rec(key, wall)
        tel.rec("fres", result["fres"])
        tel.rec("err", result["err"])
        # no collision MC, so it is read on every exit even with the guard off
        tel.rec("cfl", stepper.cfl_step(condition, itr) if cfl is None else cfl)
        for key in ("iters", "flag", "reason", "converged"):
            tel.rec(key, result[key])
