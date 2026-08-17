"""The pin channel: constrains a species' (n, <E>) to the target's instead of leaving these weak,
near-degenerate Fisher directions to a naive joint fit. Theory in PINS_THEORY.md."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import torch

from ..conditioning import condition_groups, group_sum, stratum_columns
from ..distributed import broadcast_list
from ..logger import LOGGER
from .solvers import filtered_inverse, robust_eigh


@dataclass
class PinDiag:
    """One species' pin motion over one Picard iteration, as fractions of the same-batch pre-GN IS
    baseline: solve_mot = post-GN - pre-GN, pin = post-pin - post-GN."""

    solve_mot_n: float = 0.0
    solve_mot_E: float = 0.0
    pin_n: float = 0.0
    pin_E: float = 0.0
    length: float = 0.0  # largest Fisher-Rao move length taken
    iters: float = 0.0
    skipped: float = 0.0  # float, not bool: it rides the one broadcast with everything else

    def flatten(self):
        return [getattr(self, f.name) for f in fields(self)]


@dataclass
class PinTargets:
    """Per-stratum target IS moments in NUMBER units, each (S,), plus the energy row's centering
    constant `ebar`. With both pins on the pinned pair is exactly the two raw IS sums (n, e)."""

    n: torch.Tensor
    e: torch.Tensor
    ebar: torch.Tensor
    has_energy: bool  # leverage gate: a zero total energy has no row


def _by_stratum(v, strata):
    """(S,) per-stratum sums of a per-sample quantity; strata None -> the (1,) global sum."""
    if strata is None:
        return v.sum().reshape(1)
    return group_sum(v, *strata)


def _spread(v, strata):
    """Per-row view of a (S,) per-stratum quantity; a 0-dim tensor without strata."""
    return v[0] if strata is None else v[strata[0]]


def _usable(v, eps):
    """A denominator, or None if it is missing or too small to divide by."""
    return v if v is not None and abs(v) > eps else None


class PinChannel:
    """Bound to one factorization; owns the constrained shape step and the pin move.

    `rows` (Ns, k) are whitened and scale-normalized; `gnorm` is <g,g>_W, the scale that makes a
    move's Fisher-Rao length relative. Both the constraint operator and its Gram come from the
    solver's own regularized inverse, so ``M @ step(r) == r`` holds at ANY solver conditioning --
    up to this channel's `rcond`, an eigenfilter on the k x k Gram and NOT on F.
    """

    def __init__(self, rows, gnorm, rcond=1e-6):
        self.rows = rows
        self.rcond = rcond
        self.rank = 0
        self.gnorm = None  # fetched in bind(), on the one sync the rank already costs
        self._gnorm = gnorm
        self._M = None  # (k, Np) grad_theta m_k
        self._FM = None  # (k, Np) F^-1 grad_theta m_k
        self._Ginv = None  # (k, k) filtered inverse of G_kl = grad m_k . F^-1 grad m_l

    @property
    def k(self):
        return int(self.rows.shape[1])

    @torch.no_grad()
    def bind(self, solver):
        """Attach to the solver's cached factorization, which must be THIS species' (it is shared)."""
        if not self.k:
            return self
        self._M = solver.vjp(self.rows).T  # (k, Np), all rows in one matmul
        self._FM = solver.apply_pinv(self.rows).T
        G = self._M @ self._FM.T
        G = 0.5 * (G + G.T)  # symmetrize away the fp asymmetry of two separate matmuls
        evals, evecs = robust_eigh(G)
        inv, keep = filtered_inverse(evals.clamp_min(0), self.rcond, None)
        self._Ginv = evecs @ (inv[:, None] * evecs.T)
        rank, gnorm = torch.stack(
            [keep.sum().to(evals.dtype), self._gnorm.to(evals.dtype)]
        ).tolist()
        self.rank = int(rank)
        self.gnorm = max(gnorm, torch.finfo(self.rows.dtype).tiny)
        return self

    @torch.no_grad()
    def project(self, delta_flat):
        """A step's pinned-moment content, in `step`'s residual units."""
        if not self.rank:
            return None
        return self._M @ delta_flat

    @torch.no_grad()
    def neutralize(self, delta_flat):
        """M @ neutralize(d) == 0 exactly: the KKT solution of min ||J d - b|| s.t. M d = 0 in F."""
        if not self.rank:
            return delta_flat
        return delta_flat - self._FM.T @ (self._Ginv @ (self._M @ delta_flat))

    @torch.no_grad()
    def step(self, residual):
        """Minimum-F-norm move achieving M @ dtheta = residual, and its relative Fisher-Rao length
        sqrt(r^T G^-1 r / <g,g>_W) -- 1 for a move that doubles the fit."""
        if not self.rank:
            return None, 0.0
        lam = self._Ginv @ residual
        length = float((residual @ lam).clamp_min(0).sqrt()) / self.gnorm**0.5
        return self._FM.T @ lam, length


class Pins:
    """The march's pin channel: knobs, rows/targets/channels, the Newton solve, the diagnostics.

    `fisher_fn(q, g) -> w` is the SAME Fisher-Rao weight the shape GN fits under, injected so
    the two cannot drift apart. `number`/`energy` pick the constrained moments.
    """

    _BACKTRACKS = 12  # halvings of one pin move before it is refused whole
    _MIN_DROP = 0.5  # an accepted alpha must cut max|r| by at least this factor
    _STRATA_MIN_ROWS = 2  # rows per stratum the pin key is willing to pay for a condition column

    def __init__(
        self,
        particles,
        optimizer,
        fisher_fn,
        *,
        device,
        eps,
        number=True,
        energy=True,
        iters=6,
        tol=1e-8,
        cfl=1.0,
        rcond=1e-6,
        on_exit=False,
        affordable_strata=True,
    ):
        self.particles = particles
        self.optimizer = optimizer
        self._fisher = fisher_fn
        self._device = device
        self.eps = eps
        self.number = number
        self.energy = energy
        self.iters = iters  # chord-Newton residual refreshes (one forward each)
        self.tol = tol  # relative pin residual for early exit
        self.cfl = cfl  # Fisher-Rao cap on one pin move (see PinChannel.step)
        self.rcond = rcond  # eigenfilter on the k x k pin Gram, NOT on F
        self.on_exit = on_exit  # also solve on the accepted TERMINAL iterate (state/flux agree)
        # key the strata on the columns the batch can afford, as the stepper and the nu->EM flux
        # already do. False keys on the FULL condition row, which a CONTINUOUS axis makes unique per
        # row -- so condition_groups' min_rows guard returns None and the pins collapse to ONE global
        # pair of rows, losing the DISCRETE axes' strata as collateral. Inert wherever every axis is
        # discrete, since the affordable columns are then all of them.
        self.affordable_strata = affordable_strata
        self.diag = [PinDiag() for _ in particles]  # this Picard iteration
        self.total = [PinDiag() for _ in particles]  # summed over the step's iterations
        self._channels, self._targets, self._strata = [], [], None
        self._logged_strata = False

    # --- per-step bookkeeping -----------------------------------------------------------------

    def begin_step(self):
        self.total = [PinDiag() for _ in self.particles]

    def clear(self):
        """No solve this iteration: drop the diagnostics rather than re-report the previous one's."""
        self.diag = [PinDiag() for _ in self.particles]

    def sync(self, accumulate):
        """Broadcast the master-only diagnostics in one packed call, then (if this iteration solved)
        add them into the step totals. Called on EVERY rank, else a rank-dependent `skipped` would
        make the caller's warning rank-dependent too."""
        k = len(fields(PinDiag))
        flat = broadcast_list([v for d in self.diag for v in d.flatten()], self._device)
        self.diag = [PinDiag(*flat[i * k : (i + 1) * k]) for i in range(len(self.diag))]
        if accumulate:
            for tot, d in zip(self.total, self.diag, strict=True):
                tot.solve_mot_n += d.solve_mot_n
                tot.solve_mot_E += d.solve_mot_E
                tot.pin_n += d.pin_n
                tot.pin_E += d.pin_E

    def record(self, tel, n_old, e_old):
        """This step's pin telemetry: per-species solve/pin motion, their abundance-weighted joint
        totals, and species-0's move length and iteration count."""
        for key in ("solve_mot", "pin"):
            for c, old in (("n", n_old), ("E", e_old)):
                vals = [getattr(d, f"{key}_{c}") for d in self.total]
                tel.rec_species(f"{key}_{c}", vals)
                if len(self.particles) > 1:  # abundance-weighted cross-species total
                    sh = [abs(v) for v in old]
                    joint = sum(a * b for a, b in zip(sh, vals, strict=True)) / (
                        sum(sh) or self.eps
                    )
                    tel.rec(f"joint_{key}_{c}", joint)
        tel.rec("pin_len", self.diag[0].length)
        tel.rec("pin_iters", self.diag[0].iters)

    # --- rows, targets, residual --------------------------------------------------------------

    @torch.no_grad()
    def targets(self, p, y, q, t, strata=None):
        """The species' PinTargets from the step's target g, or None without leverage."""
        tn = p.to_number_units(y, t.reshape(-1))
        inv_q = 1.0 / q
        n_t = _by_stratum(inv_q * tn, strata)
        e_t = _by_stratum(inv_q * p.get_energy(y).reshape(-1) * tn, strata)
        # one fetch for the leverage scalars: the two totals and the weakest stratum
        n_tot, e_tot, n_min = torch.stack([n_t.sum(), e_t.sum(), n_t.abs().min()]).tolist()
        if n_tot <= self.eps or n_min <= self.eps:
            return None  # an empty stratum has no moment to pin and would divide by ~0
        return PinTargets(n_t, e_t, e_t / n_t, abs(e_tot) > self.eps)

    def _columns(self, p, y, q, tg, strata):
        """The base rows as functionals of a NUMBER-units quantity, normalized by the stratum's own
        target so a residual means the same relative thing at any S:
          number  d_n = 1/(q n_t)                -> pins n = sum(g/q)
          energy  d_E = (E - <E>_t)/(q e_t)      -> pins the INTENSIVE <E> = e/n
        Centering the energy row makes a degenerate spectrum VANISH rather than turn collinear with
        the number row, so the Gram filter drops it alone."""
        inv_q = 1.0 / q
        cols = []
        if self.number:
            cols.append(inv_q / _spread(tg.n, strata))
        if self.energy and tg.has_energy:
            E = p.get_energy(y).reshape(-1)
            cols.append(inv_q * (E - _spread(tg.ebar, strata)) / _spread(tg.e, strata))
        return cols

    @torch.no_grad()
    def functionals(self, p, y, q, h, tg, strata=None):
        """(k,) row functionals of a NUMBER-units h, in `rows`' column order (base row outer,
        stratum inner); None with nothing pinned."""
        cols = self._columns(p, y, q, tg, strata)
        if not cols:
            return None
        return torch.cat([_by_stratum(c * h, strata) for c in cols])

    @torch.no_grad()
    def rows(self, p, y, q, w, tg, strata=None):
        """Whitened pin rows c_k = d_k/sqrt(w), (Ns, k) or None. They act on the NATIVE fitted g, so
        the tilt folds in as `to_number_units`' E^(1-p) and the pinned functionals stay the physical
        n and <E> at any g_power. `strata` splits each base row into S disjoint indicator columns,
        one per condition control point."""
        cols = self._columns(p, y, q, tg, strata)
        if not cols:
            return None
        scale = w.sqrt()
        if p.g_power != 1:  # p=1 (default) is E^0: skip the pow outright, exactly not just closely
            scale = scale * p.get_energy(y).reshape(-1).clamp(min=self.eps) ** (p.g_power - 1)
        cols = [c / scale for c in cols]
        if strata is None:
            return torch.stack(cols, dim=1)
        inv, n_groups = strata
        out = cols[0].new_zeros(cols[0].shape[0], len(cols) * n_groups)
        idx = torch.arange(cols[0].shape[0], device=out.device)
        for b, c in enumerate(cols):  # over the <=2 base rows, never over the strata
            out[idx, b * n_groups + inv] = c
        return out

    @torch.no_grad()
    def state(self, p, condition_s, y, q, tg, strata=None):
        """(relative residual (k,), n, e, max|residual|) at the live iterate, in the rows' scaling.
        max|residual| rides the same fetch: the Newton loop needs it every iterate and backtrack."""
        g = p.to_number_units(y, p.fit_quantity(condition_s, y).reshape(-1).detach())
        inv_q = 1.0 / q
        n_dev = (inv_q * g).sum()
        e_dev = (inv_q * p.get_energy(y).reshape(-1) * g).sum()
        live = self.functionals(p, y, q, g, tg, strata)
        if live is None:  # both pins off: no rows, so there is no residual to form
            n, e = torch.stack([n_dev, e_dev]).tolist()
            return torch.zeros(0, dtype=g.dtype, device=g.device), n, e, 0.0
        # each row is normalized by its stratum's n_t and centered on its ebar_t, so the target's own
        # functionals are exactly 1 on the number block and 0 on the energy block -- substituting
        # them saves a forward pass and is not an approximation
        n_groups = 1 if strata is None else strata[1]
        target_f = live.new_zeros(live.shape[0])
        if self.number:  # blocks are ordered [number, energy]; either may be absent
            target_f[:n_groups] = 1.0
        residual = target_f - live
        n, e, worst = torch.stack([n_dev, e_dev, residual.abs().max()]).tolist()
        return residual, n, e, worst

    def _channel(self, p, y, q, w, g, tg, strata):
        """The species' bindable PinChannel, or None with nothing to pin."""
        rows = None if tg is None else self.rows(p, y, q, w, tg, strata=strata)
        return None if rows is None else PinChannel(rows, (w * g * g).sum(), rcond=self.rcond)

    # --- the march's entry points -------------------------------------------------------------

    @torch.no_grad()
    def build(self, condition_s, ys, g_targets, weights_list, qs_list, gs_list):
        """Per-species PinChannels for this Picard iteration, kept (with their targets) for the
        matching `solve`. The optimizer binds each one and returns a shape step exactly free of the
        pinned moments, leaving (n, <E>) to `solve`. Targets are built whenever the species has a
        channel at all -- they also key the pins-off solve_mot checkpoint."""
        # the rows are linear, so one row per stratum stays unbiased -- unlike the flux, a ratio.
        # Which columns those strata key on is `affordable_strata`; the choice is flat in the row
        # budget anywhere from 1 to ~200, since it only ever decides whether a CONTINUOUS axis (one
        # unique value per row) joins the key, and it never can.
        rows = self._STRATA_MIN_ROWS
        cols = stratum_columns(condition_s, rows) if self.affordable_strata else ()
        # `cols == ()` means nothing was affordable, and `columns=None` then keys on the FULL row --
        # which is also what affordable_strata=False asks for, so the two share one label below
        self._strata = condition_groups(condition_s, min_rows=rows, columns=cols or None)
        if condition_s is not None and not self._logged_strata:  # once, and only when conditional:
            self._logged_strata = True  # the pin GEOMETRY, which no other line reports
            groups = 1 if self._strata is None else self._strata[1]
            moments = int(self.number) + int(self.energy)
            LOGGER.info(
                f"pins: {groups} strata x {moments} moments = up to {groups * moments} rows per "
                f"species, keyed on condition columns {cols or 'ALL'}"
            )
        self._channels, self._targets = [], []
        for j, p in enumerate(self.particles):
            y, q, w = ys[j].reshape(-1), qs_list[j], weights_list[j]
            tg = (
                self.targets(p, y, q, g_targets[j], strata=self._strata)
                if p.supports_pins
                else None
            )
            self._targets.append(tg)
            self._channels.append(self._channel(p, y, q, w, gs_list[j], tg, self._strata))
        return self._channels

    @torch.no_grad()
    def baseline(self, ys, qs_list, gs_list):
        """Per-species pre-GN (n, e) IS moments in NUMBER units -- what PinDiag's fractions are
        relative to -- or None for a species with no channel. One fetch."""
        on = [p.supports_pins for p in self.particles]
        pre = []
        for j, p in enumerate(self.particles):
            if not on[j]:
                continue
            y = ys[j].reshape(-1)
            gn = p.to_number_units(y, gs_list[j])
            pre += [(gn / qs_list[j]).sum(), (p.get_energy(y).reshape(-1) * gn / qs_list[j]).sum()]
        it = iter(torch.stack(pre).tolist() if pre else [])
        return [(next(it), next(it)) if o else None for o in on]

    @torch.no_grad()
    def _relinearize(self, j, p, condition_s, y, q, tg):
        """Re-bind on a fresh Jacobian and Fisher weight at the live theta (q is fixed within the
        iteration, so only g and J move)."""
        g = p.fit_quantity(condition_s, y).reshape(-1).detach()
        w = self._fisher(q, g)
        ch = self._channel(p, y, q, w, g, tg, self._strata)
        return ch.bind(self.optimizer.relinearize(j, condition_s, y, w))

    @torch.no_grad()
    def solve(self, condition_s, ys, qs_list, pre_gn=None):
        """Match each species' (n, <E>) to `build`'s targets by a Newton iteration on its channel.
        The first iteration reuses the factorization the shape GN already paid for.

        `cfl` caps one move's Fisher-Rao length, then alpha halves until max|r| clears _MIN_DROP; a
        move that never clears it is refused whole. Both guards are needed: the length is blind to a
        large dtheta that barely moves g (saturation), while without the cap a saturating alpha=1
        clears the drop on one component and walks theta miles before the refusal can fire.
        With both pins off theta is never touched and only the solve_mot checkpoint is recorded."""
        for j, p in enumerate(self.particles):
            d = PinDiag()
            self.diag[j] = d
            ch, tg = self._channels[j], self._targets[j]
            if tg is None:
                continue
            y, q = ys[j].reshape(-1), qs_list[j]
            # (n, e) track the live moments from here; (gn_n, gn_E) hold the post-GN ones
            r, n, e, worst = self.state(p, condition_s, y, q, tg, strata=self._strata)
            gn_n, gn_E = n, e
            pre_n, pre_E = pre_gn[j] if (pre_gn and pre_gn[j]) else (None, None)
            pre_n, pre_E = _usable(pre_n, self.eps), _usable(pre_E, self.eps)
            if pre_n:
                d.solve_mot_n = (n - pre_n) / pre_n
            if pre_E:
                d.solve_mot_E = (e - pre_E) / pre_E
            # without a checkpoint the pin fractions normalize by the post-GN moment instead
            base_n = pre_n or _usable(gn_n, self.eps)
            base_E = pre_E or _usable(gn_E, self.eps)
            if ch is None:  # nothing pinned: the solve_mot checkpoint is all this species wanted
                continue
            if not ch.rank:  # no leverage on any row (e.g. a flat spectrum with energy alone)
                d.skipped = 1.0
                continue
            snap = self.optimizer.snapshot(j)
            for it in range(self.iters):
                if worst <= self.tol:
                    break
                if it:  # the chord's linearization went stale: make it a true Newton
                    ch = self._relinearize(j, p, condition_s, y, q, tg)
                    if not ch.rank:
                        d.skipped = 1.0
                        break
                dtheta, length = ch.step(r)
                scale = min(1.0, self.cfl / length) if length > 0.0 else 1.0
                for _ in range(self._BACKTRACKS):
                    self.optimizer.restore(j, snap)
                    self.optimizer.add_flat(j, dtheta, alpha=scale)
                    r_try, n_try, e_try, new = self.state(
                        p, condition_s, y, q, tg, strata=self._strata
                    )
                    if math.isfinite(new) and new <= self._MIN_DROP * worst:
                        break
                    scale *= 0.5
                else:  # unreachable target: keep the last good iterate
                    self.optimizer.restore(j, snap)
                    d.skipped = 1.0
                    break
                snap = self.optimizer.snapshot(j)
                r, n, e, worst = r_try, n_try, e_try, new
                d.length = max(d.length, length * scale)
                d.iters = it + 1.0
            if base_n:
                d.pin_n = (n - gn_n) / base_n
            if base_E:
                d.pin_E = (e - gn_E) / base_E
