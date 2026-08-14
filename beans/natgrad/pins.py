"""The pin channel: constrain a species' (n, <E>) to the target's instead of letting a naive joint
fit distort these weak, near-degenerate Fisher directions.

`PinChannel` is the rank-k algebra on ONE factorization -- it makes the shape Gauss-Newton step
exactly moment-free (`neutralize`) and realizes a requested moment change at minimum Fisher norm
(`step`). `Pins` is the driver the march holds: knobs, rows, targets, the Newton solve, the
diagnostics. Nothing outside this module knows how a pin row is built.

The pinned functionals m_k = sum_s d_k(y_s) g(y_s) are linear in g, so grad_theta m_k = J^T d_k;
whitened as c_k = d_k/sqrt(w) they pass through the solver's own regularized inverse (apply_pinv ==
F^-1 J^T sqrt(W)). That same inverse builds both the constraint operator and its Gram, so
``M @ step(r) == r`` holds at ANY solver conditioning (which only picks WHICH theta-move realizes
it): both identities reduce to ``G @ Ginv == I`` on range(G), i.e. up to this channel's own `rcond`.
Only autodiff moment gradients are read, so the mechanism is parametrization-agnostic (direct
params, MLP head, equilibrium (T, mu) alike), and `solve` re-measures the TRUE moments, so it
absorbs `neutralize`'s O(alpha^2) curvature leak instead of accumulating it -- `solve_mot ~ pin` in
the telemetry is the healthy signature, not a defect.

"pin" names this mechanism and only this one; the analytic (T, mu) reparametrization that carried
the name before it is deleted, not renamed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import torch

from ..conditioning import condition_groups
from ..distributed import broadcast_floats
from .solvers import filtered_inverse, robust_eigh


@dataclass
class PinDiag:
    """One species' pin diagnostics for one Picard iteration, as fractions of the same-batch pre-GN
    IS baseline (so the raw sums' Ns/2pi^2/dofs/eta conventions cancel): gn = post-GN - pre-GN, the
    shape solve's own second-order moment leak; pin = post-pin - post-GN, what the pin transported.
    They telescope to (post_pin - pre)/pre."""

    gn_n: float = 0.0
    gn_E: float = 0.0
    pin_n: float = 0.0
    pin_E: float = 0.0
    length: float = 0.0  # largest Fisher-Rao move length taken
    iters: float = 0.0
    skipped: float = 0.0  # float, not bool: it rides the one broadcast with everything else

    def flatten(self):
        return [getattr(self, f.name) for f in fields(self)]


@dataclass
class PinTargets:
    """Per-stratum target IS moments in NUMBER units, each (S,). Both are plain unbiased IS sums:
    with both pins on the pinned pair is exactly (n, e), and `ebar` is only the energy row's
    centering constant -- a triangular basis rotation of {n, e}, so there is nothing to debias."""

    n: torch.Tensor
    e: torch.Tensor
    ebar: torch.Tensor
    has_energy: bool  # leverage gate: a zero total energy has no row


def _by_stratum(v, strata):
    """(S,) per-stratum sums of a per-sample quantity; strata None -> the (1,) global sum."""
    if strata is None:
        return v.sum().reshape(1)
    inv, n_groups = strata
    return v.new_zeros(n_groups).index_add_(0, inv, v)


def _spread(v, strata):
    """Per-row view of a (S,) per-stratum quantity; a 0-dim tensor without strata."""
    return v[0] if strata is None else v[strata[0]]


def _usable(v, eps):
    """A denominator, or None if it is missing or too small to divide by."""
    return v if v is not None and abs(v) > eps else None


class PinChannel:
    """Bound to one factorization; owns the constrained shape step and the pin move.

    rows: (Ns, k) whitened, scale-normalized. gnorm: <g,g>_W, the scale making a move's Fisher-Rao
    length relative. rcond: eigenfilter on the k x k Gram -- a LEVERAGE test, not the solver's
    spectral filter on F (det G ~ n^2*Var(E), so it cuts on relative energy spread)."""

    def __init__(self, rows, gnorm, rcond=1e-6):
        self.rows = rows
        self._floor = torch.finfo(
            rows.dtype if rows is not None else torch.get_default_dtype()
        ).tiny
        # a tensor gnorm is fetched in bind(), together with the rank -- one sync for both
        self._gnorm_t = gnorm if torch.is_tensor(gnorm) else None
        self.gnorm = None if self._gnorm_t is not None else max(float(gnorm), self._floor)
        self.rcond = rcond
        self.rank = 0
        self._M = None  # (k, Np) grad_theta m_k
        self._FM = None  # (k, Np) F^-1 grad_theta m_k
        self._Ginv = None  # (k, k) filtered inverse of G_kl = grad m_k . F^-1 grad m_l

    @property
    def k(self):
        return 0 if self.rows is None else int(self.rows.shape[1])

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
        stacked = [keep.sum().to(evals.dtype)]
        if self._gnorm_t is not None:
            stacked.append(self._gnorm_t.reshape(()).to(evals.dtype))
        fetched = torch.stack(stacked).tolist()
        self.rank = int(fetched[0])
        if self._gnorm_t is not None:
            self.gnorm = max(fetched[1], self._floor)
        return self

    @torch.no_grad()
    def project(self, delta_flat):
        """A step's pinned-moment content, in `step`'s residual units. No production caller: this is
        the exactness oracle the tests assert `step`/`neutralize` against."""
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

    `fisher_fn(p, q, g, y) -> w` is the SAME Fisher-Rao weight the shape GN fits under, injected so
    the two cannot drift apart. `number`/`energy` pick the constrained moments; with both on the
    pinned pair is exactly the two raw target sums (test_pins.py asserts the basis invariance)."""

    _BACKTRACKS = 12  # halvings of one pin move before it is refused whole
    _MIN_DROP = 0.5  # an accepted alpha must cut max|r| by at least this factor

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
        self.diag = [PinDiag() for _ in particles]  # this Picard iteration
        self.total = [PinDiag() for _ in particles]  # summed over the step's iterations
        self._channels, self._targets, self._strata = [], [], None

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
        flat = broadcast_floats([v for d in self.diag for v in d.flatten()], device=self._device)
        self.diag = [PinDiag(*flat[i * k : (i + 1) * k]) for i in range(len(self.diag))]
        if accumulate:
            for tot, d in zip(self.total, self.diag, strict=True):
                tot.gn_n += d.gn_n
                tot.gn_E += d.gn_E
                tot.pin_n += d.pin_n
                tot.pin_E += d.pin_E

    def record(self, tel, n_old, e_old):
        """This step's pin telemetry: per-species solve/pin motion, their abundance-weighted joint
        totals, and species-0's move length and iteration count (physics correction vs runaway)."""
        for key, f in (("solve_mot", "gn"), ("pin", "pin")):
            for c, old in (("n", n_old), ("E", e_old)):
                vals = [getattr(d, f"{f}_{c}") for d in self.total]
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

    @staticmethod
    def strata(condition):
        """(inverse indices, n_groups) under a DISCRETE condition prior, else None (one global row).
        The rows are linear, so one row per stratum stays unbiased -- unlike the flux, a ratio."""
        return condition_groups(condition)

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
        the number row, so the Gram filter drops it alone. `rows` and `functionals` both derive from
        here, so they cannot disagree on which rows exist."""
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
        n and <E> at any g_power. `strata` splits each base row into S disjoint indicator
        columns, one per condition control point -- orthogonal by construction and truncation-free, unlike
        the global polynomial basis they replace."""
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
        # the target's own functionals are exactly 1 on the number block and 0 on the energy block
        # (each row is normalized by its stratum's n_t and centered on its ebar_t) -- substituting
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
        on = tg is not None and (self.number or self.energy)
        rows = self.rows(p, y, q, w, tg, strata=strata) if on else None
        return None if rows is None else PinChannel(rows, (w * g * g).sum(), rcond=self.rcond)

    # --- the march's entry points -------------------------------------------------------------

    @torch.no_grad()
    def build(self, condition_s, ys, g_targets, weights_list, qs_list, gs_list):
        """Per-species PinChannels for this Picard iteration, kept (with their targets) for the
        matching `solve`. The optimizer binds each one and returns a shape step exactly free of the
        pinned moments, leaving (n, <E>) to `solve`. Targets are built whenever the species has a
        channel at all -- they also key the pins-off gn checkpoint."""
        self._strata = self.strata(condition_s)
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
        """Per-species pre-GN (n, e) IS moments in NUMBER units -- the denominator PinDiag's
        fractions are relative to -- or None for a species with no channel. One fetch."""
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
        w = self._fisher(p, q, g, y)
        ch = self._channel(p, y, q, w, g, tg, self._strata)
        return ch.bind(self.optimizer.relinearize(j, condition_s, y, w))

    @torch.no_grad()
    def solve(self, condition_s, ys, qs_list, pre_gn=None):
        """Match each species' (n, <E>) to `build`'s targets by a Newton iteration on its channel.
        The first iteration reuses the factorization the shape GN already paid for.

        Safeguards: `cfl` caps one move's Fisher-Rao length, then alpha halves until max|r| clears
        _MIN_DROP; a move that never clears it is refused whole, since the Fisher-Rao length is
        blind to a large dtheta that barely moves g (saturation). With both pins off theta is never
        touched and only the gn checkpoint -- the pins-off shadow diagnostic -- is recorded."""
        for j, p in enumerate(self.particles):
            d = PinDiag()
            self.diag[j] = d
            ch, tg = self._channels[j], self._targets[j]
            if tg is None:
                continue
            y, q = ys[j].reshape(-1), qs_list[j]
            r, gn_n, gn_E, r_worst = self.state(p, condition_s, y, q, tg, strata=self._strata)
            pre_n, pre_E = pre_gn[j] if (pre_gn and pre_gn[j]) else (None, None)
            pre_n, pre_E = _usable(pre_n, self.eps), _usable(pre_E, self.eps)
            if pre_n:
                d.gn_n = (gn_n - pre_n) / pre_n
            if pre_E:
                d.gn_E = (gn_E - pre_E) / pre_E
            # without a checkpoint the pin fractions normalize by the post-GN moment instead
            base_n = pre_n or _usable(gn_n, self.eps)
            base_E = pre_E or _usable(gn_E, self.eps)
            if ch is None:  # nothing pinned: the gn checkpoint is all this species wanted
                continue
            if not ch.rank:  # no leverage on any row (e.g. a flat spectrum with energy alone)
                d.skipped = 1.0
                continue
            snap, worst, n2, e2 = self.optimizer.snapshot(j), r_worst, gn_n, gn_E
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
                snap, worst, r, n2, e2 = self.optimizer.snapshot(j), new, r_try, n_try, e_try
                d.length = max(d.length, length * scale)
                d.iters = it + 1.0
            if base_n:
                d.pin_n = (n2 - gn_n) / base_n
            if base_E:
                d.pin_E = (e2 - gn_E) / base_E
