"""The pin channel: constrains a species' (n, <E>) to the target's, instead of leaving these weak,
near-degenerate Fisher directions to a naive joint fit."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import torch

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
    res: float = 0.0  # max|r| the solve exited on, in the same units as `tol`


@dataclass
class PinTargets:
    """Target IS moments in number units, plus the energy row's centering constant `ebar`."""

    n: torch.Tensor
    e: torch.Tensor
    ebar: torch.Tensor
    has_energy: bool  # leverage gate: a zero total energy has no row


def _fraction(delta, base, eps):
    """delta relative to base, or 0.0 when base is too small to divide by."""
    return delta / base if abs(base) > eps else 0.0


def _moments(p, y, q, gn):
    """The IS (n, e) moments of a number-units quantity, as unfetched scalars."""
    inv_q = 1.0 / q
    return (inv_q * gn).sum(), (inv_q * p.get_energy(y).reshape(-1) * gn).sum()


class PinChannel:
    """The rank-k moment constraint bound to one cached factorization. Operator and Gram both come
    from the solver's own regularized inverse, so M @ step(r) == r at any solver conditioning."""

    def __init__(self, rows, gnorm, rcond=1e-6):
        self.rows = rows  # (Ns, k), whitened and normalized by their own target moments
        self.gnorm = gnorm.clamp_min(torch.finfo(rows.dtype).tiny)  # <g,g>_W
        self.rcond = rcond
        self.rank = 0
        self._M = None  # (k, Np) grad_theta m_k
        self._FM = None  # (k, Np) F^-1 grad_theta m_k
        self._Ginv = None  # (k, k) filtered inverse of G_kl = grad m_k . F^-1 grad m_l

    @torch.no_grad()
    def bind(self, solver):
        """Attach to the shared solver's cached factorization, which must be this species'."""
        self._M = solver.vjp(self.rows).T  # (k, Np), all rows in one matmul
        self._FM = solver.apply_pinv(self.rows).T
        G = self._M @ self._FM.T
        G = 0.5 * (G + G.T)  # symmetrize away the fp asymmetry of two separate matmuls
        evals, evecs = robust_eigh(G)
        inv, keep = filtered_inverse(evals.clamp_min(0), self.rcond, 0.0)
        self._Ginv = evecs @ (inv[:, None] * evecs.T)
        self.rank = int(keep.sum())
        return self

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
        lam = self._Ginv @ residual
        length = float((residual @ lam / self.gnorm).clamp_min(0).sqrt())
        return self._FM.T @ lam, length


class Pins:
    """The march's pin channel: per-species rows, targets and channels, the Newton solve and its
    diagnostics. `fisher_fn(q, g) -> w` is the shape GN's own Fisher weight, so the two agree."""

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
        self.cfl = cfl  # Fisher-Rao cap on one pin move
        self.rcond = rcond  # eigenfilter on the k x k pin Gram, not on F
        self.diag = [PinDiag() for _ in particles]  # this Picard iteration
        self.total = [PinDiag() for _ in particles]  # summed over the step's iterations
        self._channels, self._targets, self._pre_gn = [], [], []

    def begin_step(self):
        self.total = [PinDiag() for _ in self.particles]

    def clear(self):
        """No solve this iteration: drop the diagnostics rather than re-report the last one's."""
        self.diag = [PinDiag() for _ in self.particles]

    def sync(self, accumulate):
        """Broadcast the master-only diagnostics in one packed call, then fold them into the step
        totals. Called on every rank, so `skipped` and its warning agree across ranks."""
        names = [f.name for f in fields(PinDiag)]
        flat = broadcast_list([getattr(d, n) for d in self.diag for n in names], self._device)
        k = len(names)
        self.diag = [PinDiag(*flat[i * k : (i + 1) * k]) for i in range(len(self.diag))]
        refused = next((j for j, d in enumerate(self.diag) if d.skipped), None)
        if refused is not None:
            # `neutralize` left this solve as the only thing carrying (n, <E>) to the target
            LOGGER.warning(
                f"[event] pin refused species={refused}"
                f" max|r|={self.diag[refused].res:.2e} vs tol={self.tol:.1e}"
            )
        if not accumulate:
            return
        for tot, d in zip(self.total, self.diag, strict=True):
            for f in ("solve_mot_n", "solve_mot_E", "pin_n", "pin_E"):
                setattr(tot, f, getattr(tot, f) + getattr(d, f))
            # worst over the iterations, and on `total`: the exit iteration clear()s `diag`
            for f in ("length", "iters", "res", "skipped"):
                setattr(tot, f, max(getattr(tot, f), getattr(d, f)))

    def record(self, tel, n_old, e_old):
        """This step's pin telemetry: per-species solve/pin motion, their abundance-weighted joint
        totals, and the worst length/iters/residual over species and iterations."""

        def worst(attr):
            return max((getattr(d, attr) for d in self.total), default=0.0)

        for key in ("solve_mot", "pin"):
            for c, old in (("n", n_old), ("E", e_old)):
                vals = [getattr(d, f"{key}_{c}") for d in self.total]
                tel.rec_species(f"{key}_{c}", vals)
                if len(self.particles) > 1:  # abundance-weighted cross-species total
                    share = [abs(v) for v in old]
                    joint = sum(a * b for a, b in zip(share, vals, strict=True)) / (
                        sum(share) or self.eps
                    )
                    tel.rec(f"joint_{key}_{c}", joint)
        tel.rec("pin_len", worst("length"))
        tel.rec("pin_iters", worst("iters"))
        tel.rec("pin_res", worst("res"))
        tel.rec("pin_skipped", worst("skipped"))

    @torch.no_grad()
    def targets(self, p, y, q, t):
        """The species' PinTargets from the step's target g, or None without leverage."""
        n_t, e_t = _moments(p, y, q, p.to_number_units(y, t.reshape(-1)))
        n_tot, e_tot = torch.stack([n_t, e_t]).tolist()  # one fetch for the leverage scalars
        if n_tot <= self.eps:
            return None  # no moment to pin, and the rows below would divide by ~0
        return PinTargets(n_t, e_t, e_t / n_t, abs(e_tot) > self.eps)

    def _columns(self, p, y, q, tg):
        """The base rows, each normalized by the target moment it pins so a residual always means
        the same relative thing. Centering the energy row makes a degenerate spectrum vanish rather
        than turn collinear with the number row, so the Gram filter drops it alone."""
        inv_q = 1.0 / q
        cols = []
        if self.number:
            cols.append(inv_q / tg.n)
        if self.energy and tg.has_energy:
            E = p.get_energy(y).reshape(-1)
            cols.append(inv_q * (E - tg.ebar) / tg.e)
        return cols

    @torch.no_grad()
    def rows(self, p, y, q, w, tg):
        """Whitened pin rows c_k = d_k/sqrt(w), (Ns, k) or None. They act on the natively fitted g,
        so the tilt folds in as `to_number_units`' E^(1-p) and the pinned functionals stay the
        physical n and <E> at any g_power."""
        cols = self._columns(p, y, q, tg)
        if not cols:
            return None
        scale = w.sqrt()
        if p.g_power != 1:  # g_power 1 is E^0: skip the pow so it is exactly, not nearly, a no-op
            scale = scale * p.get_energy(y).reshape(-1).clamp(min=self.eps) ** (p.g_power - 1)
        return torch.stack([c / scale for c in cols], dim=1)

    @torch.no_grad()
    def state(self, p, condition_s, y, q, tg):
        """(relative residual (k,), n, e, max|residual|) at the live iterate, in the rows' scaling.
        max|residual| rides the same fetch: the Newton loop needs it every iterate and backtrack."""
        g = p.to_number_units(y, p.fit_quantity(condition_s, y).reshape(-1).detach())
        n_dev, e_dev = _moments(p, y, q, g)
        cols = self._columns(p, y, q, tg)
        if not cols:  # both pins off: no rows, so there is no residual to form
            n, e = torch.stack([n_dev, e_dev]).tolist()
            return g.new_zeros(0), n, e, 0.0
        # the rows are normalized by n_t and centered on ebar_t, so the target's own functionals
        # are exactly 1 and 0 -- substituting them is exact, and saves a forward pass
        residual = -torch.stack([(c * g).sum() for c in cols])
        if self.number:  # rows are ordered [number, energy]; either may be absent
            residual[0] += 1.0
        n, e, worst = torch.stack([n_dev, e_dev, residual.abs().max()]).tolist()
        return residual, n, e, worst

    def _channel(self, p, y, q, w, g, tg):
        """The species' bindable PinChannel, or None with nothing to pin."""
        rows = None if tg is None else self.rows(p, y, q, w, tg)
        return None if rows is None else PinChannel(rows, (w * g * g).sum(), rcond=self.rcond)

    @torch.no_grad()
    def build(self, condition_s, ys, g_targets, weights_list, qs_list, gs_list):
        """Per-species PinChannels for this Picard iteration, kept with their targets and the
        pre-GN (n, e) checkpoint PinDiag's fractions are relative to, for the matching `solve`."""
        self._channels, self._targets, moments = [], [], []
        for j, p in enumerate(self.particles):
            y, q, w, g = ys[j].reshape(-1), qs_list[j], weights_list[j], gs_list[j]
            tg = self.targets(p, y, q, g_targets[j]) if p.supports_pins else None
            self._targets.append(tg)
            self._channels.append(self._channel(p, y, q, w, g, tg))
            if tg is not None:
                moments += _moments(p, y, q, p.to_number_units(y, g))
        vals = iter(torch.stack(moments).tolist() if moments else [])  # one fetch
        self._pre_gn = [None if tg is None else (next(vals), next(vals)) for tg in self._targets]
        return self._channels

    @torch.no_grad()
    def _relinearize(self, j, p, condition_s, y, q, tg):
        """Re-bind on a fresh Jacobian and Fisher weight at the live theta (q is fixed here)."""
        g = p.fit_quantity(condition_s, y).reshape(-1).detach()
        w = self._fisher(q, g)
        ch = self._channel(p, y, q, w, g, tg)
        return ch.bind(self.optimizer.relinearize(j, condition_s, y, w))

    @torch.no_grad()
    def solve(self, condition_s, ys, qs_list):
        """Match each species' (n, <E>) to `build`'s targets by a Newton iteration on its channel,
        the first reusing the factorization the shape GN already paid for. `cfl` and the backtrack
        are both needed: the length is blind to a saturating dtheta that barely moves g, while the
        drop alone lets such a move walk theta miles before the refusal fires."""
        for j, p in enumerate(self.particles):
            d = self.diag[j] = PinDiag()
            ch, tg = self._channels[j], self._targets[j]
            if tg is None:
                continue
            y, q = ys[j].reshape(-1), qs_list[j]
            # (n, e) track the live moments from here; (gn_n, gn_E) hold the post-GN ones
            r, n, e, worst = self.state(p, condition_s, y, q, tg)
            gn_n, gn_E = n, e
            pre_n, pre_E = self._pre_gn[j]
            d.solve_mot_n = _fraction(n - pre_n, pre_n, self.eps)
            d.solve_mot_E = _fraction(e - pre_E, pre_E, self.eps)
            # without a checkpoint the pin fractions normalize by the post-GN moment instead
            base_n = pre_n if abs(pre_n) > self.eps else gn_n
            base_E = pre_E if abs(pre_E) > self.eps else gn_E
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
                    r_try, n_try, e_try, new = self.state(p, condition_s, y, q, tg)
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
            d.res = worst
            d.pin_n = _fraction(n - gn_n, base_n, self.eps)
            d.pin_E = _fraction(e - gn_E, base_E, self.eps)
