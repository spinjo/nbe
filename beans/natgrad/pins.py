"""The pin channel: constrains a species' (n, <E>) to the target's, instead of leaving these weak,
near-degenerate Fisher directions to a naive joint fit."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .solvers import filtered_inverse, robust_eigh


@torch.no_grad()
def fisher_weight(q, g, eps):
    """The shape GN's Fisher-Rao weight 1/(q*g); its scale stationarity sum_i w_i g_i r_i = 0 is the
    unbiased IS-moment match."""
    return 1.0 / (q * g).clamp(min=eps)


@dataclass
class PinDiag:
    """One species' pin motion over one Picard iteration, as fractions of the pre-GN IS baseline:
    solve_mot = post-GN - pre-GN, pin = post-pin - post-GN."""

    solve_mot_n: float = 0.0
    solve_mot_E: float = 0.0
    pin_n: float = 0.0
    pin_E: float = 0.0
    length: float = 0.0  # largest Fisher-Rao move length taken
    iters: float = 0.0
    skipped: bool = False
    res: float = 0.0  # max|r| the solve exited on, in the same units as `tol`


@dataclass
class PinTargets:
    """Target IS moments in number units; e / n centers the energy row."""

    n: torch.Tensor
    e: torch.Tensor
    has_energy: bool  # leverage gate: a zero total energy has no row


def _fraction(delta, base, eps):
    return delta / base if abs(base) > eps else 0.0


def _moments(p, y, q, gn):
    """The IS (n, e) moments of a number-units quantity, as unfetched scalars."""
    inv_q = 1.0 / q
    return (inv_q * gn).sum(), (inv_q * p.get_energy(y).reshape(-1) * gn).sum()


class PinChannel:
    """The rank-k moment constraint bound to one cached factorization. Operator and Gram both come
    from the solver's own regularized inverse, so M @ step(r) == r at any solver conditioning."""

    def __init__(self, rows, gnorm, rcond):
        self.rows = rows  # (Ns, k), whitened and normalized by their own target moments
        self.gnorm = gnorm.clamp_min(torch.finfo(rows.dtype).tiny)  # <g,g>_W
        self.rcond = rcond
        self.rank = 0  # no leverage until bind

    @torch.no_grad()
    def bind(self, solver):
        """Attach to the shared solver's cached factorization, which must be this species'."""
        self._M = solver.vjp(self.rows).T  # (k, Np) grad_theta m_k, all rows in one matmul
        self._FM = solver.apply_pinv(self.rows).T  # (k, Np) F^-1 grad_theta m_k
        G = self._M @ self._FM.T  # (k, k) Gram G_kl = grad m_k . F^-1 grad m_l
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
        """Minimum-F-norm move achieving M @ dtheta = residual, with its Fisher-Rao length relative
        to <g,g>_W -- 1 is a move that doubles the fit."""
        lam = self._Ginv @ residual
        length = float((residual @ lam / self.gnorm).clamp_min(0).sqrt())
        return self._FM.T @ lam, length


class Pins:
    """The march's pin channel, relinearized on the shape GN's own Fisher weight."""

    _BACKTRACKS = 12  # halvings of one pin move before it is refused whole
    _MIN_DROP = 0.5  # an accepted alpha must cut max|r| by at least this factor

    def __init__(self, particles, optimizer, *, number, energy, iters, tol, cfl, rcond):
        self.particles = particles
        self.optimizer = optimizer
        self.eps = particles[0].eps
        self.number = number
        self.energy = energy
        self.iters = iters  # chord-Newton residual refreshes (one forward each)
        self.tol = tol  # relative pin residual for early exit
        self.cfl = cfl  # Fisher-Rao cap on one pin move
        self.rcond = rcond  # eigenfilter on the k x k pin Gram, not on F
        self.clear()
        self.begin_step()

    def begin_step(self):
        """Reset the totals `stats` reports, accumulated over the step's Picard iterations."""
        self.total = [PinDiag() for _ in self.particles]

    def clear(self):
        """No solve this iteration: drop the diagnostics rather than re-report the last one's."""
        self.diag = [PinDiag() for _ in self.particles]

    def end_iteration(self, accumulate):
        """With accumulate, fold the iteration into the step totals."""
        if not accumulate:
            return
        for tot, d in zip(self.total, self.diag, strict=True):
            for f in ("solve_mot_n", "solve_mot_E", "pin_n", "pin_E"):
                setattr(tot, f, getattr(tot, f) + getattr(d, f))
            # worst over the iterations, and on `total`: the exit iteration clear()s `diag`
            for f in ("length", "iters", "skipped"):
                setattr(tot, f, max(getattr(tot, f), getattr(d, f)))
            if d.skipped:  # neutralize left this solve as the only carrier of (n, <E>)
                tot.res = max(tot.res, d.res)

    def stats(self):
        """The step's pin motion: per-species lists, then the worst move length and iterations."""
        keys = ("solve_mot_n", "solve_mot_E", "pin_n", "pin_E")
        out = {key: [getattr(d, key) for d in self.total] for key in keys}
        out["pin_len"] = max(d.length for d in self.total)
        out["pin_iters"] = max(d.iters for d in self.total)
        return out

    def _columns(self, p, y, q, tg):
        """Rows normalized by the moment each pins, so a residual is always relative; the energy
        row is centered so a degenerate spectrum vanishes instead of aliasing the number row."""
        inv_q = 1.0 / q
        cols = []
        if self.number:
            cols.append(inv_q / tg.n)
        if self.energy and tg.has_energy:
            E = p.get_energy(y).reshape(-1)
            cols.append(inv_q * (E - tg.e / tg.n) / tg.e)
        return cols

    @torch.no_grad()
    def rows(self, p, y, q, w, tg):
        """Whitened pin rows (Ns, k), or None. They act on the fitted g, so the tilt folds in
        as E^(1-g_power), keeping the pinned functionals the physical n and <E>."""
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
        rows = None if tg is None else self.rows(p, y, q, w, tg)
        return None if rows is None else PinChannel(rows, (w * g * g).sum(), rcond=self.rcond)

    @torch.no_grad()
    def build(self, ys, g_targets, weights_list, qs_list, gs_list):
        """Per-species PinChannels, with the pre-GN (n, e) checkpoint `solve`'s fractions use. The
        target moments gate each species' leverage; they and the checkpoint share one fetch."""
        pinned = [j for j, p in enumerate(self.particles) if p.supports_pins]
        moments = []  # per pinned species: the target's (n, e), then the pre-GN fit's (n, e)
        for j in pinned:
            p, y, q = self.particles[j], ys[j].reshape(-1), qs_list[j]
            moments += _moments(p, y, q, p.to_number_units(y, g_targets[j].reshape(-1)))
            moments += _moments(p, y, q, p.to_number_units(y, gs_list[j]))
        fetched = torch.stack(moments).tolist() if moments else []
        self._channels, self._targets, self._pre_gn = [], [], []
        for j, p in enumerate(self.particles):
            tg = pre_gn = None
            if j in pinned:
                k = 4 * pinned.index(j)
                n_tot, e_tot, pre_n, pre_E = fetched[k : k + 4]
                if n_tot > self.eps:  # else no moment to pin, and the rows would divide by ~0
                    tg = PinTargets(moments[k], moments[k + 1], abs(e_tot) > self.eps)
                    pre_gn = (pre_n, pre_E)
            y, q, w, g = ys[j].reshape(-1), qs_list[j], weights_list[j], gs_list[j]
            self._targets.append(tg)
            self._pre_gn.append(pre_gn)
            self._channels.append(self._channel(p, y, q, w, g, tg))
        return self._channels

    @torch.no_grad()
    def _relinearize(self, j, p, condition_s, y, q, tg):
        """Re-bind on a fresh Jacobian and Fisher weight at the live theta (q is fixed here)."""
        g = p.fit_quantity(condition_s, y).reshape(-1).detach()
        w = fisher_weight(q, g, self.eps)
        ch = self._channel(p, y, q, w, g, tg)
        return ch.bind(self.optimizer.relinearize(j, condition_s, y, w))

    @torch.no_grad()
    def solve(self, condition_s, ys, qs_list):
        """Match each species' (n, <E>) to `build`'s targets by a Newton iteration whose first step
        reuses the shape GN's factorization. `cfl` and the backtrack are both needed: the length is
        blind to a saturating dtheta that barely moves g, and the drop alone lets such a move walk
        theta miles before the refusal fires."""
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
            # nothing pinned (ch None): the solve_mot checkpoint is all this species wanted
            if ch is not None and not ch.rank:  # no leverage on any row, e.g. a flat spectrum
                d.skipped = True
            elif ch is not None:
                snap = self.optimizer.snapshot(j)
                for it in range(self.iters):
                    if worst <= self.tol:
                        break
                    if it:  # the chord's linearization went stale: make it a true Newton
                        ch = self._relinearize(j, p, condition_s, y, q, tg)
                        if not ch.rank:
                            d.skipped = True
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
                        d.skipped = True
                        break
                    snap = self.optimizer.snapshot(j)
                    r, n, e, worst = r_try, n_try, e_try, new
                    d.length = max(d.length, length * scale)
                    d.iters = it + 1.0
            d.res = worst  # a refused species reports where it stalled, not 0
            d.pin_n = _fraction(n - gn_n, pre_n, self.eps)
            d.pin_E = _fraction(e - gn_E, pre_E, self.eps)
