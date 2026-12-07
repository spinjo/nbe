"""The pin channel: drives a pinned unknown's moments (its pin state, moments.py: on the rows or in
closed form, or a fit that is its own moment) to the step's moment target, instead of leaving these
weak, near-degenerate Fisher directions to a naive joint fit (nbe.pdf App. A.3)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from .solvers import filtered_inverse, robust_eigh


@dataclass
class PinStepTotals:
    """One unknown's pin activity summed over a step's Picard iterations, per head moment in its
    equations' relative units: solve_mot the shape GN's own motion of the pinned moment (its
    curvature leak past the neutralisation), pin what the pin solve then moved."""

    solve_mot: dict = field(default_factory=lambda: {"n": 0.0, "e": 0.0, "g": 0.0})
    pin: dict = field(default_factory=lambda: {"n": 0.0, "e": 0.0, "g": 0.0})
    length: float = 0.0  # largest Fisher-Rao move length taken
    iters: float = 0.0


@dataclass
class PinRecord:
    """One species' latest pin solve, the one the committed state carries."""

    refusal: str | None  # None (reached tol), "rank", "iterations"
    r: tuple  # a refusal's |r_k| per pinned moment, relative (empty when it reached tol)


class PinChannel:
    """The rank-k moment constraint bound to one cached factorization, operator and Gram from the
    solver's own regularized inverse. Its rows are sampled, so the pin moves only what the fit's
    rows resolve: directions (r, Np), F^-1 grad m_k in the Gram's kept eigenbasis, squared
    Fisher-Rao lengths evals (r,)."""

    def __init__(self, rows, gnorm, rcond):
        self.rows = rows  # (Ns, k), whitened, each in its own moment's relative units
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
        evals = evals.clamp_min(0)
        inv, keep = filtered_inverse(evals, self.rcond, 0.0)
        self._Ginv = evecs @ (inv[:, None] * evecs.T)
        self.rank = int(keep.sum())
        self.directions = evecs[:, keep].T @ self._FM
        self.evals = evals[keep]
        return self

    @torch.no_grad()
    def neutralize(self, delta_flat):
        """M @ neutralize(d) == 0 on the Gram's kept subspace: the KKT solution of
        min ||J d - b|| s.t. M d = 0 in F."""
        if not self.rank:
            return delta_flat
        return delta_flat - self._FM.T @ (self._Ginv @ (self._M @ delta_flat))

    @torch.no_grad()
    def neutralize_adjoint(self, vec):
        if not self.rank:
            return vec
        return vec - self._M.T @ (self._Ginv @ (self._FM @ vec))

    @torch.no_grad()
    def step(self, residual, gain):
        """(mu, length): the Newton move dtheta = directions^T mu, gain (k, r) the residual
        functionals' response to the directions (least squares where r < k), with its
        Fisher-Rao length relative to <g,g>_W (a 0-dim tensor) -- 1 is a move that doubles the
        fit."""
        mu = torch.linalg.lstsq(gain, residual.unsqueeze(-1)).solution.squeeze(-1)
        length = ((self.evals * mu.square()).sum() / self.gnorm).sqrt()
        return mu, length


class Pins:
    """The march's pin channel on the shape GN's own Fisher weight: a Newton solve of the pin
    state along the pin directions of the one factorization the GN step bound."""

    # relative residual at which a pin solve stops: the state is the same functional on both sides
    # (no MC floor), so this sits a few decades above round-off
    TOL = 1e-10

    def __init__(self, particles, optimizer, *, iters, cfl, rcond):
        self.particles = particles
        self.optimizer = optimizer
        self.iters = iters  # Newton moves of one solve
        self.cfl = cfl  # Fisher-Rao cap on one pin move
        self.rcond = rcond  # eigenfilter on the k x k pin Gram, not on F
        self.begin_step()

    def begin_step(self):
        """Reset the totals that `solve` accumulates over the step's Picard iterations."""
        self.total = [PinStepTotals() for _ in self.particles]
        self.last = [None] * len(self.particles)

    def refused(self, rtol):
        """Species whose latest solve missed a moment by more than the step's rtol in relative
        units: a commit carrying it is a failure; nan fails."""
        return [
            j
            for j, rec in enumerate(self.last)
            if rec is not None and not all(r <= rtol for r in rec.r)
        ]

    def stats(self):
        """The step's pin motion: per-species lists, then the worst move length and iterations."""
        out = {}
        for key in ("solve_mot", "pin"):
            for moment in ("n", "e", "g"):
                out[f"{key}_{moment}"] = [getattr(d, key)[moment] for d in self.total]
        out["pin_len"] = max(d.length for d in self.total)
        out["pin_iters"] = max(d.iters for d in self.total)
        return out

    @torch.no_grad()
    def build(self, ys, targets, weights_list, gs_list):
        """channels: per-species PinChannels on the iterate's MomentTargets (None: unpinned)."""
        self._targets, self.channels = list(targets), []
        for j, tgt in enumerate(targets):
            if tgt is None:
                self.channels.append(None)
                continue
            y, w, g = ys[j].reshape(-1), weights_list[j], gs_list[j]
            cols = tgt.equations.columns(self.particles[j], y)
            rows = torch.where(w > 0, cols / w.sqrt(), 0.0).T  # an empty reverse row is 0, not 0/0
            self.channels.append(PinChannel(rows, (w * g * g).sum(), rcond=self.rcond))

    def _residual(self, j, condition_s, theta, mu):
        """(residual (k,), gain (k, r)) at theta + directions^T mu: the target less the pin state,
        and its derivative in mu. One backward per equation: a retained graph or a batched backward
        fails through a compiled region that donates its buffers."""
        p, equations = self.particles[j], self._targets[j].equations
        live, directions = dict(p.named_parameters()), self.channels[j].directions

        def state_at(m):
            at = theta + directions.T @ m
            params = live | self.optimizer.unflatten(j, at)
            return equations.functional(p, condition_s, params)

        state, gain = None, []
        with torch.enable_grad():
            for eq in range(len(equations.kinds)):
                m = mu.detach().requires_grad_(True)
                c = state_at(m)
                gain.append(torch.autograd.grad(c[eq], m)[0])
                state = c.detach() if state is None else state
        return self._targets[j].target - state, torch.stack(gain)

    @torch.no_grad()
    def solve(self, condition_s):
        """Newton on each pinned species' pin state toward build's targets, theta +
        directions^T mu, each move's Fisher-Rao length capped at cfl; theta takes the iterate
        nearest the target, one short of TOL a refusal."""
        for j, tgt in enumerate(self._targets):
            if tgt is None:
                continue
            ch, tot = self.channels[j], self.total[j]
            theta = self.optimizer.flat(j)
            mu = theta.new_zeros(ch.rank)
            r, gain = self._residual(j, condition_s, theta, mu)
            r_gn = r_best = r
            best, mu_best, its = float(r.abs().max()), mu, 0
            while ch.rank and its < self.iters and best > self.TOL:
                step, length = ch.step(r, gain)
                scale = (self.cfl / length).clamp(max=1.0)  # a zero move: inf -> 1
                mu = mu + scale * step
                r, gain = self._residual(j, condition_s, theta, mu)
                worst, moved = torch.stack([r.abs().max(), length * scale]).tolist()  # one fetch
                its += 1
                if not math.isfinite(worst):
                    break
                tot.length = max(tot.length, moved)
                if worst < best:
                    best, mu_best, r_best = worst, mu, r
            if its:
                self.optimizer.add_flat(j, ch.directions.T @ mu_best)
            tot.iters = max(tot.iters, float(its))
            refusal = None if best <= self.TOL else "iterations" if ch.rank else "rank"
            # the GN step was neutralised along the pins, so this solve alone moved the moments
            self.last[j] = PinRecord(
                refusal, () if refusal is None else tuple(r_best.abs().tolist())
            )
            moved = torch.stack([tgt.move - r_gn, r_gn - r_best]).tolist()
            for moment, solve_mot, pin in zip(tgt.equations.moments, *moved, strict=True):
                tot.solve_mot[moment] += solve_mot
                tot.pin[moment] += pin
