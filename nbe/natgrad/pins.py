"""The pin channel: drives a pinned unknown's moments (its pin state, moments.py: on the rows or in
closed form, or a fit that is its own moment) to the step's moment target, instead of leaving these
weak, near-degenerate Fisher directions to a naive joint fit (2608.23022 App. A.3)."""

from __future__ import annotations

import math

import torch

from .solvers import filtered_inverse, robust_eigh


class PinChannel:
    """The rank-k moment constraint bound to one cached factorization, operator and Gram from the
    solver's own regularized inverse. Its rows are sampled, so the pin moves only what the fit's
    rows resolve: directions (r, Np), F^-1 grad m_k in the Gram's kept eigenbasis, squared
    Fisher-Rao lengths evals (r,)."""

    def __init__(self, rows, gnorm, rcond):
        self.rows = rows  # (B, k), whitened, each in its own moment's relative units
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
    ITERS = 12  # Newton moves of one solve
    CFL = 1.0  # Fisher-Rao cap on one pin move

    def __init__(self, particles, optimizer, *, rcond):
        self.particles = particles
        self.optimizer = optimizer
        self.rcond = rcond  # eigenfilter on the k x k pin Gram, not on F
        self.begin_step()

    def begin_step(self):
        # per species its latest solve's |r_k| per pinned moment, relative; () once within TOL
        self.last = [None] * len(self.particles)

    def refused(self, rtol):
        """Species whose latest solve missed a moment by more than the step's rtol in relative
        units: a commit carrying it is a failure; nan fails."""
        return [
            j
            for j, missed in enumerate(self.last)
            if missed is not None and not all(r <= rtol for r in missed)
        ]

    @torch.no_grad()
    def build(self, targets, weights_list, gs_list):
        """channels: per-species PinChannels on the iterate's MomentTargets (None: unpinned)."""
        self._targets, self.channels = list(targets), []
        for j, tgt in enumerate(targets):
            if tgt is None:
                self.channels.append(None)
                continue
            w, g = weights_list[j], gs_list[j]
            cols = tgt.equations.columns()
            rows = torch.where(w > 0, cols / w.sqrt(), 0.0).T  # an empty backward row is 0, not 0/0
            self.channels.append(PinChannel(rows, (w * g * g).sum(), rcond=self.rcond))

    def _residual(self, j, condition_s, theta, mu):
        """(residual (k,), gain) at theta + directions^T mu: the target less the pin state, and
        gain() its derivative in mu (k, r), evaluated only where a move needs it. One backward
        per equation, the first on the residual's own graph: a retained graph or a batched
        backward fails through a compiled region that donates its buffers."""
        p, equations = self.particles[j], self._targets[j].equations
        live, directions = dict(p.named_parameters()), self.channels[j].directions

        def state_at():
            m = mu.detach().requires_grad_(True)
            with torch.enable_grad():
                params = live | self.optimizer.unflatten(j, theta + directions.T @ m)
                return m, equations.functional(p, condition_s, params)

        m, state = state_at()

        @torch.enable_grad()
        def gain():
            rows = []
            for eq in range(len(equations.kinds)):
                m_eq, c = (m, state) if eq == 0 else state_at()
                rows.append(torch.autograd.grad(c[eq], m_eq)[0])
            return torch.stack(rows)

        return self._targets[j].target - state.detach(), gain

    @torch.no_grad()
    def solve(self, condition_s):
        """Newton on each pinned species' pin state toward build's targets, theta +
        directions^T mu, each move's Fisher-Rao length capped at CFL; theta takes the iterate
        nearest the target, one short of TOL a refusal."""
        for j, tgt in enumerate(self._targets):
            if tgt is None:
                continue
            ch = self.channels[j]
            theta = self.optimizer.flat(j)
            mu = theta.new_zeros(ch.rank)
            r, gain = self._residual(j, condition_s, theta, mu)
            best, mu_best, r_best, its = float(r.abs().max()), mu, r, 0
            while ch.rank and its < self.ITERS and best > self.TOL:
                step, length = ch.step(r, gain())
                scale = (self.CFL / length).clamp(max=1.0)  # a zero move: inf -> 1
                mu = mu + scale * step
                r, gain = self._residual(j, condition_s, theta, mu)
                worst = float(r.abs().max())
                its += 1
                if not math.isfinite(worst):
                    break
                if worst < best:
                    best, mu_best, r_best = worst, mu, r
            if its:
                self.optimizer.add_flat(j, ch.directions.T @ mu_best)
            self.last[j] = () if best <= self.TOL else tuple(r_best.abs().tolist())
