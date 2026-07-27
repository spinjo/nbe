"""Rank-k moment constraint on a factorized Gauss-Newton solve.

The moment functionals m_k = sum_s d_k(y_s) g(y_s) are linear in g, so grad_theta m_k = J^T d_k;
whitened as c_k = d_k/sqrt(w) they pass through the solver's own regularized inverse (apply_pinv ==
F^-1 J^T sqrt(W)). The same inverse appears in the constraint operator and in its Gram, so
``M @ step(r) == r`` holds at any rcond/diag_shift -- conditioning only selects WHICH theta-move
realizes it.
"""

from __future__ import annotations

import torch

from .solvers import _filtered_inverse, _robust_eigh


class MomentChannel:
    """Bound to one factorization; owns both the constrained shape step and the moment move.

    rows: (Ns, k) whitened, scale-normalized moment rows. gnorm: <g,g>_W = sum(g/q), the metric
    scale making a move's Fisher-Rao length relative. rcond: eigenfilter on the k x k moment Gram --
    a leverage test, not the solver's spectral filter on F (det G ~ n^2*Var(E) for the (n, <E>)
    pair, so it cuts on relative energy spread)."""

    def __init__(self, rows, gnorm, rcond=1e-10):
        self.rows = rows
        self.gnorm = max(float(gnorm), torch.finfo(torch.get_default_dtype()).tiny)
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
        """Attach to the solver's current factorization. Must be called while THAT species'
        factorization is cached (the solver instance is shared across species)."""
        if not self.k:
            return self
        cols = [self.rows[:, j] for j in range(self.k)]
        self._M = torch.stack([solver.vjp(c) for c in cols])
        self._FM = torch.stack([solver.apply_pinv(c) for c in cols])
        G = self._M @ self._FM.T
        G = 0.5 * (G + G.T)  # symmetrize away the fp asymmetry of two separate matmuls
        evals, evecs = _robust_eigh(G)
        inv, keep = _filtered_inverse(evals.clamp_min(0), self.rcond, None)
        self._Ginv = evecs @ (inv[:, None] * evecs.T)
        self.rank = int(keep.sum())
        return self

    @torch.no_grad()
    def project(self, delta_flat):
        """The moment content of a step, in the same relative units as ``step``'s residual."""
        if not self.rank:
            return None
        return self._M @ delta_flat

    @torch.no_grad()
    def neutralize(self, delta_flat):
        """Remove the moment component: M @ neutralize(d) == 0 exactly. The KKT solution of
        min ||J d - b|| s.t. M d = 0 in the F-metric."""
        if not self.rank:
            return delta_flat
        return delta_flat - self._FM.T @ (self._Ginv @ (self._M @ delta_flat))

    @torch.no_grad()
    def step(self, residual):
        """Minimum-F-norm move achieving M @ dtheta = residual, with its relative Fisher-Rao length
        sqrt(r^T G^-1 r / <g,g>_W) -- 1 for a move that doubles the fit."""
        if not self.rank:
            return None, 0.0
        lam = self._Ginv @ residual
        length = float((residual @ lam).clamp_min(0).sqrt()) / self.gnorm**0.5
        return self._FM.T @ lam, length
