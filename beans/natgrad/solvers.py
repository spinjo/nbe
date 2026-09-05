from __future__ import annotations

import torch


def robust_eigh(M):
    """torch.linalg.eigh for symmetric PSD M, retried once under a relative diagonal jitter."""
    try:
        return torch.linalg.eigh(M)
    except RuntimeError:
        scale = max(float(M.diagonal().abs().mean()), torch.finfo(M.dtype).tiny)
        eye = torch.eye(M.shape[-1], dtype=M.dtype, device=M.device)
        return torch.linalg.eigh(M + (1e-9 * scale) * eye)


def filtered_inverse(evals, rcond, diag_shift):
    """inv_i = keep_i / (eval_i + diag_shift*eval_max) with keep_i = eval_i > rcond*eval_max.
    Both thresholds are in eigenvalue (= sigma^2) space."""
    emax = evals.max().clamp_min(torch.finfo(evals.dtype).tiny)  # an all-zero spectrum gives 0/0
    keep = evals > rcond * emax
    return torch.where(keep, 1.0 / (evals + diag_shift * emax), torch.zeros_like(evals)), keep


class _SpectralSolver:
    """rhs (R^Ns) -> dtheta (R^Np) through the regularised pseudo-inverse of J."""

    def __init__(self, rcond=1e-12, diag_shift=0.0):
        self.rcond = rcond
        self.diag_shift = diag_shift
        self.rank = None
        self.dof = None  # sum eval/(eval+lambda): tracks diag_shift where rank, a hard cut, cannot
        self.sigma_max = None
        self.sigma_min = None
        self.n_truncated = None
        self.rhs = None
        self._evals = None  # the raw spectrum: refilter re-runs _filter on it, never a refactorize
        self._inv = self._J = None

    def _weighted_J_rhs(self, op, r, weights):
        """J (Ns, Np) and rhs = -r, both sqrt(weight)-scaled when weights are given."""
        J = op.J
        if weights is None:
            return J, -r
        sw = weights.sqrt()
        return sw[:, None] * J, -sw * r

    def refilter(self, diag_shift):
        """Re-damp the cached factorization at a new diag_shift without refactorizing."""
        if self._evals is None:
            raise NotImplementedError(f"{type(self).__name__} has no spectrum to refilter")
        self.diag_shift = diag_shift
        self._inv = self._filter()

    def _filter(self):
        evals = self._evals
        inv, keep = filtered_inverse(evals, self.rcond, self.diag_shift)
        kept = torch.where(keep, evals, torch.full_like(evals, torch.inf))
        rank, self.dof, emax, emin = (
            torch.stack([keep.sum().to(evals.dtype), (evals * inv).sum(), evals.max(), kept.min()])
            .detach()
            .tolist()
        )
        self.rank = int(rank)
        self.sigma_max = emax**0.5
        self.sigma_min = emin**0.5 if self.rank else 0.0
        self.n_truncated = min(self._J.shape) - self.rank
        return inv

    def vjp(self, vec):
        return self._J.T @ vec

    @staticmethod
    def _bcast(inv, rhs):
        return inv.unsqueeze(-1) if rhs.ndim > 1 else inv


class AssembledSVDSolver(_SpectralSolver):
    """Full thin SVD of J: the accuracy reference, resolving sigma without squaring kappa(J)."""

    def factorize(self, op, r, weights=None):
        J, rhs = self._weighted_J_rhs(op, r, weights)
        U, S, Vh = torch.linalg.svd(J, full_matrices=False)
        self._J, self.rhs = J, rhs
        self._U, self._S, self._V = U, S, Vh.transpose(-2, -1)
        self._evals = S * S
        self._inv = self._filter()

    def apply_pinv(self, rhs):
        s_inv = self._S * self._inv
        return self._V @ (self._bcast(s_inv, rhs) * (self._U.transpose(-2, -1) @ rhs))


class _EighSolver(_SpectralSolver):
    """Shared tail of the normal-equation solvers: eigh of whichever side of J^T J / J J^T is small.
    Both square the effective condition number relative to AssembledSVDSolver."""

    def factorize(self, op, r, weights=None):
        J, rhs = self._weighted_J_rhs(op, r, weights)
        evals, self._evecs = robust_eigh(self._gram(J))
        evals = evals.clamp_min(0)
        # eigh pads the min(Ns, Np) true eigenvalues, ascending, with a structural nullspace that
        # is only zero up to eigh noise; zero it here so it never reaches the filter
        evals[: evals.numel() - min(J.shape)] = 0
        self._J, self.rhs, self._evals = J, rhs, evals
        self._inv = self._filter()

    def _eig_pinv(self, v):
        return self._evecs @ (self._bcast(self._inv, v) * (self._evecs.T @ v))


class GramEighSolver(_EighSolver):
    """eigh of the Gram K = J J^T (Ns x Ns): the MLP-head regime Np >> Ns, where naive OOMs."""

    @staticmethod
    def _gram(J):
        return J @ J.T

    def apply_pinv(self, rhs):
        return self._J.T @ self._eig_pinv(rhs)


class NaiveEighSolver(_EighSolver):
    """eigh of S = J^T J (Np x Np), Sorella 1998: the direct-param regime, production default."""

    @staticmethod
    def _gram(J):
        return J.T @ J

    def apply_pinv(self, rhs):
        return self._eig_pinv(self._J.T @ rhs)


class GradientSolver(_SpectralSolver):
    """dtheta = J^T rhs, unregularized: a conditioning probe with no natural step scale, so fixed-lr
    SGD at a fixed lr (see training=natgrad_gradient). Its diagnostics stay None."""

    def factorize(self, op, r, weights=None):
        self._J, self.rhs = self._weighted_J_rhs(op, r, weights)

    def apply_pinv(self, rhs):
        return self._J.T @ rhs
