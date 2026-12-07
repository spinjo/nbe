from __future__ import annotations

import torch


class NonFiniteSolveError(ArithmeticError):
    """A Gram or Fisher matrix with a nan/inf entry: no jitter repairs it, the step must retry."""


def robust_eigh(M):
    """torch.linalg.eigh for symmetric PSD M, retried once under a relative diagonal jitter."""
    try:
        return torch.linalg.eigh(M)
    except RuntimeError:
        # checked only on failure, so a healthy solve pays no device sync
        if not bool(torch.isfinite(M).all()):
            raise NonFiniteSolveError("non-finite matrix in eigh") from None
        scale = max(float(M.diagonal().abs().mean()), torch.finfo(M.dtype).tiny)
        eye = torch.eye(M.shape[-1], dtype=M.dtype, device=M.device)
        return torch.linalg.eigh(M + (1e-9 * scale) * eye)


def filtered_inverse(evals, rcond, diag_shift):
    """Truncated, Tikhonov-damped 1/eval. Both thresholds are relative to eval_max, so they live in
    eigenvalue (= sigma^2) space."""
    emax = evals.max().clamp_min(torch.finfo(evals.dtype).tiny)
    keep = evals > rcond * emax
    return torch.where(keep, 1.0 / (evals + diag_shift * emax), torch.zeros_like(evals)), keep


def _scale_rows(vec, mat):
    """vec (k,) scaling each spectral coordinate of mat, which is (k,) or (k, m)."""
    return (vec.unsqueeze(-1) if mat.ndim > 1 else vec) * mat


def spectrum_diagnostics(values):
    """The optimizer diagnostics from fetched (rank, n_truncated, dof, eval_max, kept eval_min)."""
    rank, n_truncated, dof, eval_max, eval_min = values
    rank = int(rank)
    return {
        "sigma_max": eval_max**0.5,
        "sigma_min": eval_min**0.5 if rank else 0.0,
        "rank": rank,
        "n_truncated": int(n_truncated),
        "dof": dof,
    }


class _Solver:
    """rhs (R^Ns) -> dtheta (R^Np) through the regularized pseudo-inverse of J; apply_pinv_adjoint
    is its transpose, dtheta-space -> rhs-space."""

    def __init__(self, rcond=1e-12, diag_shift=0.0):
        self.rcond = rcond
        self.diag_shift = diag_shift
        self.spectrum = self.rhs = self._inv = self._J = None

    def _weighted_J_rhs(self, J, r, weights):
        """J (Ns, Np) and rhs = -r, both sqrt(weight)-scaled when weights are given."""
        if weights is None:
            return J, -r
        sw = weights.sqrt()
        return sw[:, None] * J, -sw * r

    def _filter(self, evals, diag_shift):
        """Damp at diag_shift, or at the configured self.diag_shift when None."""
        if diag_shift is None:
            diag_shift = self.diag_shift
        inv, keep = filtered_inverse(evals, self.rcond, diag_shift)
        kept = torch.where(keep, evals, torch.full_like(evals, torch.inf))
        rank = keep.sum().to(evals.dtype)
        # left on the device for the caller's own fetch; dof = sum eval/(eval+lambda) tracks
        # diag_shift where rank, a hard cut, cannot
        self.spectrum = torch.stack(
            [rank, min(self._J.shape) - rank, (evals * inv).sum(), evals.max(), kept.min()]
        ).detach()
        self._inv = inv

    def vjp(self, vec):
        return self._J.T @ vec


class AssembledSVDSolver(_Solver):
    """Full thin SVD of J: the accuracy reference, resolving sigma without squaring kappa(J)."""

    def factorize(self, J, r, weights=None, diag_shift=None):
        J, rhs = self._weighted_J_rhs(J, r, weights)
        U, S, Vh = torch.linalg.svd(J, full_matrices=False)
        self._J, self.rhs = J, rhs
        self._U, self._S, self._V = U, S, Vh.transpose(-2, -1)
        self._filter(S * S, diag_shift)

    def apply_pinv(self, rhs):
        return self._V @ _scale_rows(self._S * self._inv, self._U.transpose(-2, -1) @ rhs)

    def apply_pinv_adjoint(self, vec):
        return self._U @ _scale_rows(self._S * self._inv, self._V.transpose(-2, -1) @ vec)


class _EighSolver(_Solver):
    """Shared tail of the normal-equation solvers: eigh of whichever side of J^T J / J J^T is small.
    Both square the effective condition number relative to AssembledSVDSolver."""

    def factorize(self, J, r, weights=None, diag_shift=None):
        J, rhs = self._weighted_J_rhs(J, r, weights)
        evals, self._evecs = robust_eigh(self._gram(J))
        evals = evals.clamp_min(0)
        # eigh's padded structural nullspace is zero only to its own noise; never filter on it
        evals[: evals.numel() - min(J.shape)] = 0
        self._J, self.rhs = J, rhs
        self._filter(evals, diag_shift)

    def _eig_pinv(self, v):
        return self._evecs @ _scale_rows(self._inv, self._evecs.T @ v)


class GramEighSolver(_EighSolver):
    """eigh of the Gram K = J J^T (Ns x Ns): the MLP-head regime Np >> Ns, where naive OOMs."""

    @staticmethod
    def _gram(J):
        return J @ J.T

    def apply_pinv(self, rhs):
        return self._J.T @ self._eig_pinv(rhs)

    def apply_pinv_adjoint(self, vec):
        return self._eig_pinv(self._J @ vec)


class NaiveEighSolver(_EighSolver):
    """eigh of S = J^T J (Np x Np), Sorella 1998: the direct-param regime, production default."""

    @staticmethod
    def _gram(J):
        return J.T @ J

    def apply_pinv(self, rhs):
        return self._eig_pinv(self._J.T @ rhs)

    def apply_pinv_adjoint(self, vec):
        return self._J @ self._eig_pinv(vec)
