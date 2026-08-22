from __future__ import annotations

import torch


def robust_eigh(M):
    """torch.linalg.eigh for symmetric PSD M, retried under escalating relative diagonal jitter.
    Catches RuntimeError, not just LinAlgError: cuSOLVER non-convergence surfaces as a plain one."""
    try:
        return torch.linalg.eigh(M)
    except RuntimeError:
        scale = max(float(M.diagonal().abs().mean()), torch.finfo(M.dtype).tiny)
        eye = torch.eye(M.shape[-1], dtype=M.dtype, device=M.device)
        for jitter in (1e-12, 1e-9, 1e-6):
            try:
                return torch.linalg.eigh(M + (jitter * scale) * eye)
            except RuntimeError:
                continue
        raise


def filtered_inverse(evals, rcond, diag_shift, max_rank=None):
    """inv_i = keep_i / (eval_i + diag_shift*eval_max), keeping the max_rank largest evals above
    rcond*eval_max. Shared with natgrad.pins; every threshold is in eigenvalue (= sigma^2) space."""
    emax = evals.max().clamp_min(torch.finfo(evals.dtype).tiny)  # an all-zero spectrum gives 0/0
    keep = evals > (rcond or 0.0) * emax
    if max_rank is not None and max_rank < evals.numel():
        top = torch.topk(torch.where(keep, evals, torch.zeros_like(evals)), max_rank).indices
        capped = torch.zeros_like(keep)
        capped[top] = True
        keep = keep & capped
    lam = (diag_shift or 0.0) * emax
    return torch.where(keep, 1.0 / (evals + lam), torch.zeros_like(evals)), keep


class SpectralSolver:
    """rhs (R^Ns) -> dtheta (R^Np) through the regularised pseudo-inverse of J.

    `sigma` is descending, but its length and fidelity are per-class: exact (Assembled), k-truncated
    (Truncated), or -- on the eigh routes -- padded by a structural nullspace and resolved only down
    to ~sqrt(eps)*sigma_max, below which `sigma_min` is eigh noise, not a singular value.
    """

    def __init__(self, rcond=1e-12, diag_shift=None):
        self.rcond = rcond
        self.diag_shift = diag_shift
        self.sigma = None
        self.rank = None
        self.dof = None
        self.sigma_max = None
        self.sigma_min = None
        self.n_truncated = None
        self._evals = None  # RAW spectrum: refilter re-runs _filter on it, never a refactorization
        self._inv = self._J = self._rhs = self._op = None

    def _weighted_J_rhs(self, op, r, weights, chunk_size):
        """J (Ns, Np) and rhs = -r, both sqrt(weight)-scaled when weights are given."""
        J = op.assemble(chunk_size=chunk_size)
        if weights is None:
            return J, -r
        sw = weights.sqrt()
        return sw[:, None] * J, -sw * r

    @property
    def rhs(self):
        return self._rhs

    def diagnostics(self):
        """Spectrum scalars from the last factorize; dof = sum eval/(eval+lambda) tracks diag_shift
        where rank, a hard-cut survivor count, cannot."""
        return {
            "sigma_min": self.sigma_min,
            "rank": self.rank,
            "dof": self.dof,
            "n_truncated": self.n_truncated,
            "sigma_max": self.sigma_max,
        }

    def refilter(self, diag_shift):
        """Re-damp the cached factorization at a new diag_shift without refactorizing."""
        if self._evals is None:
            raise NotImplementedError(f"{type(self).__name__} has no spectrum to refilter")
        self.diag_shift = diag_shift
        self._inv = self._filter(min(self._J.shape))

    def _filter(self, rank_ceiling):
        """Filter the cached spectrum, record the diagnostics, return inv."""
        inv, keep = filtered_inverse(
            self._evals, self.rcond, self.diag_shift, max_rank=rank_ceiling
        )
        rank, self.dof, self.sigma_max = (  # one host fetch for all three
            torch.stack(
                [keep.sum().to(self._evals.dtype), (self._evals * inv).sum(), self.sigma.max()]
            )
            .detach()
            .tolist()
        )
        self.rank = int(rank)
        self.sigma_min = float(self.sigma[self.rank - 1]) if self.rank else 0.0
        self.n_truncated = int(rank_ceiling - self.rank)  # against min(Ns,Np), not len(sigma)
        return inv

    def jvp(self, delta_flat):
        return self._J @ delta_flat

    def vjp(self, vec):
        return self._J.T @ vec

    def unflatten(self, flat):
        return self._op.unflatten(flat)

    @staticmethod
    def _bcast(inv, rhs):
        return inv.unsqueeze(-1) if rhs.ndim > 1 else inv


class _SVDSolver(SpectralSolver):
    """Shared tail of the SVD solvers: subclasses supply only the decomposition."""

    def _factorize_from_svd(self, J, rhs, op, U, S, V):
        self._J, self._rhs, self._op = J, rhs, op
        self._U, self._V = U, V  # V is the RIGHT factor, so a full SVD passes Vh transposed
        self.sigma = S
        self._evals = S * S
        self._inv = self._filter(min(J.shape))

    def apply_pinv(self, rhs):
        s_inv = self.sigma * self._inv  # sigma/(sigma^2 + lambda)
        return self._V @ (self._bcast(s_inv, rhs) * (self._U.transpose(-2, -1) @ rhs))


class AssembledSVDSolver(_SVDSolver):
    """Full thin SVD of J: the accuracy reference, resolving sigma without squaring kappa(J)."""

    def factorize(self, op, r, weights=None, chunk_size=None):
        J, rhs = self._weighted_J_rhs(op, r, weights, chunk_size)
        U, S, Vh = torch.linalg.svd(J, full_matrices=False)
        self._factorize_from_svd(J, rhs, op, U, S, Vh.transpose(-2, -1))


class TruncatedSVDSolver(_SVDSolver):
    """Top-k randomized SVD of J (Sven, arXiv:2604.01279); k must cover the effective rank.
    `rtol` cuts in SINGULAR-value space, reaching the shared eigenvalue-space filter as rtol^2."""

    def __init__(self, rtol=1e-3, diag_shift=None, k=None, power_iterations=2):
        super().__init__(rcond=rtol * rtol, diag_shift=diag_shift)
        self.k = k
        self.power_iterations = power_iterations

    def factorize(self, op, r, weights=None, chunk_size=None):
        J, rhs = self._weighted_J_rhs(op, r, weights, chunk_size)
        k_eff = min(self.k or min(J.shape), min(J.shape))
        q = min(k_eff + 5, min(J.shape))  # oversample: the extra block converges the top k_eff
        U, S, V = torch.svd_lowrank(J, q=q, niter=self.power_iterations)
        self._factorize_from_svd(J, rhs, op, U[:, :k_eff], S[:k_eff], V[:, :k_eff])


class _EighSolver(SpectralSolver):
    """Shared tail of the normal-equation solvers: eigh of whichever side of J^T J / J J^T is small.
    Both square the effective condition number relative to AssembledSVDSolver."""

    def factorize(self, op, r, weights=None, chunk_size=None):
        J, rhs = self._weighted_J_rhs(op, r, weights, chunk_size)
        evals, self._evecs = robust_eigh(self._gram(J))  # ascending, and _inv follows it
        self._J, self._rhs, self._op = J, rhs, op
        self._evals = evals.clamp_min(0)
        self.sigma = self._evals.sqrt().flip(0)  # descending, unlike _evals
        self._inv = self._filter(min(J.shape))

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


class GradientSolver(SpectralSolver):
    """dtheta = J^T rhs, unregularized: a conditioning probe with no natural step scale, so fixed-lr
    SGD (step_control=none; see training=natgrad_gradient). Its diagnostics stay None."""

    def factorize(self, op, r, weights=None, chunk_size=None):
        self._J, self._rhs = self._weighted_J_rhs(op, r, weights, chunk_size)
        self._op = op

    def apply_pinv(self, rhs):
        return self._J.T @ rhs
