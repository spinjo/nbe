from __future__ import annotations

import torch


def _diagnostics(sigma, rank, rank_ceiling):
    # n_truncated counts against rank_ceiling=min(Ns,Np), not sigma.numel() (Gram sigma carries structural nullspace)
    if sigma is None or not sigma.numel():
        return None, None, None
    sigma = sigma.detach()
    sigma_max = float(sigma.max())
    sigma_min = float(sigma[rank - 1]) if rank > 0 else 0.0
    return sigma_max, sigma_min, int(rank_ceiling - rank)


def _smooth_factor(x, rtol_smooth):
    """Sixth-power soft filter on the inverse spectrum: 1/(1+(rtol_smooth/x)^6) (NetKet pinv_smooth).
    x is the eigenvalue spectrum normalised to its max -- (sigma/sigma_max)^2 -- so it is consistent
    across all three solvers (the SVD route squares its singular values first). x=0 gives 0, matching
    the hard mask."""
    return 1.0 / (1.0 + (rtol_smooth / x) ** 6)


def _filtered_inverse(evals, rcond, diag_shift, rtol_smooth):
    """Regularised inverse of an eigenvalue spectrum (evals >= 0), shared by all three solvers.
    rcond hard-drops eval_i < rcond*eval_max (nullspace / 0-spectrum guard); diag_shift adds Tikhonov
    damping lambda = diag_shift*eval_max (relative, scale-invariant); rtol_smooth applies the soft
    filter on top. Returns (inv, keep) with inv_i = keep_i / (eval_i + lambda) * smooth_i."""
    emax = evals.max().clamp_min(torch.finfo(evals.dtype).tiny)   # guard an all-zero spectrum (0/0)
    keep = evals > (rcond or 0.0) * emax                          # rcond None -> no hard cutoff (rely on diag_shift)
    lam = (diag_shift or 0.0) * emax                             # None/0 -> no damping
    inv = torch.where(keep, 1.0 / (evals + lam), torch.zeros_like(evals))
    if rtol_smooth is not None:
        inv = inv * _smooth_factor(evals / emax, rtol_smooth)
    return inv, keep


class _SpectralSolver:
    # rcond/rtol_smooth/diag_shift all act in eval (sigma^2) space, so they are consistent across the
    # three solvers (the SVD route squares its singular values first).
    def __init__(self, rcond=1e-12, rtol_smooth=None, diag_shift=None):
        self.rcond = rcond            # drop eval_i < rcond*eval_max (nullspace / 0-spectrum guard)
        self.rtol_smooth = rtol_smooth   # soft filter; None -> hard rcond only
        self.diag_shift = diag_shift     # Tikhonov damping lambda = diag_shift*eval_max; None -> off
        self.sigma = None
        self.rank = None
        self.sigma_max = None
        self.sigma_min = None
        self.n_truncated = None

    def _weighted_J_rhs(self, op, r, weights, chunk_size):
        J = op.assemble(chunk_size=chunk_size)              # (Ns, Np)
        if weights is not None:
            sw = weights.sqrt()
            return sw[:, None] * J, -(sw * r)
        return J, -r

    def _record_diagnostics(self, rank_ceiling):
        self.sigma_max, self.sigma_min, self.n_truncated = \
            _diagnostics(self.sigma, self.rank, rank_ceiling)


class AssembledSVDSolver(_SpectralSolver):
    # GPU-resident: torch.linalg.svd runs on CUDA (cuSOLVER), so no CPU round-trip. Avoids forming
    # J^T J / J J^T, so the spectrum is resolved without squaring the condition number.

    def solve(self, op, r, weights=None, chunk_size=None):
        J, rhs = self._weighted_J_rhs(op, r, weights, chunk_size)
        U, S, Vh = torch.linalg.svd(J, full_matrices=False)         # S descending
        inv, keep = _filtered_inverse(S * S, self.rcond, self.diag_shift, self.rtol_smooth)
        sol = Vh.transpose(-2, -1) @ ((S * inv) * (U.transpose(-2, -1) @ rhs))   # S*inv = sigma/(sigma^2+lambda)
        self.sigma = S
        self.rank = int(keep.sum())
        self._record_diagnostics(min(J.shape))
        return op.unflatten(sol)


class GramEighSolver(_SpectralSolver):
    # forms K = J Jᵀ (GPU-resident); squares condition number kappa(J)² vs AssembledSVDSolver

    def solve(self, op, r, weights=None, chunk_size=None):
        J, rhs = self._weighted_J_rhs(op, r, weights, chunk_size)
        K = J @ J.T
        evals, evecs = torch.linalg.eigh(K)                 # ascending
        evals = evals.clamp_min(0)
        inv, keep = _filtered_inverse(evals, self.rcond, self.diag_shift, self.rtol_smooth)
        x = evecs @ (inv * (evecs.T @ rhs))
        self.sigma = evals.sqrt().flip(0)                   # singular values of J, descending
        self.rank = min(int(keep.sum()), min(J.shape))      # K is Ns x Ns; cap at the rank ceiling
        self._record_diagnostics(min(J.shape))
        return op.unflatten(J.T @ x)


class NaiveEighSolver(_SpectralSolver):
    # forms S = JᵀJ (Np x Np, GPU-resident); original SR / NG direct inversion (Sorella 1998).
    # cheap when Np << Ns; squares kappa(J)² like GramEighSolver.

    def solve(self, op, r, weights=None, chunk_size=None):
        J, rhs = self._weighted_J_rhs(op, r, weights, chunk_size)
        S = J.T @ J                                         # (Np, Np)
        g = J.T @ rhs                                       # (Np,)
        evals, evecs = torch.linalg.eigh(S)                 # ascending
        evals = evals.clamp_min(0)
        inv, keep = _filtered_inverse(evals, self.rcond, self.diag_shift, self.rtol_smooth)
        x = evecs @ (inv * (evecs.T @ g))
        self.sigma = evals.sqrt().flip(0)                   # singular values of J, descending
        self.rank = min(int(keep.sum()), min(J.shape))      # S is Np x Np; cap at the rank ceiling
        self._record_diagnostics(min(J.shape))
        return op.unflatten(x)
