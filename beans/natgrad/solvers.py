from __future__ import annotations

import torch


def _robust_eigh(M):
    """torch.linalg.eigh(M) for a symmetric PSD M, guarded against LAPACK non-convergence on a
    near-degenerate spectrum. On failure, retry with an escalating relative diagonal jitter: it lifts
    every eigenvalue equally, nudging only the tiny/degenerate tail eigh chokes on (which the rcond
    filter discards anyway) and leaving the well-determined directions untouched. Rarely fires."""
    try:
        return torch.linalg.eigh(M)
    except torch.linalg.LinAlgError:
        scale = max(float(M.diagonal().abs().mean()), 1e-300) if M.numel() else 1.0
        eye = torch.eye(M.shape[-1], dtype=M.dtype, device=M.device)
        for jitter in (1e-12, 1e-9, 1e-6):
            try:
                return torch.linalg.eigh(M + (jitter * scale) * eye)
            except torch.linalg.LinAlgError:
                continue
        raise


def _diagnostics(sigma, rank, rank_ceiling):
    """(sigma_max, sigma_min, n_truncated) from a descending singular spectrum.

    n_truncated counts against rank_ceiling = min(Ns, Np), not sigma.numel() (the Gram spectrum
    carries the structural nullspace).
    """
    if sigma is None or not sigma.numel():
        return None, None, None
    sigma = sigma.detach()
    sigma_max = float(sigma.max())
    sigma_min = float(sigma[rank - 1]) if rank > 0 else 0.0
    return sigma_max, sigma_min, int(rank_ceiling - rank)


def _smooth_factor(x, rtol_smooth):
    """NetKet pinv_smooth sixth-power soft filter, ``1 / (1 + (rtol_smooth / x)**6)``.

    ``x`` is the eigenvalue spectrum normalised to its max -- ``(sigma / sigma_max)**2`` -- so it is
    consistent across all solvers (the SVD route squares its singular values first). ``x=0`` gives 0,
    matching the hard mask.
    """
    return 1.0 / (1.0 + (rtol_smooth / x) ** 6)


def _filtered_inverse(evals, rcond, diag_shift, rtol_smooth):
    """Regularised inverse of an eigenvalue spectrum (evals >= 0), shared by all solvers.

    Applies, in order: ``rcond`` hard-drops eval_i < rcond*eval_max (nullspace / zero-spectrum
    guard), ``diag_shift`` adds relative Tikhonov damping lambda = diag_shift*eval_max, and
    ``rtol_smooth`` applies the soft filter on top. Returns ``(inv, keep)`` with
    inv_i = keep_i / (eval_i + lambda) * smooth_i.
    """
    emax = evals.max().clamp_min(torch.finfo(evals.dtype).tiny)  # guard an all-zero spectrum (0/0)
    keep = evals > (rcond or 0.0) * emax  # rcond None -> no hard cutoff (rely on diag_shift)
    lam = (diag_shift or 0.0) * emax  # None/0 -> no damping
    inv = torch.where(keep, 1.0 / (evals + lam), torch.zeros_like(evals))
    if rtol_smooth is not None:
        inv = inv * _smooth_factor(evals / emax, rtol_smooth)
    return inv, keep


class _SpectralSolver:
    """Linear map ``rhs (R^Ns) -> dtheta (R^Np)`` from the regularised pseudo-inverse of J.

    ``factorize`` caches the factor of the (weighted) J, ``apply_pinv`` applies the inverse, and
    ``jvp`` multiplies by J. All regularization acts in eigenvalue (= sigma^2) space.

    Parameters
    ----------
    rcond : float, optional
        Drop eigenvalues below rcond*eval_max (nullspace / zero-spectrum guard).
    rtol_smooth : float, optional
        Soft NetKet-style filter on the inverse spectrum; None = hard rcond cutoff only.
    diag_shift : float, optional
        Relative Tikhonov damping lambda = diag_shift*eval_max; None = off.
    eps1 : float, optional
        Scale-invariant shift S += diag(eps1*diag(S)) (NaiveEighSolver / param space only).
    k : int, optional
        Top-k rank cap (TruncatedSVDSolver only); None = full rank.
    power_iterations : int, optional
        Randomized-SVD power iterations (TruncatedSVDSolver only).
    """

    def __init__(
        self, rcond=1e-12, rtol_smooth=None, diag_shift=None, eps1=0.0, k=None, power_iterations=2
    ):
        self.rcond = rcond
        self.rtol_smooth = rtol_smooth
        self.diag_shift = diag_shift
        self.eps1 = eps1 or 0.0
        self.k = k
        self.power_iterations = power_iterations
        self.sigma = None
        self.rank = None
        self.sigma_max = None
        self.sigma_min = None
        self.n_truncated = None
        self._J = None  # weighted Jacobian (Ns, Np), cached by factorize()
        self._rhs = None  # weighted residual rhs = -(sw*r)
        self._op = None

    def _weighted_J_rhs(self, op, r, weights, chunk_size, deflate=None, w_grad=None):
        """Assemble J (Ns, Np) and rhs = -r, both sqrt(weight)-scaled when weights are given.

        deflate (Ns,) or (Ns, k): rank-k Schur deflation of the W-metric directions (columns) out of
        rhs AND every column of J, so the returned system solves on their orthogonal complement -- the
        factored-out coordinates are removed from the shape GN and resolved separately by the exact 1-D
        solves. In whitened space this is the exact reduction of the joint min ||[U|J_s] d - r||^2_W to
        min ||P(J_s d_s - r)||^2_W.

        w_grad (Ns,), optional: a SEPARATE residual (gradient) weighting so the solve realizes
        (J^T diag(weights) J) d = J^T diag(w_grad) r -- the metric is whitened by `weights` while the
        RHS uses `w_grad`. Whitened, rhs = -(w_grad / sqrt(weights)) * r. Default (w_grad is weights)
        recovers rhs = -(sqrt(weights) * r) exactly. Used by the cap-metric weighting (metric=capped,
        gradient=pure Fisher), which keeps the pure-Fisher fixed point while conditioning the metric."""
        J = op.assemble(chunk_size=chunk_size)  # (Ns, Np)
        if weights is not None:
            sw = weights.sqrt()
            wg = weights if w_grad is None else w_grad
            J, rhs = sw[:, None] * J, -(wg / sw) * r
            U = sw[:, None] * deflate if deflate is not None else None
        else:
            J, rhs, U = J, -r, deflate
        if U is not None:  # project span(U) out of rhs and each column of J (whitened Euclidean)
            if U.ndim == 1:
                U = U.unsqueeze(-1)
            # pinv of the small (k x k) Gram is rank-safe: collinear/degenerate deflate directions
            # collapse cleanly (a zero column projects nothing; a near-collinear pair keeps its span)
            Ut = U.transpose(-2, -1)
            Ginv = torch.linalg.pinv(Ut @ U)
            rhs = rhs - U @ (Ginv @ (Ut @ rhs))
            J = J - U @ (Ginv @ (Ut @ J))
        return J, rhs

    def _record_diagnostics(self, rank_ceiling):
        self.sigma_max, self.sigma_min, self.n_truncated = _diagnostics(
            self.sigma, self.rank, rank_ceiling
        )

    @property
    def rhs(self):
        return self._rhs

    def diagnostics(self):
        """Spectral diagnostics from the last factorize(); all None before the first call."""
        return {
            "sigma_min": self.sigma_min,
            "rank": self.rank,
            "n_truncated": self.n_truncated,
            "sigma_max": self.sigma_max,
        }

    def jvp(self, delta_flat):
        """J @ delta_flat (R^Ns); the metric norm (norm_constraint step control), without forming S."""
        return self._J @ delta_flat

    def unflatten(self, flat):
        return self._op.unflatten(flat)

    def solve(self, op, r, weights=None, chunk_size=None, w_grad=None):
        """Factorize and return the regularised step dtheta (theta pytree)."""
        self.factorize(op, r, weights=weights, chunk_size=chunk_size, w_grad=w_grad)
        return self.unflatten(self.apply_pinv(self._rhs))


class AssembledSVDSolver(_SpectralSolver):
    """Pseudo-inverse from a full SVD of J (GPU cuSOLVER).

    Avoids forming J^T J / J J^T, so the spectrum is resolved without squaring the condition number.
    """

    def factorize(self, op, r, weights=None, chunk_size=None, deflate=None, w_grad=None):
        J, rhs = self._weighted_J_rhs(op, r, weights, chunk_size, deflate, w_grad)
        U, S, Vh = torch.linalg.svd(J, full_matrices=False)  # S descending
        inv, keep = _filtered_inverse(S * S, self.rcond, self.diag_shift, self.rtol_smooth)
        self._J, self._rhs, self._op = J, rhs, op
        self._U, self._Vh, self._S_inv = U, Vh, S * inv  # S*inv = sigma/(sigma^2+lambda)
        self.sigma = S
        self.rank = int(keep.sum())
        self._record_diagnostics(min(J.shape))

    def apply_pinv(self, rhs):
        return self._Vh.transpose(-2, -1) @ (self._S_inv * (self._U.transpose(-2, -1) @ rhs))


class TruncatedSVDSolver(_SpectralSolver):
    """Pseudo-inverse from a top-k randomized SVD of J (``torch.svd_lowrank``, Halko).

    Factorization is O(Ns*Np*k) vs the full SVD's O(Ns^2*Np). ``k`` must cover the effective rank
    above rcond, else truncation changes the update.
    """

    def factorize(self, op, r, weights=None, chunk_size=None, deflate=None, w_grad=None):
        J, rhs = self._weighted_J_rhs(op, r, weights, chunk_size, deflate, w_grad)
        q = min((self.k or min(J.shape)) + 5, min(J.shape))  # +5 oversampling for accuracy
        U, S, V = torch.svd_lowrank(
            J, q=q, niter=self.power_iterations
        )  # J ~ U diag(S) V^T, descending
        inv, keep = _filtered_inverse(S * S, self.rcond, self.diag_shift, self.rtol_smooth)
        self._J, self._rhs, self._op = J, rhs, op
        self._U, self._V, self._S_inv = U, V, S * inv  # S*inv = sigma/(sigma^2+lambda)
        self.sigma = S
        self.rank = int(keep.sum())
        self._record_diagnostics(min(J.shape))

    def apply_pinv(self, rhs):
        return self._V @ (self._S_inv * (self._U.transpose(-2, -1) @ rhs))


class GramEighSolver(_SpectralSolver):
    """Pseudo-inverse via eigh of the Gram kernel K = J J^T (GPU-resident).

    Squares the condition number kappa(J)^2 vs AssembledSVDSolver.
    """

    def factorize(self, op, r, weights=None, chunk_size=None, deflate=None, w_grad=None):
        J, rhs = self._weighted_J_rhs(op, r, weights, chunk_size, deflate, w_grad)
        K = J @ J.T
        evals, evecs = _robust_eigh(K)  # ascending
        evals = evals.clamp_min(0)
        inv, keep = _filtered_inverse(evals, self.rcond, self.diag_shift, self.rtol_smooth)
        self._J, self._rhs, self._op = J, rhs, op
        self._evecs, self._inv = evecs, inv
        self.sigma = evals.sqrt().flip(0)  # singular values of J, descending
        self.rank = min(int(keep.sum()), min(J.shape))  # K is Ns x Ns; cap at the rank ceiling
        self._record_diagnostics(min(J.shape))

    def apply_pinv(self, rhs):
        x = self._evecs @ (self._inv * (self._evecs.T @ rhs))  # T^+ rhs (sample-space)
        return self._J.T @ x  # J^T T^+ rhs (param-space)


class NaiveEighSolver(_SpectralSolver):
    """Pseudo-inverse via eigh of S = J^T J (Np x Np, GPU-resident); the original SR/NG inversion (Sorella 1998).

    Cheap when Np << Ns; squares kappa(J)^2 like GramEighSolver.
    """

    def factorize(self, op, r, weights=None, chunk_size=None, deflate=None, w_grad=None):
        J, rhs = self._weighted_J_rhs(op, r, weights, chunk_size, deflate, w_grad)
        S = J.T @ J  # (Np, Np)
        if self.eps1:  # scale-invariant shift S + diag(eps1*diag(S)), on top of diag_shift
            S = S + torch.diag(self.eps1 * S.diagonal())
        evals, evecs = _robust_eigh(S)  # ascending
        evals = evals.clamp_min(0)
        inv, keep = _filtered_inverse(evals, self.rcond, self.diag_shift, self.rtol_smooth)
        self._J, self._rhs, self._op = J, rhs, op
        self._evecs, self._inv = evecs, inv
        self.sigma = evals.sqrt().flip(0)  # singular values of J, descending
        self.rank = min(int(keep.sum()), min(J.shape))  # S is Np x Np; cap at the rank ceiling
        self._record_diagnostics(min(J.shape))

    def apply_pinv(self, rhs):
        g = self._J.T @ rhs  # (Np,)
        return self._evecs @ (self._inv * (self._evecs.T @ g))
