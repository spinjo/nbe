from __future__ import annotations

import torch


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

    def _weighted_J_rhs(self, op, r, weights, chunk_size):
        """Assemble J (Ns, Np) and rhs = -r, both sqrt(weight)-scaled when weights are given."""
        J = op.assemble(chunk_size=chunk_size)  # (Ns, Np)
        if weights is not None:
            sw = weights.sqrt()
            return sw[:, None] * J, -(sw * r)
        return J, -r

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
        """J @ delta_flat (R^Ns); the metric norm and SPRING's J @ phi, without forming S."""
        return self._J @ delta_flat

    def kernel_eigh(self):
        """Eigendecomposition of T = J J^T (Ns x Ns), eigenvalues descending; returns (s2, U cols).

        Solver-agnostic (reuses the cached weighted J); prefer spectrum_and_vectors(), which works in
        each solver's native (smaller) space instead.
        """
        evals, evecs = torch.linalg.eigh(self._J @ self._J.T)  # ascending
        return evals.clamp_min(0).flip(0), evecs.flip(1)

    def spectrum_and_vectors(self):
        """(s2 desc, U cols) of this solver's Gram in its NATIVE space (Np or Ns). Call after
        factorize(): overrides reuse the cached factor (no extra eigh). Base fallback = kernel_eigh()."""
        return self.kernel_eigh()

    def unflatten(self, flat):
        return self._op.unflatten(flat)

    def solve(self, op, r, weights=None, chunk_size=None):
        """Factorize and return the regularised step dtheta (theta pytree)."""
        self.factorize(op, r, weights=weights, chunk_size=chunk_size)
        return self.unflatten(self.apply_pinv(self._rhs))


class AssembledSVDSolver(_SpectralSolver):
    """Pseudo-inverse from a full SVD of J (GPU cuSOLVER).

    Avoids forming J^T J / J J^T, so the spectrum is resolved without squaring the condition number.
    """

    def factorize(self, op, r, weights=None, chunk_size=None):
        J, rhs = self._weighted_J_rhs(op, r, weights, chunk_size)
        U, S, Vh = torch.linalg.svd(J, full_matrices=False)  # S descending
        inv, keep = _filtered_inverse(S * S, self.rcond, self.diag_shift, self.rtol_smooth)
        self._J, self._rhs, self._op = J, rhs, op
        self._U, self._Vh, self._S_inv = U, Vh, S * inv  # S*inv = sigma/(sigma^2+lambda)
        self.sigma = S
        self.rank = int(keep.sum())
        self._record_diagnostics(min(J.shape))

    def apply_pinv(self, rhs):
        return self._Vh.transpose(-2, -1) @ (self._S_inv * (self._U.transpose(-2, -1) @ rhs))

    def spectrum_and_vectors(self):
        # native = param space (right singular vectors); sigma descending, Vh is (r, Np)
        return self.sigma**2, self._Vh.transpose(-2, -1)


class TruncatedSVDSolver(_SpectralSolver):
    """Pseudo-inverse from a top-k randomized SVD of J (``torch.svd_lowrank``, Halko).

    Factorization is O(Ns*Np*k) vs the full SVD's O(Ns^2*Np). ``k`` must cover the effective rank
    above rcond, else truncation changes the update.
    """

    def factorize(self, op, r, weights=None, chunk_size=None):
        J, rhs = self._weighted_J_rhs(op, r, weights, chunk_size)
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

    def spectrum_and_vectors(self):
        # native = param space, top-k right singular vectors; _V is (Np, q) descending
        return self.sigma**2, self._V


class GramEighSolver(_SpectralSolver):
    """Pseudo-inverse via eigh of the Gram kernel K = J J^T (GPU-resident).

    Squares the condition number kappa(J)^2 vs AssembledSVDSolver.
    """

    def factorize(self, op, r, weights=None, chunk_size=None):
        J, rhs = self._weighted_J_rhs(op, r, weights, chunk_size)
        K = J @ J.T
        evals, evecs = torch.linalg.eigh(K)  # ascending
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

    def spectrum_and_vectors(self):
        # native = Ns (kernel) space; _evecs is (Ns, Ns) ascending -> flip columns to descending
        return self.sigma**2, self._evecs.flip(1)


class NaiveEighSolver(_SpectralSolver):
    """Pseudo-inverse via eigh of S = J^T J (Np x Np, GPU-resident); the original SR/NG inversion (Sorella 1998).

    Cheap when Np << Ns; squares kappa(J)^2 like GramEighSolver.
    """

    def factorize(self, op, r, weights=None, chunk_size=None):
        J, rhs = self._weighted_J_rhs(op, r, weights, chunk_size)
        S = J.T @ J  # (Np, Np)
        if self.eps1:  # scale-invariant shift S + diag(eps1*diag(S)), on top of diag_shift
            S = S + torch.diag(self.eps1 * S.diagonal())
        evals, evecs = torch.linalg.eigh(S)  # ascending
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

    def spectrum_and_vectors(self):
        # native = Np (param) space; _evecs is (Np, Np) ascending -> flip columns to descending
        return self.sigma**2, self._evecs.flip(1)
