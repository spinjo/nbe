from __future__ import annotations

import torch


def robust_eigh(M):
    """torch.linalg.eigh(M) for symmetric PSD M, guarded against non-convergence: on failure, retry
    with escalating relative diagonal jitter (lifts every eigenvalue equally).

    Catches RuntimeError, not just LinAlgError: cuSOLVER convergence failures surface as a plain
    RuntimeError on some builds. A non-numerical RuntimeError (e.g. OOM) costs three doomed retries
    and is then re-raised.
    """
    try:
        return torch.linalg.eigh(M)
    except RuntimeError:
        floor = torch.finfo(M.dtype).tiny
        scale = max(float(M.diagonal().abs().mean()), floor)
        eye = torch.eye(M.shape[-1], dtype=M.dtype, device=M.device)
        for jitter in (1e-12, 1e-9, 1e-6):
            try:
                return torch.linalg.eigh(M + (jitter * scale) * eye)
            except RuntimeError:
                continue
        raise


def _diagnostics(sigma, rank, rank_ceiling, sigma_max=None):
    """(sigma_max, sigma_min, n_truncated) from a descending singular spectrum.

    n_truncated counts against rank_ceiling = min(Ns, Np), not sigma.numel() (the Gram spectrum
    carries the structural nullspace). `sigma_max` may be passed in when the caller already fetched
    it alongside its other scalars.
    """
    if sigma is None or not sigma.numel():
        return None, None, None
    sigma = sigma.detach()
    if sigma_max is None:
        sigma_max = float(sigma.max())
    sigma_min = float(sigma[rank - 1]) if rank > 0 else 0.0
    return sigma_max, sigma_min, int(rank_ceiling - rank)


def filtered_inverse(evals, rcond, diag_shift, max_rank=None):
    """Regularised inverse of an eigenvalue spectrum (evals >= 0), shared by all solvers.

    Applies in order: ``rcond`` hard-drops eval_i < rcond*eval_max, ``max_rank`` keeps only the
    largest max_rank survivors (the structural ceiling min(Ns, Np): the Gram / normal-equation
    spectra carry a nullspace beyond it), ``diag_shift`` adds relative Tikhonov damping
    lambda = diag_shift*eval_max. Returns ``(inv, keep)`` with inv_i = keep_i / (eval_i + lambda).
    """
    emax = evals.max().clamp_min(torch.finfo(evals.dtype).tiny)  # guard an all-zero spectrum (0/0)
    keep = evals > (rcond or 0.0) * emax  # rcond None -> no hard cutoff (rely on diag_shift)
    # applying the cap unconditionally is a no-op when keep.sum() <= max_rank (every kept eval is
    # strictly positive, so all of them rank above the zeroed-out drops), and it costs no sync
    if max_rank is not None and max_rank < evals.numel():
        top = torch.topk(torch.where(keep, evals, torch.zeros_like(evals)), max_rank).indices
        capped = torch.zeros_like(keep)
        capped[top] = True
        keep = keep & capped
    lam = (diag_shift or 0.0) * emax  # None/0 -> no damping
    inv = torch.where(keep, 1.0 / (evals + lam), torch.zeros_like(evals))
    return inv, keep


class SpectralSolver:
    """Linear map ``rhs (R^Ns) -> dtheta (R^Np)`` from the regularised pseudo-inverse of J.

    ``factorize`` caches the factor of the (weighted) J, ``apply_pinv`` applies the inverse (to a
    single rhs (Ns,) or a block of them (Ns, m)), and ``jvp`` multiplies by J. All regularization
    acts in eigenvalue (= sigma^2) space.

    ``sigma`` is the public singular spectrum (descending), but its length and fidelity are
    per-class: min(Ns,Np) exact (Assembled), k randomized (Truncated), Ns (Gram) or Np (Naive)
    including the structural nullspace's noise floor, None (Gradient). On the Gram / Naive routes
    the spectrum only resolves down to ~sqrt(eps)*sigma_max -- below that it is eigh's noise.

    rcond drops eigenvalues below rcond*eval_max (the nullspace guard); diag_shift is relative
    Tikhonov damping lambda = diag_shift*eval_max, None = off.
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
        self._evals = None  # RAW eigenvalue spectrum (= sigma^2), cached by factorize(); the
        # filter is applied in _filter, which is why refilter needs no refactorization
        self._J = None  # weighted Jacobian (Ns, Np), cached by factorize()
        self._rhs = None  # weighted residual rhs = -(sw*r)
        self._op = None

    def _weighted_J_rhs(self, op, r, weights, chunk_size):
        """Assemble J (Ns, Np) and rhs = -r, sqrt(weight)-scaled when weights are given."""
        J = op.assemble(chunk_size=chunk_size)  # (Ns, Np)
        if weights is None:
            return J, -r
        sw = weights.sqrt()
        return sw[:, None] * J, -sw * r

    def _record_diagnostics(self, rank_ceiling, sigma_max=None):
        self.sigma_max, self.sigma_min, self.n_truncated = _diagnostics(
            self.sigma, self.rank, rank_ceiling, sigma_max=sigma_max
        )

    @property
    def rhs(self):
        return self._rhs

    def diagnostics(self):
        """Spectral diagnostics from the last factorize(); all None before the first call.

        ``rank`` is the hard-cut survivor count (identically min(Ns,Np) at rcond=None, whatever the
        damping); ``dof`` = sum eval/(eval+lambda) over kept directions tracks diag_shift too.
        """
        return {
            "sigma_min": self.sigma_min,
            "rank": self.rank,
            "dof": self.dof,
            "n_truncated": self.n_truncated,
            "sigma_max": self.sigma_max,
        }

    def refilter(self, diag_shift):
        """Re-damp the cached factorization at a new diag_shift, O(n) on the stored spectrum -- no
        re-factorization (Levenberg-Marquardt escalation). Spectral subclasses override."""
        raise NotImplementedError(f"{type(self).__name__} has no spectrum to refilter")

    def _filter(self, rank_ceiling):
        """Filter the cached spectrum and record rank / dof / sigma diagnostics; returns inv."""
        inv, keep = filtered_inverse(
            self._evals, self.rcond, self.diag_shift, max_rank=rank_ceiling
        )
        # one fetch for rank + dof + sigma_max; dof = tr(F (F+lambda)^-1) over the kept directions
        has_sigma = self.sigma is not None and self.sigma.numel()
        stacked = [keep.sum().to(self._evals.dtype), (self._evals * inv).sum()]
        if has_sigma:
            stacked.append(self.sigma.detach().max())
        fetched = torch.stack(stacked).tolist()
        self.rank = int(fetched[0])
        self.dof = fetched[1]
        self._record_diagnostics(rank_ceiling, sigma_max=fetched[2] if has_sigma else None)
        return inv

    def _refilter_spectrum(self, diag_shift):
        """Shared refilter body: new inverse filter of the cached spectrum + refreshed diagnostics."""
        self.diag_shift = diag_shift
        if self._J is None:
            raise RuntimeError("refilter() needs a cached factorization; release() dropped it")
        return self._filter(min(self._J.shape))

    def release(self):
        """Drop the cached factorization (J, spectrum, rhs, operator); scalar diagnostics survive.
        Callers that are done stepping call this so the device memory is not pinned until the next
        factorize()."""
        self._J = self._rhs = self._op = self._evals = None
        for name in ("_U", "_V", "_S_inv", "_evecs", "_inv"):
            if hasattr(self, name):
                setattr(self, name, None)

    def jvp(self, delta_flat):
        """J @ delta_flat (R^Ns); the metric norm (norm_constraint step control), without forming S."""
        return self._J @ delta_flat

    def vjp(self, vec):
        """J^T @ vec (R^Np); the transpose companion to jvp (moment gradients, see natgrad.moments)."""
        return self._J.T @ vec

    def unflatten(self, flat):
        return self._op.unflatten(flat)

    @staticmethod
    def _bcast(inv, rhs):
        """Broadcast the 1-D spectral filter over a single rhs (Ns,) or a block of them (Ns, m)."""
        return inv.unsqueeze(-1) if rhs.ndim > 1 else inv

    def solve(self, op, r, weights=None, chunk_size=None):
        """One-shot factorize + apply_pinv -> dtheta (theta pytree). Convenience for callers that
        need neither the live factorization (jvp/refilter/bind) nor its diagnostics; the production
        paths call factorize/apply_pinv themselves."""
        self.factorize(op, r, weights=weights, chunk_size=chunk_size)
        return self.unflatten(self.apply_pinv(self._rhs))


class _SVDSolver(SpectralSolver):
    """Shared tail of the two SVD solvers: subclasses supply only the decomposition."""

    def _factorize_from_svd(self, J, rhs, op, U, S, V):
        # V is the RIGHT factor with J ~ U diag(S) V^T (Vh transposed for a full SVD)
        self._evals = S * S
        self._J, self._rhs, self._op = J, rhs, op
        self._U, self._V = U, V
        self.sigma = S
        self._S_inv = S * self._filter(min(J.shape))  # S*inv = sigma/(sigma^2+lambda)

    def refilter(self, diag_shift):
        self._S_inv = self.sigma * self._refilter_spectrum(diag_shift)

    def apply_pinv(self, rhs):
        return self._V @ (self._bcast(self._S_inv, rhs) * (self._U.transpose(-2, -1) @ rhs))


class AssembledSVDSolver(_SVDSolver):
    """Pseudo-inverse from a full SVD of J (GPU cuSOLVER).

    Avoids forming J^T J / J J^T, so the spectrum is resolved without squaring the condition number.
    """

    def factorize(self, op, r, weights=None, chunk_size=None):
        J, rhs = self._weighted_J_rhs(op, r, weights, chunk_size)
        U, S, Vh = torch.linalg.svd(J, full_matrices=False)  # S descending
        self._factorize_from_svd(J, rhs, op, U, S, Vh.transpose(-2, -1))


class TruncatedSVDSolver(_SVDSolver):
    """Pseudo-inverse from a top-k randomized SVD of J (``torch.svd_lowrank``, Halko).

    Factorization is O(Ns*Np*k) vs the thin SVD's O(Ns*Np*min(Ns,Np)). ``k`` must cover the
    effective rank above rcond, else truncation changes the update.
    """

    def __init__(self, rcond=1e-12, diag_shift=None, k=None, power_iterations=2):
        super().__init__(rcond=rcond, diag_shift=diag_shift)
        self.k = k  # top-k rank cap; None = full rank
        self.power_iterations = power_iterations

    def factorize(self, op, r, weights=None, chunk_size=None):
        J, rhs = self._weighted_J_rhs(op, r, weights, chunk_size)
        k_eff = min(self.k or min(J.shape), min(J.shape))
        q = min(k_eff + 5, min(J.shape))  # +5 oversampling for accuracy
        U, S, V = torch.svd_lowrank(
            J, q=q, niter=self.power_iterations
        )  # J ~ U diag(S) V^T, descending
        # keep the top k_eff only: the oversampling block exists to converge those, and is itself
        # the least converged part of the range finder
        self._factorize_from_svd(J, rhs, op, U[:, :k_eff], S[:k_eff], V[:, :k_eff])


class GramEighSolver(SpectralSolver):
    """Pseudo-inverse via eigh of the Gram kernel K = J J^T (GPU-resident).

    The effective condition number becomes kappa(J)^2 vs AssembledSVDSolver.
    """

    def factorize(self, op, r, weights=None, chunk_size=None):
        J, rhs = self._weighted_J_rhs(op, r, weights, chunk_size)
        K = J @ J.T
        evals, evecs = robust_eigh(K)  # ascending
        self._evals = evals.clamp_min(0)
        self._J, self._rhs, self._op = J, rhs, op
        self._evecs = evecs
        self.sigma = self._evals.sqrt().flip(0)  # singular values of J, descending
        self._inv = self._filter(min(J.shape))  # K is Ns x Ns; cap at the rank ceiling

    def refilter(self, diag_shift):
        self._inv = self._refilter_spectrum(diag_shift)

    def apply_pinv(self, rhs):
        x = self._evecs @ (self._bcast(self._inv, rhs) * (self._evecs.T @ rhs))  # K^+ rhs (samples)
        return self._J.T @ x  # J^T K^+ rhs (param-space)


class GradientSolver(SpectralSolver):
    """Plain (weighted) gradient direction dtheta = J^T rhs = -J^T(w r): no inverse, no regularizer.

    Conditioning-free fallback; has no natural step scale, so run as fixed-lr SGD (step_control=none;
    see training=natgrad_gradient). rcond/diag_shift are accepted (uniform ctor) but unused, and `k`
    is not a kwarg here at all (only TruncatedSVDSolver takes it); diagnostics are None.
    """

    def factorize(self, op, r, weights=None, chunk_size=None):
        J, rhs = self._weighted_J_rhs(op, r, weights, chunk_size)
        self._J, self._rhs, self._op = J, rhs, op
        self._evals = None
        self.sigma, self.rank, self.dof = None, None, None  # no spectrum -> None diagnostics
        self._record_diagnostics(min(J.shape))

    def apply_pinv(self, rhs):
        return self._J.T @ rhs


class NaiveEighSolver(SpectralSolver):
    """Pseudo-inverse via eigh of S = J^T J (Np x Np, GPU-resident); the original SR/NG inversion (Sorella 1998).

    Cheap when Np << Ns; the effective condition number becomes kappa(J)^2 like GramEighSolver.
    """

    def factorize(self, op, r, weights=None, chunk_size=None):
        J, rhs = self._weighted_J_rhs(op, r, weights, chunk_size)
        S = J.T @ J  # (Np, Np)
        evals, evecs = robust_eigh(S)  # ascending
        self._evals = evals.clamp_min(0)
        self._J, self._rhs, self._op = J, rhs, op
        self._evecs = evecs
        self.sigma = self._evals.sqrt().flip(0)  # singular values of J, descending
        self._inv = self._filter(min(J.shape))  # S is Np x Np; cap at the rank ceiling

    def refilter(self, diag_shift):
        self._inv = self._refilter_spectrum(diag_shift)

    def apply_pinv(self, rhs):
        g = self._J.T @ rhs  # (Np,) or (Np, m)
        return self._evecs @ (self._bcast(self._inv, g) * (self._evecs.T @ g))
