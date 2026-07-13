"""Online training of a CollisionTerm's MadNIS flow: gd (Adam) or natgrad,
variance or forward-KL loss, mirroring the distribution-function NaturalGradientOptimizer's Fisher/
Gauss-Newton logic. The flow is overparametrized (Np ~ 10^4) where the DF direct-params are
underparametrized (~30), so it gets its own gram+diag_shift solver regime, never the DF's naive
solver -- see beans/natgrad/solvers.py and the mlp-head conditioning finding it reuses verbatim.
"""

from __future__ import annotations

import math

import torch

from .solvers import AssembledSVDSolver, GramEighSolver, NaiveEighSolver, TruncatedSVDSolver

_SOLVER_CLASSES = {
    "gram": GramEighSolver,
    "assembled": AssembledSVDSolver,
    "naive": NaiveEighSolver,
    "truncated": TruncatedSVDSolver,
}


class FlowScoreJacobian:
    """Per-sample parameter score S[i,:] = d/dtheta log g_theta(v_i) for a CollisionTerm's inverse
    flow, via the direct-runtime-VJP primitive: one ``term._flow_inv.runtime.call_with_grad``, then
    one raw ``call_backward`` per training row with a row-isolated cotangent. This bypasses
    ``AutogradWrapper``'s per-call overhead entirely -- no ``retain_graph``, no read-then-zero
    ``.grad`` (``call_backward`` returns values, it does not mutate ``.grad``).

    Duck-types the ``assemble``/``unflatten`` surface ``GramEighSolver`` (and friends) already
    consume for the distribution-function fit -- no solver changes needed.
    """

    def __init__(self, term, v):
        # term: CollisionTerm (owns _flow_inv, particles, idxs_in); v: (n_train, D) flow-space points
        self.term = term
        self.v = v.detach()
        gp = term._flow_inv.global_params
        self._names = list(gp.keys())
        self._shapes = [gp[n].shape for n in self._names]
        self._numel = [s.numel() for s in self._shapes]

    def _postprocess(self, u, det_inv):
        # exactly CollisionTerm.get_madnis_score's non-flow tail, applied to (u, det_inv) as LEAVES
        i1, *i_rest = self.term.idxs_in
        log_q = det_inv.log()
        for j, idx in enumerate(i_rest):
            y_base, ld_from = self.term.particles[idx].map_from_unit(u[..., 3 * j])
            log_q = log_q + self.term.particles[idx].get_log_prob(y_base) + ld_from
        return log_q

    @torch.no_grad()
    def values(self):
        """Score at the LIVE theta, no grad -- cheap re-evaluation for the natgrad line search."""
        return self.term.get_madnis_score(self.v)

    def assemble(self, chunk_size=None):
        """S (n_train, Np); chunk_size is accepted for the solver's call signature but unused here --
        the loop axis is training ROWS (params are shared across them, so no direction can be folded
        across rows the way FunctionModule.jacobian() folds output directions across a
        batch); each row's contribution can only be isolated with a cotangent of zero elsewhere.
        """
        runtime = self.term._flow_inv.runtime
        with torch.enable_grad():  # robust to an ambient no_grad caller
            outs, local_grads, eval_grad = runtime.call_with_grad([self.v], [False])
            saved = [None if g is None else torch.from_dlpack(g) for g in local_grads]
            u, det_inv = torch.from_dlpack(outs[0]), torch.from_dlpack(outs[1])
            u_d = u.detach().requires_grad_(True)
            det_inv_d = det_inv.detach().requires_grad_(True)
            log_g = self._postprocess(u_d, det_inv_d)
            # elementwise postprocessing (no cross-row mixing) -> sum-then-grad gives the exact
            # PER-ROW local cotangent in one cheap plain-torch call
            du, ddet = torch.autograd.grad(log_g.sum(), [u_d, det_inv_d])
        n_train, Np = self.v.shape[0], sum(self._numel)
        S = du.new_zeros(n_train, Np)
        cot_u, cot_det = torch.zeros_like(du), torch.zeros_like(ddet)
        for i in range(n_train):
            cot_u[i], cot_det[i] = du[i], ddet[i]
            _, global_grads = runtime.call_backward([cot_u, cot_det], saved, eval_grad)
            gmap = {name.replace(".", ":"): grad for name, grad in global_grads}
            off = 0
            for n, ne in zip(self._names, self._numel, strict=True):
                g = gmap.get(n)
                if g is not None:
                    S[i, off : off + ne] = torch.from_dlpack(g).reshape(-1)
                off += ne
            cot_u[i], cot_det[i] = 0, 0  # reset for the next row
        self.log_g = (
            log_g.detach()
        )  # read by FlowTrainer.step to avoid a redundant flow-inverse eval
        return S

    def unflatten(self, flat):
        """flat (Np,) -> dict matching term._flow_inv.global_params' keys/shapes (the update to apply)."""
        out, off = {}, 0
        for n, sh, ne in zip(self._names, self._shapes, self._numel, strict=True):
            out[n] = flat[off : off + ne].reshape(sh)
            off += ne
        return out


class FlowTrainer:
    """Per-CollisionTerm MadNIS flow trainer: mode 'gd' (Adam) or 'natgrad', loss 'variance' or 'kl'.

    natgrad reduces both losses to the SAME weighted score regression the distribution-function fit
    uses: delta = F^-1 E[c*s] = argmin sum_i (s_i^T delta - c_i)^2, c = |w_hat| (kl) or w_hat^2
    (variance), solved via the configured solver's factorize/apply_pinv.
    """

    def __init__(self, term, loss, training_cfg):
        if loss not in ("variance", "kl"):
            raise ValueError(f"madnis loss must be variance|kl, got {loss!r}")
        self.term = term
        self.loss_name = loss
        self.mode = training_cfg.get("mode")
        if self.mode not in ("gd", "natgrad"):
            raise ValueError(f"madnis training.mode must be gd|natgrad, got {self.mode!r}")
        self.train_samples = training_cfg.get("train_samples", 512)
        self.lr = training_cfg.get("lr", 1e-3 if self.mode == "gd" else 1.0)
        if self.mode == "gd" and self.lr > 0.1:
            raise ValueError(
                f"madnis training.lr={self.lr} looks like a natgrad-scale value for mode='gd' "
                "(Adam); pass an explicit small lr, e.g. ~1e-3"
            )
        if self.mode == "gd":
            self.optimizer = torch.optim.Adam(term._flow_inv.parameters(), lr=self.lr)
        else:
            solver_cfg = training_cfg.get("solver", {})
            solver_cls = _SOLVER_CLASSES[solver_cfg.get("name", "gram")]
            self.solver = solver_cls(
                rcond=solver_cfg.get("rcond"),
                diag_shift=solver_cfg.get("diag_shift"),
            )
            self.line_search = training_cfg.get("line_search", True)
            self.max_backtracks = training_cfg.get("max_backtracks", 30)

    def _loss(self, log_g, c, log_q_bar):
        if self.loss_name == "kl":
            return -(c * log_g).mean()
        return (c * (log_q_bar - log_g).exp()).mean()  # variance

    @torch.no_grad()
    def _line_search(self, op, delta, c, log_q_bar, pre):
        gp = self.term._flow_inv.global_params
        names = list(delta.keys())
        snap = {n: gp[n].detach().clone() for n in names}
        scale = self.lr
        for _ in range(self.max_backtracks):
            for n in names:
                gp[n].data.copy_(snap[n]).add_(delta[n], alpha=scale)
            post = float(self._loss(op.values(), c, log_q_bar))
            if math.isfinite(post) and post <= pre:
                return scale
            scale *= 0.5
        for n in names:  # no acceptable step: restore theta
            gp[n].data.copy_(snap[n])
        return 0.0

    def step(self, stash):
        """stash = (v, log_q_bar, hat_w) from CollisionTerm._train_stash (row-normalized already).
        Returns a diagnostics dict, or None if the batch is degenerate (skipped)."""
        v, log_q_bar, hat_w = stash
        if not torch.isfinite(hat_w).all() or float(hat_w.abs().mean()) < 1e-300:
            return None
        c = hat_w.abs() if self.loss_name == "kl" else hat_w.square()

        # v mixes rows across the outer batch (Ns) and inner MC (N) axes, so the i_rest particles'
        # per-outer prepared state (mass, generator params) must be narrowed to broadcast against it.
        with self.term.narrowed_i_rest_particles():
            if self.mode == "gd":
                with torch.enable_grad():
                    log_g = self.term.get_madnis_score(v)
                    loss = self._loss(log_g, c, log_q_bar)
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()
                return {
                    "loss_pre": float(loss.detach()),
                    "loss_post": None,
                    "step_scale": self.lr,
                    "sigma_min": None,
                    "sigma_max": None,
                    "rank": None,
                    "n_truncated": None,
                }

            op = FlowScoreJacobian(self.term, v)
            c_centered = (
                c - c.mean()
            )  # E_g[s]=0 -> no-op in expectation; kept for variance reduction
            # factorize() calls op.assemble(), which computes log_g at the live theta as a side effect
            # (op.log_g) -- reuse it instead of a second, redundant flow-inverse eval via op.values().
            self.solver.factorize(op, -c_centered, weights=None)
            pre = float(self._loss(op.log_g, c, log_q_bar))
            delta_flat = self.solver.apply_pinv(self.solver.rhs)
            delta = op.unflatten(delta_flat)

            if self.line_search:
                step_scale = self._line_search(op, delta, c, log_q_bar, pre)
            else:
                gp = self.term._flow_inv.global_params
                with torch.no_grad():
                    for n in delta:
                        gp[n].data.add_(delta[n], alpha=self.lr)
                step_scale = self.lr
            post = float(self._loss(op.values(), c, log_q_bar))
        diag = dict(self.solver.diagnostics())
        diag.update(loss_pre=pre, loss_post=post, step_scale=step_scale)
        return diag
