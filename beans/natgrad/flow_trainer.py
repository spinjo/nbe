"""Online training of a CollisionTerm's MadNIS flow: gd (Adam) or natgrad, variance or forward-KL
loss, mirroring NaturalGradientOptimizer's Fisher/Gauss-Newton logic. The flow is overparametrized
(Np ~ 10^4) vs. the DF's direct-params (~30), so it uses its own gram+diag_shift solver regime
(see beans/natgrad/solvers.py), never the DF's naive solver.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .solvers import (
    AssembledSVDSolver,
    GradientSolver,
    GramEighSolver,
    TruncatedSVDSolver,
)

_TINY = torch.finfo(torch.float64).tiny  # denominator / degeneracy floor for the scalar meters

# natgrad's cost is quadratic-ish in the batch (a gram solve on n_train x n_train) on top of one
# vmapped backward sweep PER ROW, so it cannot follow gd up the train_fraction ladder
_NATGRAD_MAX_TRAIN = 4096

# no 'naive' here: it factorizes Np x Np ~ 10^4 x 10^4 for the flow -- an OOM footgun, never the
# right regime (see the module docstring)
_SOLVER_CLASSES = {
    "gram": GramEighSolver,
    "assembled": AssembledSVDSolver,
    "truncated": TruncatedSVDSolver,
    "gradient": GradientSolver,
}


@dataclass(frozen=True)
class ArmedStash:
    """What `CollisionTerm.sample_phase_space` leaves behind: the FULL flattened draw plus each
    outer row's deliverable weight. `_finish_train_stash` resamples the training minibatch from it
    (the resampling law needs the integrand)."""

    v: torch.Tensor  # (Ns*N, D) post-flow points, the whole grid
    log_q: torch.Tensor  # (Ns*N,) log q of the draw
    cond: torch.Tensor | None  # (Ns*N, K) flow condition of each row
    base_shape: tuple  # (Ns, N)
    row_weight: torch.Tensor  # (Ns,) deliverable weight w(y)/(q(y)*2*E1*H) of each outer row


@dataclass(frozen=True)
class TrainStash:
    """What `FlowTrainer.step` consumes; the two modes fill it differently (_finish_train_stash).

    gd: rows IMPORTANCE-RESAMPLED from the full draw with p ~ c (c = the loss's own regression
    weight, (a*hat_w)^2 for variance and |a*hat_w| for kl, a = the deliverable row weight), taken at
    UNIFORM weight (hat_w = +-1) -- identical in expectation to weighting a uniform subsample by c,
    but the weight spread rides in the row SELECTION instead of starving the batch.
    natgrad: a UNIFORM subsample carrying the real hat_w = weighted/mean|weighted|, because its GN
    solve regresses -c on the scores and a c-resampled batch has c = const, i.e. a zero RHS.
    `pool_ess` is the Kish fraction of c over the whole (Ns*N) pool -- the honest concentration
    meter, reported as the `ess` diagnostic."""

    v: torch.Tensor
    log_q: torch.Tensor
    cond: torch.Tensor | None
    row: torch.Tensor  # (n_train,) outer row each training row came from
    hat_w: torch.Tensor  # (n_train,) +-1 after resampling (hand-built stashes may carry weights)
    n_val: int = 0  # tail rows held out of the solve for the acceptance test (natgrad only)
    pool_ess: float = float("nan")  # Kish fraction of c over the pool; nan -> compute from c
    idx: torch.Tensor | None = None  # (n_train,) flat pool index of each row (diagnostics/tests)


class FlowScoreJacobian:
    """Per-sample parameter score S[i,:] = d/dtheta log g_theta(v_i) for a CollisionTerm's inverse
    flow, from ONE vmapped backward sweep over the term's ``FlowMirror`` (the torch mirror of the
    madspace flow, beans/natgrad/flow_mirror.py). Cost is O(n_train): madspace's own backward sums
    global gradients over the whole batch, so isolating one row there costs a full sweep per row.

    Duck-types the ``assemble``/``unflatten`` surface ``GramEighSolver`` (and friends) consume for
    the distribution-function fit.
    """

    def __init__(self, term, v, cond=None, row=None):
        # term: CollisionTerm; v: (n_train, D); cond: (n_train, K) per-row flow condition (None for
        # an unconditional flow); row: the outer row of each training row (see i_rest_prepared)
        self.term = term
        self.v = v.detach()
        self.cond = None if cond is None else cond.detach()
        self.row = row
        gp = term.flow_params()
        self._names = list(gp.keys())
        self._shapes = [gp[n].shape for n in self._names]
        self._numel = [s.numel() for s in self._shapes]
        self.log_g = None  # (n_train,) at the assembled theta; published by assemble()

    @torch.no_grad()
    def values(self):
        """Score at the LIVE theta, no grad -- the post-step loss eval on the no-line-search path."""
        return self.term.get_madnis_score(self.v, self.cond, self.row)

    def assemble(self, chunk_size=None):
        """S (n_train, Np). chunk_size caps the rows vmap batches at once (pure memory knob)."""
        mirror = self.term.flow_mirror
        params = dict(self.term.flow_params())
        # values pass: its theta-graph is never used (vmap rebuilds one per row below)
        with torch.no_grad():
            u, log_det = mirror.inverse(params, self.v, self.cond)
        # only the particle tail below reads prepared state; the vmapped mirror sweep does not
        with self.term.i_rest_prepared(self.row), torch.enable_grad():  # robust to a no_grad caller
            u_d = u.detach().requires_grad_(True)
            ld_d = log_det.detach().requires_grad_(True)
            log_g = self.term.score_from_unit(u_d, ld_d)
            # elementwise postprocessing (no cross-row mixing) -> sum-then-grad gives the exact
            # PER-ROW local cotangent in one cheap plain-torch call
            du, dld = torch.autograd.grad(log_g.sum(), [u_d, ld_d])

        def row_score(p, v_i, du_i, dld_i, c_i=None):
            u_i, ld_i = mirror.inverse(p, v_i, c_i)
            return (u_i * du_i).sum() + ld_i * dld_i

        args, in_dims = [params, self.v, du, dld], [None, 0, 0, 0]
        if self.cond is not None:  # the condition rides along, one row at a time
            args.append(self.cond)
            in_dims.append(0)
        grads = torch.func.vmap(
            torch.func.grad(row_score), in_dims=tuple(in_dims), chunk_size=chunk_size
        )(*args)
        n_train = self.v.shape[0]
        # detached: S is pure data for the solver, and vmap(grad) keeps it attached to theta whenever
        # the caller left grad mode on (production runs under no_grad; drivers/tests do not)
        S = torch.cat([grads[n].reshape(n_train, -1) for n in self._names], dim=-1).detach()
        self.log_g = (
            log_g.detach()
        )  # read by FlowTrainer.step to avoid a redundant flow-inverse eval
        return S

    def unflatten(self, flat):
        """flat (Np,) -> dict matching term.flow_params()' keys/shapes (the update to apply)."""
        out, off = {}, 0
        for n, sh, ne in zip(self._names, self._shapes, self._numel, strict=True):
            out[n] = flat[off : off + ne].reshape(sh)
            off += ne
        return out


class FlowTrainer:
    """Per-CollisionTerm MadNIS flow trainer: mode 'gd' (Adam) or 'natgrad', loss 'variance' or 'kl'.

    natgrad reduces both losses to the SAME weighted score regression the distribution-function fit
    uses: delta = F^-1 E[c*s] = argmin sum_i (s_i^T delta - c_i)^2, c = |w_hat| (kl) or w_hat^2
    (variance), solved via the configured solver's factorize/apply_pinv. Step control: per-sample
    natural-metric trust region (trust_region_c), backtracking accepted on a held-out row split
    (holdout_frac/accept_margin_sem), and Levenberg-Marquardt diag_shift adaptation (lm.*) keyed to
    the accept/reject signal.

    Trainer state is NOT checkpointed: `Bath.madnis_state_dict` persists the flow's global_params
    only, so a warm start resets Adam's moments and the LM-adapted diag_shift (both deliberately
    carried across steps) to their config values.
    """

    def __init__(self, term, loss, training_cfg):
        if loss not in ("variance", "kl"):
            raise ValueError(f"madnis loss must be variance|kl, got {loss!r}")
        self.term = term
        self.loss_name = loss
        self.mode = training_cfg.mode
        if self.mode not in ("gd", "natgrad"):
            raise ValueError(f"madnis training.mode must be gd|natgrad, got {self.mode!r}")
        self.train_fraction = training_cfg.train_fraction
        if not 0.0 < self.train_fraction <= 1.0:
            raise ValueError(
                f"madnis training.train_fraction={self.train_fraction} must be in (0, 1] -- it is "
                "the share of the (batchsize*nsamples) collision pool each update trains on"
            )
        self.lr = training_cfg.lr
        if self.mode == "gd" and self.lr > 0.1:
            raise ValueError(
                f"madnis training.lr={self.lr} looks like a natgrad-scale value for mode='gd' "
                "(Adam); pass an explicit small lr, e.g. ~1e-3"
            )
        if self.mode == "gd":
            self.optimizer = torch.optim.Adam(term.flow_parameters(), lr=self.lr)
        else:
            if self.lr != 1.0:
                raise ValueError(
                    f"madnis training.lr={self.lr} is unused for mode='natgrad' -- the scale is set "
                    "by trust_region_c + line-search backtracking; set lr: 1.0"
                )
            solver_cfg = training_cfg.solver
            if solver_cfg.name not in _SOLVER_CLASSES:
                raise ValueError(
                    f"madnis solver.name must be one of {sorted(_SOLVER_CLASSES)}, "
                    f"got {solver_cfg.name!r}"
                )
            solver_kwargs = dict(rcond=solver_cfg.rcond, diag_shift=solver_cfg.diag_shift)
            if solver_cfg.name == "truncated":  # the only solver with a rank cap
                solver_kwargs.update(k=solver_cfg.k, power_iterations=solver_cfg.power_iterations)
            self.solver = _SOLVER_CLASSES[solver_cfg.name](**solver_kwargs)
            self.line_search = training_cfg.line_search
            self.max_backtracks = training_cfg.max_backtracks
            self.holdout_frac = training_cfg.holdout_frac
            self.accept_margin_sem = training_cfg.accept_margin_sem
            self.trust_region_c = training_cfg.trust_region_c
            self.lm = training_cfg.lm
            self.diag_shift = solver_cfg.diag_shift  # LM-adapted copy; solver reads it per step
            if not 0.0 <= self.holdout_frac < 1.0:
                raise ValueError(
                    f"madnis training.holdout_frac={self.holdout_frac} must be in [0, 1) "
                    "(1.0 leaves no solve rows)"
                )
            if self.line_search and self.max_backtracks < 1:
                raise ValueError(
                    f"madnis training.max_backtracks={self.max_backtracks} must be >= 1 with "
                    "line_search (0 rejects every step silently)"
                )
            if self.lm.enabled and not self.line_search:
                raise ValueError(
                    "madnis training.lm.enabled=true needs line_search (the accept/reject signal)"
                )
            if self.lm.enabled and self.diag_shift is None:
                raise ValueError(
                    "madnis training.lm.enabled=true needs a numeric solver.diag_shift"
                )
            if self.lm.enabled and solver_cfg.name == "gradient":
                raise ValueError(
                    "madnis training.lm needs a spectral solver (refilter); set lm.enabled=false "
                    "for solver.name=gradient"
                )

    def _host_step_state(self):
        """torch hosts Adam's `step` counter on CPU by design (kernel launches are costly); the
        global set_default_device(cuda) overrides that, and Adam then reads it back per parameter
        per step. Adam allocates the state lazily, so re-host it after the first step()."""
        if getattr(self, "_step_state_hosted", False):
            return
        for st in self.optimizer.state.values():
            if isinstance(st.get("step"), torch.Tensor) and st["step"].is_cuda:
                st["step"] = st["step"].cpu()
        self._step_state_hosted = True

    def _loss_rows(self, log_g, c, log_q_bar):
        if self.loss_name == "kl":
            return -(c * log_g)
        return c * (log_q_bar - log_g).exp()  # variance

    def _loss(self, log_g, c, log_q_bar):
        return self._loss_rows(log_g, c, log_q_bar).mean()

    @torch.no_grad()
    def _line_search(self, delta, split, c_solve, c_val, lqb_solve, lqb_val, pre, val_rows):
        """Backtracking accept/reject: on the held-out rows when they exist (in-sample post-loss is
        biased low by the fit), in-sample otherwise. Returns (scale, post, post_val); the last
        candidate eval doubles as loss_post, so step() needs no extra flow-inverse pass.

        The held-out test is PAIRED -- pre and post are the same val rows, so the tolerance is the SEM
        of their difference, not of the loss level (which is ~14x larger here and would accept
        anything short of a blow-up)."""
        v_cat, cond_cat, row_cat, n_solve = split
        gp = self.term.flow_params()
        names = list(delta.keys())
        snap = {n: gp[n].detach().clone() for n in names}
        held = v_cat.shape[0] > n_solve
        pre_val = float(val_rows.mean()) if held else None
        scale = 1.0
        for _ in range(self.max_backtracks):
            for n in names:
                gp[n].data.copy_(snap[n]).add_(delta[n], alpha=scale)
            log_g = self.term.get_madnis_score(v_cat, cond_cat, row_cat)
            post = float(self._loss(log_g[:n_solve], c_solve, lqb_solve))
            if held:
                post_rows = self._loss_rows(log_g[n_solve:], c_val, lqb_val)
                post_val = float(post_rows.mean())
                d = post_rows - val_rows
                sem_d = float(d.std()) / math.sqrt(d.numel())
                ok = float(d.mean()) <= self.accept_margin_sem * sem_d
            else:
                post_val = None
                ok = post <= pre
            if math.isfinite(post) and (post_val is None or math.isfinite(post_val)) and ok:
                return scale, post, post_val
            scale *= 0.5
        for n in names:  # no acceptable step: restore theta
            gp[n].data.copy_(snap[n])
        return 0.0, pre, pre_val

    # gnorm/step_scale are mode-dependent: gd reports the raw gradient norm and the (constant) Adam
    # lr, natgrad the APPLIED update norm (0 on rejection) and the backtracking scale in [0, 1].
    _DIAG_KEYS = (
        "loss_pre",
        "loss_post",
        "loss_val_pre",
        "loss_val_post",
        "gnorm",
        "step_scale",
        "metric_norm_sq",
        "cap_active",
        "diag_shift",
        "ess",
        "sigma_min",
        "sigma_max",
        "rank",
        "dof",
        "n_truncated",
    )

    @classmethod
    def _diagnostics(cls, **values):
        """One diagnostics dict with every key present; unset keys read None."""
        unknown = set(values) - set(cls._DIAG_KEYS)
        assert not unknown, f"unknown FlowTrainer diagnostic key(s): {sorted(unknown)}"
        return {k: values.get(k) for k in cls._DIAG_KEYS}

    def train_size(self, pool):
        """Rows one update trains on, out of a `pool`-row collision draw.

        Scaling with the pool rather than fixing a row count is what keeps the flow's share of the
        available information constant across `collision.nsamples`; the useful ceiling is the pool's
        EFFECTIVE size (its `ess` diagnostic times `pool`), since gd resamples with replacement and
        only draws duplicates beyond it."""
        n = min(pool, max(2, int(round(self.train_fraction * pool))))
        if self.mode == "natgrad" and n > _NATGRAD_MAX_TRAIN:
            raise ValueError(
                f"madnis training.train_fraction={self.train_fraction} gives n_train={n} on a "
                f"{pool}-row pool, past mode='natgrad''s {_NATGRAD_MAX_TRAIN}-row ceiling (its "
                "solve is n_train x n_train over one backward sweep per row) -- lower the fraction "
                "or use mode='gd'"
            )
        return n

    def holdout_size(self, n_train):
        """Val rows held out of a training batch; 0 unless natgrad + line_search."""
        if self.mode != "natgrad" or not self.line_search:
            return 0
        n_val = int(round(self.holdout_frac * n_train))
        return 0 if n_val < 2 else n_val  # SEM needs >= 2 rows

    @staticmethod
    def _drop_bad_rows(v, log_q_bar, cond, row, hat_w, n_val):
        """Mask out non-finite rows. A det_flow underflow (log q = inf) or a blown flow (NaN v) must
        never reach backward/Adam or the score solve -- one such row poisons theta permanently.
        Returns None when fewer than 2 solve rows survive; n_val shrinks by the val-tail rows dropped
        and collapses to 0 below 2, as holdout_size does -- a 1-row holdout has a nan SEM, which would
        make every accept test False and ratchet diag_shift with no diagnostic."""
        ok = torch.isfinite(hat_w) & torch.isfinite(log_q_bar) & torch.isfinite(v).all(dim=-1)
        if bool(ok.all()):
            return v, log_q_bar, cond, row, hat_w, n_val
        n_val_kept = int(ok[len(ok) - n_val :].sum()) if n_val else 0
        if n_val_kept < 2:
            n_val_kept = 0
        if int(ok.sum()) - n_val_kept < 2:
            return None
        return (
            v[ok],
            log_q_bar[ok],
            (None if cond is None else cond[ok]),
            row[ok],
            hat_w[ok],
            n_val_kept,
        )

    def step(self, stash):
        """stash = the CollisionTerm's TrainStash (row-normalized already). Returns a diagnostics
        dict, or None if the batch is degenerate (skipped)."""
        if not isinstance(stash, TrainStash):  # armed: an override skipped _finish_train_stash
            raise RuntimeError(
                "madnis training stash was armed but never finished -- the CollisionTerm's "
                "collision_contribution override must call _finish_train_stash"
            )
        rows = self._drop_bad_rows(
            stash.v, stash.log_q, stash.cond, stash.row, stash.hat_w, stash.n_val
        )
        if rows is None:
            return None
        v, log_q_bar, cond, row, hat_w, n_val = rows
        if float(hat_w.abs().mean()) < _TINY:
            return None
        c = hat_w.abs() if self.loss_name == "kl" else hat_w.square()
        # `ess` diagnostic = the POOL-level Kish fraction of c (the target's concentration; the
        # resampled minibatch itself is uniform by construction). Hand-built stashes without it
        # fall back to the minibatch Kish fraction.
        ess = stash.pool_ess
        if math.isnan(ess):
            ess = float(c.sum()) ** 2 / max(float(c.square().sum()) * c.numel(), _TINY)
        # v mixes rows across the outer batch (Ns) and inner MC (N) axes, so every score eval below
        # passes its rows' `row` and lets the term re-prepare the i_rest particles to match.
        if self.mode == "gd":
            return self._step_gd(v, cond, row, c, log_q_bar, ess)
        return self._step_natgrad(v, cond, row, c, log_q_bar, ess, n_val)

    def _step_gd(self, v, cond, row, c, log_q_bar, ess):
        params = self.optimizer.param_groups[0]["params"]
        with torch.enable_grad():
            log_g = self.term.get_madnis_score(v, cond, row)
            loss = self._loss(log_g, c, log_q_bar)
            if not math.isfinite(float(loss.detach())):
                return None  # unlike the natgrad line search, Adam has no reject path
            self.optimizer.zero_grad()
            # inputs=: the score graph also touches the distribution-function parameters, whose .grad
            # the flow loss must not accumulate into
            loss.backward(inputs=params)
            # one stacked fetch, not one float() per parameter tensor
            sqs = [p.grad.detach().pow(2).sum() for p in params if p.grad is not None]
            gnorm = math.sqrt(sum(torch.stack(sqs).tolist()) if sqs else 0.0)
            if not math.isfinite(gnorm):  # finite loss, non-finite grad (0*inf in backward)
                self.optimizer.zero_grad()
                return None
            self.optimizer.step()
            self._host_step_state()
        # loss_post on the SAME rows: under the shipped variance loss, loss_pre is c*(q_bar/g) at the
        # theta the rows were scored at, which is mean(c) -- identically 1 for gd's +-1 hat_w. Only
        # the post-step re-score carries information, and it is the whole flow telemetry for this mode.
        with torch.no_grad():
            post = float(self._loss(self.term.get_madnis_score(v, cond, row), c, log_q_bar))
        # gnorm = the RAW gradient norm and step_scale = the constant Adam lr here; the natgrad
        # branch reports the applied update norm and the backtracking scale under the same keys
        return self._diagnostics(
            loss_pre=float(loss.detach()),
            loss_post=post,
            gnorm=gnorm,
            step_scale=self.lr,
            ess=ess,
        )

    def _step_natgrad(self, v, cond, row, c, log_q_bar, ess, n_val):
        # holdout split: the stash's tail n_val rows were resampled from a DISJOINT grid pool
        # holdout split: the tail n_val rows of the uniform subsample _finish_train_stash drew are
        # held out of the solve, so the acceptance test is out-of-sample for the FIT (they come from
        # the same pool draw). Meaningful only under the line search.
        n_solve = v.shape[0] - n_val
        c_solve, lqb_solve = c[:n_solve], log_q_bar[:n_solve]
        c_val, lqb_val = c[n_solve:], log_q_bar[n_solve:]

        def sub(t, s):  # slice that tolerates an absent condition
            return None if t is None else t[s]

        op = FlowScoreJacobian(self.term, v[:n_solve], sub(cond, slice(n_solve)), row[:n_solve])
        # E_g[s]=0 -> centering is a no-op in expectation; kept for variance reduction
        c_centered = c_solve - c_solve.mean()
        self.solver.diag_shift = self.diag_shift  # persist LM adaptation across steps
        # factorize() calls op.assemble(), which computes log_g at the live theta as a side effect
        # (op.log_g) -- reuse it instead of a second, redundant flow-inverse eval via op.values().
        self.solver.factorize(op, -c_centered, weights=None)
        pre = float(self._loss(op.log_g, c_solve, lqb_solve))
        if n_val:
            with torch.no_grad():
                val_slice = slice(n_solve, None)
                val_rows = self._loss_rows(
                    self.term.get_madnis_score(v[val_slice], sub(cond, val_slice), row[val_slice]),
                    c_val,
                    lqb_val,
                )
            pre_val = float(val_rows.mean())
        else:
            val_rows, pre_val = None, None

        lm_retries = self.lm.max_retries if (self.line_search and self.lm.enabled) else 0
        delta_flat = self.solver.apply_pinv(self.solver.rhs)
        for attempt in range(lm_retries + 1):
            if not bool(torch.isfinite(delta_flat).all()):
                self.solver.release()
                return None  # NaN direction (blown scores): the trust region cannot cap it
            # natural-metric trust region: delta^T F_hat delta / n_solve <= trust_region_c
            mns = float((self.solver.jvp(delta_flat) ** 2).sum()) / n_solve
            scale_tr = min(1.0, math.sqrt(self.trust_region_c / max(mns, _TINY)))
            capped = delta_flat * scale_tr
            delta_norm = float(capped.norm())
            delta = op.unflatten(capped)
            if not self.line_search:
                gp = self.term.flow_params()
                with torch.no_grad():
                    for n in delta:
                        gp[n].data.add_(delta[n])
                step_scale = 1.0
                post, post_val = float(self._loss(op.values(), c_solve, lqb_solve)), None
                break
            # the line search scores solve+val in ONE call; the split is contiguous, so that is
            # exactly the stash's own row order (v, cond, row) up to n_train
            step_scale, post, post_val = self._line_search(
                delta,
                (v, cond, row, n_solve),
                c_solve,
                c_val,
                lqb_solve,
                lqb_val,
                pre,
                val_rows,
            )
            if step_scale > 0.0:
                break
            if attempt < lm_retries:  # LM escalation: redamp the SAME factorization, retry
                self.diag_shift = min(
                    self.diag_shift * self.lm.raise_factor, self.lm.diag_shift_max
                )
                self.solver.refilter(self.diag_shift)
                delta_flat = self.solver.apply_pinv(self.solver.rhs)
        if lm_retries and step_scale == 1.0 and scale_tr == 1.0:  # clean uncapped accept
            self.diag_shift = max(self.diag_shift / self.lm.decay_factor, self.lm.diag_shift_min)
        diag = self.solver.diagnostics()  # scalars; safe to read after the release below
        self.solver.release()  # the factorization (J, spectrum, op) is dead until the next step
        return self._diagnostics(
            **diag,
            loss_pre=pre,
            loss_post=post,
            loss_val_pre=pre_val,
            loss_val_post=post_val,
            # gnorm = the APPLIED update norm (0 on line-search rejection), not the raw direction
            gnorm=step_scale * delta_norm,
            step_scale=step_scale,
            metric_norm_sq=mns,
            cap_active=scale_tr < 1.0,
            diag_shift=self.diag_shift if self.lm.enabled else None,
            ess=ess,
        )
