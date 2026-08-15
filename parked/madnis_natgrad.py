"""PARKED: MadNIS flow training by natural gradient, and the torch flow mirror it needs.

Nothing in the production path imports this module. The shipped trainer is Adam-only
(`beans/madnis.py`, `collision.madnis.training.mode=gd`): natgrad lost every measured
in-march comparison (scan25/scan26_b -- its Gauss-Newton solve is rank-starved at any affordable
batch), and its per-sample score Jacobian is the ONLY thing that needed a torch mirror of the flow.
madspace's own backward sums global gradients over the batch, so isolating row i there costs one
`call_backward` per row; the mirror's graph composes with `torch.func.vmap` instead, giving all n
scores in one sweep. Values-only uses run on madspace directly (`MadnisSampler.score`).

WHAT IT NEEDS TO COME BACK:
  * `MadnisSampler`: a `flow_mirror` attribute (build a `FlowMirror` in `__init__` alongside the
    FunctionModules and `check_against` it), and `score_from_unit` split back out of `score` so the
    Jacobian can differentiate the non-flow tail with (u, log_det) leaves.
  * `MadnisSampler.finish_stash`: the uniform-subsample fork (the GN solve needs
    g-distributed rows and the `c` variation across them; a c-resampled batch has a zero RHS) and
    `TrainStash.n_val`.
  * `FlowTrainer`: the mode dispatch at the end of `step`, `_NATGRAD_MAX_TRAIN` in `train_size`,
    `_init_natgrad` from `__init__`, and the natgrad-only `_DIAG_KEYS`.
  * `config/march.yaml`: `collision.madnis.training.{line_search,max_backtracks,holdout_frac,
    accept_margin_sem,trust_region_c,lm.*,solver.*}` and `mode: natgrad` + `lr: 1.0`.

The mirror also sidestepped madspace's multi-threaded CPU backward, which drops gradient
contributions at fan-out locals (fixed upstream, unreleased as of 0.1.2); the live tree pins CPU
madspace to one thread instead (`beans/phasespace.py::context`).
"""

from __future__ import annotations

import math

import torch

from beans.madnis import FlowTrainer
from beans.natgrad.solvers import (
    AssembledSVDSolver,
    GradientSolver,
    GramEighSolver,
    TruncatedSVDSolver,
)

_TINY = torch.finfo(torch.float64).tiny

# natgrad's cost is quadratic-ish in the batch (a gram solve on n_train x n_train) on top of one
# vmapped backward sweep PER ROW, so it cannot follow gd up the train_fraction ladder
_NATGRAD_MAX_TRAIN = 4096

# no 'naive' here: it factorizes Np x Np ~ 10^4 x 10^4 for the flow -- an OOM footgun
_SOLVER_CLASSES = {
    "gram": GramEighSolver,
    "assembled": AssembledSVDSolver,
    "truncated": TruncatedSVDSolver,
    "gradient": GradientSolver,
}

MIN_BIN_SIZE = 1e-3  # madspace/include/madspace/constants.hpp
MIN_DERIVATIVE = 1e-3
_SOFTPLUS_SCALE = math.log(2.0) + MIN_DERIVATIVE
_LEAKY_SLOPE = 0.01  # kernel_leaky_relu


def _own_madspace(outputs, device):
    """Torch-owned copies of madspace's pool-backed outputs.

    Releasing the last python reference to a madspace output frees its storage host-side at once,
    with no ordering against copies torch has merely ENQUEUED. Taking `outputs` as an argument is
    what holds them across the drain, so the caller cannot get the order wrong; it may drop them
    once this returns. The clone is unconditional: on CPU the next madspace call still recycles the
    pool out from under the view. phasespace.row_chunks carries the same rule for the chunked sites.
    """
    owned = [t.clone() for t in outputs]
    if device.type == "cuda":
        # a current-stream sync would cover the clones on their own; device-wide is the
        # conservative match to phasespace.MAX_ROWS, and free at the rate this helper is called
        torch.cuda.synchronize(device)
    return owned


def _coupling_blocks(input_dim):
    """(indices1, indices2) per coupling block: block b splits the dims by bit b of their index,
    with block_count = the number of halvings of input_dim-1 (Flow's ctor)."""
    n_blocks, d = 0, input_dim - 1
    while d > 0:
        n_blocks += 1
        d //= 2
    return [
        (
            [i for i in range(input_dim) if (i >> b) & 1],
            [i for i in range(input_dim) if not ((i >> b) & 1)],
        )
        for b in range(n_blocks)
    ]


class FlowMirror:
    """Torch mirror of `Flow(input_dim, bin_count, subnet_layers, prefix, invert_spline=False)`.

    `inverse(params, v, cond)` takes the flow's `global_params` dict (the SAME tensors madspace
    holds, so no sync is needed), v (..., D) and the per-row condition (..., condition_dim), and
    returns (u, log_det) with log_det = log|du/dv|. Leading dims are free: (n, D) batched or (D,)
    under vmap.
    """

    def __init__(
        self, input_dim, bin_count, subnet_layers, prefix, invert_spline=False, condition_dim=0
    ):
        if invert_spline:
            raise NotImplementedError("FlowMirror covers invert_spline=False flows only")
        self.input_dim = input_dim
        self.condition_dim = condition_dim
        self.bin_count = bin_count
        self.layers = subnet_layers
        # madspace names its globals "<prefix>.subnet1a.layer1.weight"; FunctionModule keys replace "." with ":"
        self.prefix = f"{prefix.replace('.', ':')}:" if prefix else ""
        self.blocks = _coupling_blocks(input_dim)

    def _subnet(self, params, name, x):
        # MLP: leaky_relu on every layer but the last; weights are stored with a leading batch dim of 1
        for i in range(1, self.layers):
            w = params[f"{name}:layer{i}:weight"][0]
            b = params[f"{name}:layer{i}:bias"][0]
            x = torch.nn.functional.leaky_relu(x @ w.T + b, _LEAKY_SLOPE)
        w = params[f"{name}:layer{self.layers}:weight"][0]
        b = params[f"{name}:layer{self.layers}:bias"][0]
        return x @ w.T + b

    def _spline(self, x, subnet_out):
        """Rational-quadratic spline INVERSE on x (..., n) with this half's subnet output.
        Returns (out, log_det) with log_det summed over the n dims."""
        n_bins = self.bin_count
        # rqs_reshape's factor_dim makes the DIM index the fast axis of the subnet output --
        # reshaping as (n_dims, 3*bins+1) instead silently scrambles the bins across dimensions.
        r = subnet_out.reshape(*x.shape[:-1], 3 * n_bins + 1, x.shape[-1]).transpose(-1, -2)
        widths = torch.softmax(r[..., :n_bins], -1)
        heights = torch.softmax(r[..., n_bins : 2 * n_bins], -1)
        derivatives = r[..., 2 * n_bins :]

        bin_factor = 1.0 - MIN_BIN_SIZE * n_bins
        s_in = MIN_BIN_SIZE + bin_factor * heights  # the inverse map reads v in HEIGHT space
        s_out = MIN_BIN_SIZE + bin_factor * widths
        cum_in = s_in.cumsum(-1) - s_in  # exclusive cumulative bin edges
        cum_out = s_out.cumsum(-1) - s_out
        x01 = x.clamp(0.0, 1.0)
        # last bin whose left edge is <= x01 (kernel_rqs_find_bin's loop); n_bins is ~10, so the
        # count form is cheaper than a searchsorted and stays vmap/CUDA-safe
        idx = (x01.unsqueeze(-1) >= cum_in).sum(-1, keepdim=True).clamp(min=1) - 1

        def pick(t, i=idx):
            return t.gather(-1, i).squeeze(-1)

        height, width = pick(s_in), pick(s_out)
        cumheight, cumwidth = pick(cum_in), pick(cum_out)
        der_lo, der_hi = pick(derivatives), pick(derivatives, idx + 1)
        # F.softplus (same log1p(exp) below threshold 20, linear above) keeps backward finite for
        # blown logits: a where(z>20, z, log1p(z.exp())) form has a 0*inf NaN grad past z~709
        d_lo = (torch.nn.functional.softplus(der_lo) + MIN_DERIVATIVE) / _SOFTPLUS_SCALE
        d_hi = (torch.nn.functional.softplus(der_hi) + MIN_DERIVATIVE) / _SOFTPLUS_SCALE

        tiny = torch.finfo(x.dtype).tiny
        delta = height / width
        two_delta = 2.0 * delta
        diff = x01 - cumheight
        d_sum = d_lo + d_hi - two_delta
        tmp = diff * d_sum
        a = tmp + height * (delta - d_lo)
        b = height * d_lo - tmp
        c = delta * diff
        # b + root is the non-cancelling branch of the quadratic (a can be either sign -- measured
        # negative in ~51% of in-range evaluations -- so |root| < |b| is possible and the b - root
        # branch would cancel). The clamps catch fp underflow: a negative discriminant gives NaN, a
        # zero one a ~1/sqrt(tiny) backward.
        root = (b * b + 4.0 * a * c).clamp_min(tiny).sqrt()
        theta = 2.0 * c / (b + root).clamp_min(tiny)
        one_minus = 1.0 - theta
        theta_omt = theta * one_minus
        denom = delta + d_sum * theta_omt
        der_num = (
            delta
            * delta
            * (d_hi * theta * theta + two_delta * theta_omt + d_lo * one_minus * one_minus)
        )
        clamped = (x < 0.0) | (x > 1.0)  # outside the unit interval the spline is the identity
        out = torch.where(clamped, x, cumwidth + theta * width)
        # denom and der_num are strictly positive for a monotone RQS (delta > 0, d_lo/d_hi >=
        # MIN_DERIVATIVE, theta in [0,1]); the floor only keeps log finite on the clamped rows,
        # whose unused branch would otherwise backward a 0*inf NaN
        log_det = torch.where(
            clamped,
            torch.zeros_like(denom),
            2.0 * denom.clamp_min(tiny).log() - der_num.clamp_min(tiny).log(),
        )
        return out, log_det.sum(-1)

    def inverse(self, params, v, cond=None):
        if (cond is not None) != bool(self.condition_dim):
            raise ValueError(
                f"FlowMirror(condition_dim={self.condition_dim}) called with "
                f"cond={'a tensor' if cond is not None else None}"
            )
        x = v
        positions = list(range(self.input_dim))  # dim -> its column in x (Flow's dim_positions)
        log_det = None

        def subnet_in(half):
            # madspace conditions each subnet on cat({other half, condition}) (flow.cpp build_block)
            return half if cond is None else torch.cat([half, cond], -1)

        for block_index, (idxs1, idxs2) in reversed(list(enumerate(self.blocks))):
            name1 = f"{self.prefix}subnet{block_index + 1}a"
            name2 = f"{self.prefix}subnet{block_index + 1}b"
            half1 = x[..., [positions[i] for i in idxs1]]
            half2 = x[..., [positions[i] for i in idxs2]]
            # inverse order: half1 conditioned on the old half2, then half2 on the NEW half1
            half1, ld1 = self._spline(half1, self._subnet(params, name1, subnet_in(half2)))
            half2, ld2 = self._spline(half2, self._subnet(params, name2, subnet_in(half1)))
            log_det = ld1 + ld2 if log_det is None else log_det + ld1 + ld2
            x = torch.cat([half1, half2], -1)
            for pos, i in enumerate([*idxs1, *idxs2]):
                positions[i] = pos
        return x[..., positions], log_det

    @torch.no_grad()
    def check_against(self, module, n=8, tol=1e-8):
        """Validate the mirror against the live madspace function (build-time guard against a
        madspace change silently biasing the scores). `module` is the inverse FunctionModule.

        Runs on RANDOMIZED parameters: a fresh madspace flow zero-inits its output layers, i.e. is
        an exact identity map, which any drifted mirror reproduces trivially. The shared tensors
        are perturbed for the check and restored after."""
        params = dict(module.global_params)
        ref = next(iter(params.values()))
        # seeded local generator: deterministic check, and the global RNG stream stays untouched
        gen = torch.Generator(device=ref.device).manual_seed(0)
        kw = dict(dtype=ref.dtype, device=ref.device, generator=gen)
        saved = {k: t.clone() for k, t in params.items()}
        try:
            for t in params.values():  # madspace reads these same tensors at call time
                t.copy_(torch.randn(t.shape, **kw) * 0.3)
            u01 = torch.rand(n, self.input_dim, **kw)
            # rows outside [0, 1] too: there the spline is the identity, a branch rand never hits
            v = torch.cat([u01, u01[:2] - 1.0, u01[:2] + 1.0])
            n_rows = v.shape[0]
            args = (
                ()
                if not self.condition_dim
                else (2 * torch.rand(n_rows, self.condition_dim, **kw) - 1,)
            )
            # _own_madspace's device-wide sync doubles as the drain that lets the finally-restore
            # below rewrite the parameter tensors madspace has just read
            u_ref, det_ref = _own_madspace(module(v, *args), ref.device)
            u, log_det = self.inverse(params, v, *args)
        finally:
            for k, t in params.items():
                t.copy_(saved[k])
        du = float((u - u_ref).abs().max())
        dld = float((log_det - det_ref.log()).abs().max())
        if not (du < tol and dld < tol):
            raise RuntimeError(
                f"FlowMirror disagrees with madspace (max |du|={du:.3e}, |dlogdet|={dld:.3e}): the "
                "madspace Flow graph changed -- update parked/madnis_natgrad.py to match"
            )


class FlowScoreJacobian:
    """Per-sample parameter score S[i,:] = d/dtheta log g_theta(v_i) for a CollisionTerm's inverse
    flow, from ONE vmapped backward sweep over the sampler's ``FlowMirror``. Cost is O(n_train):
    madspace's own backward sums global gradients over the whole batch, so isolating one row there
    costs a full sweep per row.

    Duck-types the ``assemble``/``unflatten`` surface ``GramEighSolver`` (and friends) consume for
    the distribution-function fit.
    """

    def __init__(self, sampler, v, cond=None, row=None):
        # sampler: MadnisSampler; v: (n_train, D); cond: (n_train, K) per-row flow condition (None
        # for an unconditional flow); row: the outer row of each training row (see i_rest_prepared)
        self.sampler = sampler
        self.v = v.detach()
        self.cond = None if cond is None else cond.detach()
        self.row = row
        gp = sampler.flow_inv.global_params
        self._names = list(gp.keys())
        self._shapes = [gp[n].shape for n in self._names]
        self._numel = [s.numel() for s in self._shapes]
        self.log_g = None  # (n_train,) at the assembled theta; published by assemble()

    @torch.no_grad()
    def values(self):
        """Score at the LIVE theta, no grad -- the post-step loss eval on the no-line-search path."""
        return self.sampler.score(self.v, self.cond, self.row)

    def assemble(self, chunk_size=None):
        """S (n_train, Np). chunk_size caps the rows vmap batches at once (pure memory knob)."""
        mirror = self.sampler.flow_mirror
        params = dict(self.sampler.flow_inv.global_params)
        # values pass: its theta-graph is never used (vmap rebuilds one per row below)
        with torch.no_grad():
            u, log_det = mirror.inverse(params, self.v, self.cond)
        # only the particle tail below reads prepared state; the vmapped mirror sweep does not
        with (
            self.sampler.i_rest_prepared(self.row),
            torch.enable_grad(),
        ):  # robust to a no_grad caller
            u_d = u.detach().requires_grad_(True)
            ld_d = log_det.detach().requires_grad_(True)
            log_g = self.sampler.score_from_unit(u_d, ld_d)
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
        """flat (Np,) -> dict matching the flow's global_params keys/shapes (the update to apply)."""
        out, off = {}, 0
        for n, sh, ne in zip(self._names, self._shapes, self._numel, strict=True):
            out[n] = flat[off : off + ne].reshape(sh)
            off += ne
        return out


class MadnisNatgradTrainer(FlowTrainer):
    """FlowTrainer's natgrad mode: the SAME weighted score regression the distribution-function fit
    uses, delta = F^-1 E[c*s], solved via the configured solver's factorize/apply_pinv. Step
    control: per-sample natural-metric trust region (trust_region_c), backtracking accepted on a
    held-out row split (holdout_frac/accept_margin_sem), and Levenberg-Marquardt diag_shift
    adaptation (lm.*) keyed to the accept/reject signal.

    Not runnable as it stands -- `FlowTrainer.__init__`/`step`/`train_size` no longer branch on the
    mode, and the MadnisSampler surface `FlowScoreJacobian` reads is gone (see the module docstring).
    """

    def _init_natgrad(self, training_cfg):
        """The branch FlowTrainer.__init__ took for mode='natgrad'."""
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
            raise ValueError("madnis training.lm.enabled=true needs a numeric solver.diag_shift")
        if self.lm.enabled and solver_cfg.name == "gradient":
            raise ValueError(
                "madnis training.lm needs a spectral solver (refilter); set lm.enabled=false "
                "for solver.name=gradient"
            )

    def holdout_size(self, n_train):
        """Val rows held out of a training batch; 0 without the line search."""
        if not self.line_search:
            return 0
        n_val = int(round(self.holdout_frac * n_train))
        return 0 if n_val < 2 else n_val  # SEM needs >= 2 rows

    @torch.no_grad()
    def _line_search(self, delta, split, c_solve, c_val, lqb_solve, lqb_val, pre, val_rows):
        """Backtracking accept/reject: on the held-out rows when they exist (in-sample post-loss is
        biased low by the fit), in-sample otherwise. Returns (scale, post, post_val); the last
        candidate eval doubles as loss_post, so step() needs no extra flow-inverse pass.

        The held-out test is PAIRED -- pre and post are the same val rows, so the tolerance is the SEM
        of their difference, not of the loss level (which is ~14x larger here and would accept
        anything short of a blow-up)."""
        v_cat, cond_cat, row_cat, n_solve = split
        gp = self.sampler.flow_inv.global_params
        names = list(delta.keys())
        snap = {n: gp[n].detach().clone() for n in names}
        held = v_cat.shape[0] > n_solve
        pre_val = float(val_rows.mean()) if held else None
        scale = 1.0
        for _ in range(self.max_backtracks):
            for n in names:
                gp[n].data.copy_(snap[n]).add_(delta[n], alpha=scale)
            log_g = self.sampler.score(v_cat, cond_cat, row_cat)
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

    def _step_natgrad(self, v, cond, row, c, log_q_bar, ess, n_val):
        # holdout split: the tail n_val rows of the uniform subsample _finish_train_stash drew are
        # held out of the solve, so the acceptance test is out-of-sample for the FIT (they come from
        # the same pool draw). Meaningful only under the line search.
        n_solve = v.shape[0] - n_val
        c_solve, lqb_solve = c[:n_solve], log_q_bar[:n_solve]
        c_val, lqb_val = c[n_solve:], log_q_bar[n_solve:]

        def sub(t, s):  # slice that tolerates an absent condition
            return None if t is None else t[s]

        op = FlowScoreJacobian(self.sampler, v[:n_solve], sub(cond, slice(n_solve)), row[:n_solve])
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
                    self.sampler.score(v[val_slice], sub(cond, val_slice), row[val_slice]),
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
                gp = self.sampler.flow_inv.global_params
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
