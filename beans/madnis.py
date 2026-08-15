"""The MadNIS importance sampler for the collision integral: flow layout, conditioning, online
training, and the per-process control surface.

Two objects. [MadnisSampler] is one CollisionTerm's flow -- it maps that term's phase-space draw
through the flow and leaves the training stash behind. [MadnisFlows] is one Bath's control surface --
it owns the config, the warm-start state and the lazy build, and is inert when madnis is off.

A natural-gradient training mode lived here too and lost every measured comparison; it is archived
in parked/madnis_natgrad.py.
"""

from __future__ import annotations

import contextlib
import itertools
import math
from dataclasses import dataclass

import torch
from madspace import Flow
from madspace.torch import FunctionModule

from beans import phasespace
from beans.distributed import get_world_size
from beans.logger import LOGGER

_TINY = torch.finfo(torch.float64).tiny  # denominator / degeneracy floor for the scalar meters

# unique per-flow prefix (two Flows sharing a prefix in one Context is a ValueError)
_flow_counter = itertools.count()


def _param_key(name):
    # drop the build-order-dependent "flowN_:" prefix so saved flow params reload under any index
    return name.split(":", 1)[1]


# --------------------------------------------------------------------------- flow layout


@dataclass(frozen=True)
class FlowLayout:
    """Which flow column carries which integration variable.

    The observed leg is pinned to +z, leaving the integrand -- a function of |p| and invariants only
    -- a residual U(1) about that axis. The FIRST free leg's azimuth is that gauge angle: drawn but
    never flowed, with the later legs' azimuths riding as differences against it. What is left is
    exactly what the integrand depends on: per free leg a momentum, a polar angle (= the relative
    angle to the observed leg) and a relative azimuth, then the final randoms.
    """

    y: tuple  # per free leg: column of its momentum
    costheta: tuple  # per free leg: column of its polar angle
    dphi: tuple  # per free leg: column of its relative azimuth; None for the gauge leg
    randoms: slice  # trailing final-state randoms
    dim: int

    @classmethod
    def of(cls, term):
        n_random = 3 * len(term.idxs_out) - 4
        y, costheta, dphi, col = [], [], [], 0
        for j in range(len(term.idxs_in) - 1):
            y.append(col)
            costheta.append(col + 1)
            dphi.append(None if j == 0 else col + 2)
            col += 2 if j == 0 else 3  # 3 columns per free leg, minus the gauge leg's dphi
        return cls(
            tuple(y), tuple(costheta), tuple(dphi), slice(col, col + n_random), col + n_random
        )


# --------------------------------------------------------------------------- conditioning


def _observed(term):
    # the observed incoming leg: the particle whose y1 is the outer variable (idxs_in[0] == the ip
    # this term is registered under, see Bath.process_list_by_particle)
    return term.particles[term.idxs_in[0]]


def _y1_columns(term, y1):
    # map_to_unit's own variable z = y^2/(E+m)/T, on a bounded log scale: tanh(log(z)/2) is ~linear
    # over z ~ 0.1-10 and saturates gently, unlike the unit-map coordinate whose 1-exp(-z) compresses
    # a whole tail decade into the last percent of its range. T is read LIVE, like the map itself: a
    # learned-T species drifts away from its static config value along the march.
    p = _observed(term)
    mass = p.mass.view(-1, *([1] * (y1.ndim - 1)))  # broadcast the per-row mass against y1
    temperature = p.get_temperature().view(-1, *([1] * (y1.ndim - 1)))
    z = y1**2 / (p.get_energy(y1) + mass).clamp(min=p.tiny) / temperature
    return torch.tanh(0.5 * z.clamp(min=torch.finfo(z.dtype).tiny).log())


def _condition_columns(term, y1):
    c = _observed(term).condition
    # a (1, condition_dim) state broadcasts against an Ns-point grid elsewhere (particle._pad_like)
    return c if c.shape[0] != 1 else c.expand(y1.shape[0], -1)


class FlowCondition:
    """One flow's condition columns, frozen at build time: y1 always, then the march's control
    points when it carries any.

    There is no config knob -- every LEGAL march variable is conditioned on. Legal means known per
    outer row BEFORE the flow call and not a function of the flow's own outputs, which rules out the
    free-leg momenta / angles / e_cm / final randoms (q(v|cond) would be circular), FlowLayout's
    gauge azimuth (the integrand does not depend on it), and logx with its monotone relabelings (one
    model per logx, as for the distribution function)."""

    def __init__(self, term):
        # resolved once, HERE: madspace freezes condition_dim at build time, so an unprepared
        # particle is an error rather than "no condition columns" -- that would silently ship a
        # y1-only flow into a condition-conditional march
        if _observed(term).condition is None:
            raise RuntimeError(
                f"madnis flow for {term!r} is being built before the particles were prepared, so "
                "the march's control points are unknown -- prepare() first"
            )
        self.term = term
        self.n_condition = int(_observed(term).condition.shape[-1])
        self.dim = 1 + self.n_condition

    def __repr__(self):
        return f"[y1:1,condition:{self.n_condition}]" if self.n_condition else "[y1:1]"

    def columns(self, y1):
        """(Ns, dim) condition rows for this outer batch."""
        y1 = y1.reshape(-1, 1)
        cols = _y1_columns(self.term, y1)
        if self.n_condition:
            cols = torch.cat([cols, _condition_columns(self.term, y1)], dim=-1)
        return cols


# --------------------------------------------------------------------------- training stashes


@dataclass(frozen=True)
class ArmedStash:
    """What `MadnisSampler.transform` leaves behind: the FULL flattened draw plus each outer row's
    deliverable weight. `finish_stash` turns it into a TrainStash once the integrand its resampling
    law needs is known."""

    v: torch.Tensor  # (Ns*N, D) post-flow points, the whole grid
    log_q: torch.Tensor  # (Ns*N,) log q of the draw
    cond: torch.Tensor  # (Ns*N, K) flow condition of each row
    base_shape: tuple  # (Ns, N)
    row_weight: torch.Tensor  # (Ns,) deliverable weight w(y)/(q(y)*2*E1*H) of each outer row


@dataclass(frozen=True)
class TrainStash:
    """What `FlowTrainer.step` consumes: rows IMPORTANCE-RESAMPLED from the full draw with p ~ c
    (c = the loss's own regression weight), handed on at UNIFORM weight -- see `finish_stash`."""

    v: torch.Tensor
    log_q: torch.Tensor
    cond: torch.Tensor
    row: torch.Tensor  # (n_train,) outer row each training row came from
    hat_w: torch.Tensor  # (n_train,) +-1 after resampling
    pool_ess: float  # Kish fraction of c over the whole (Ns*N) pool, reported as the `ess` meter


# --------------------------------------------------------------------------- online trainer


class FlowTrainer:
    """One flow's online trainer: Adam on the 'variance' or 'kl' loss.

    Trainer state is NOT checkpointed: `MadnisFlows.state_dict` persists the flow's global_params
    only, so a warm start resets Adam's moments (deliberately carried across steps) to their config
    values.
    """

    # the keys `step` returns, and the names the step telemetry records them under
    _DIAG_KEYS = ("loss_pre", "loss_post", "gnorm", "ess")

    def __init__(self, sampler, loss, training_cfg):
        if loss not in ("variance", "kl"):
            raise ValueError(f"madnis loss must be variance|kl, got {loss!r}")
        self.sampler = sampler
        self.loss_name = loss
        self.train_fraction = training_cfg.train_fraction
        if not 0.0 < self.train_fraction <= 1.0:
            raise ValueError(
                f"madnis training.train_fraction={self.train_fraction} must be in (0, 1] -- it is "
                "the share of the (batchsize*nsamples) collision pool each update trains on"
            )
        self.lr = training_cfg.lr
        self.optimizer = torch.optim.Adam(sampler.parameters(), lr=self.lr)

    def regression_weight(self, w):
        """c, the loss's own weight of a row whose deliverable weight is `w`."""
        return w.abs() if self.loss_name == "kl" else w.square()

    def _loss(self, log_g, c, log_q_bar):
        rows = -(c * log_g) if self.loss_name == "kl" else c * (log_q_bar - log_g).exp()
        return rows.mean()

    def train_size(self, pool):
        """Rows one update trains on, out of a `pool`-row collision draw. A SHARE, so the flow's cut
        of the available information is fixed as `collision.nsamples` moves; the useful ceiling is
        the pool's EFFECTIVE size (its `ess` times `pool`), past which resampling with replacement
        only returns duplicates."""
        return min(pool, max(2, int(round(self.train_fraction * pool))))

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

    @staticmethod
    def _drop_bad_rows(v, log_q_bar, cond, row, hat_w):
        """Mask out non-finite rows: a det_flow underflow (log q = inf) or a blown flow (NaN v) would
        poison theta permanently. Returns None when fewer than 2 rows survive."""
        ok = torch.isfinite(hat_w) & torch.isfinite(log_q_bar) & torch.isfinite(v).all(dim=-1)
        if bool(ok.all()):
            return v, log_q_bar, cond, row, hat_w
        if int(ok.sum()) < 2:
            return None
        return v[ok], log_q_bar[ok], cond[ok], row[ok], hat_w[ok]

    def step(self, stash):
        """One Adam update off a finished TrainStash. Returns a diagnostics dict, or None if the
        batch is degenerate (skipped)."""
        rows = self._drop_bad_rows(stash.v, stash.log_q, stash.cond, stash.row, stash.hat_w)
        if rows is None:
            return None
        v, log_q_bar, cond, row, hat_w = rows
        if float(hat_w.abs().mean()) < _TINY:
            return None
        c = self.regression_weight(hat_w)
        # v mixes rows across the outer batch (Ns) and inner MC (N) axes, so every score eval below
        # passes its rows' `row` and lets the sampler re-prepare the i_rest particles to match.
        params = self.optimizer.param_groups[0]["params"]
        with torch.enable_grad(), self._frozen_particles():
            loss = self._loss(self.sampler.score(v, cond, row), c, log_q_bar)
            if not math.isfinite(float(loss.detach())):
                return None  # Adam has no reject path: a non-finite loss must not reach it
            self.optimizer.zero_grad()
            loss.backward()
            # one stacked fetch, not one float() per parameter tensor
            sqs = [p.grad.detach().pow(2).sum() for p in params if p.grad is not None]
            gnorm = math.sqrt(sum(torch.stack(sqs).tolist()) if sqs else 0.0)
            if not math.isfinite(gnorm):  # finite loss, non-finite grad (0*inf in backward)
                self.optimizer.zero_grad()
                return None
            self.optimizer.step()
            self._host_step_state()
        # loss_post on the SAME rows: under the shipped variance loss, loss_pre is c*(q_bar/g) at the
        # theta the rows were scored at, which is mean(c) -- identically 1 for the +-1 hat_w. Only
        # the post-step re-score carries information, and it is the whole flow telemetry here.
        with torch.no_grad():
            post = float(self._loss(self.sampler.score(v, cond, row), c, log_q_bar))
        return {
            "loss_pre": float(loss.detach()),
            "loss_post": post,
            "gnorm": gnorm,
            "ess": stash.pool_ess,
        }

    @contextlib.contextmanager
    def _frozen_particles(self):
        """The score graph also touches the distribution-function parameters, whose .grad the flow
        loss must not accumulate into. backward(inputs=...) cannot fence that off: madspace's
        backward writes the flow's own .grad from outside the torch graph, so restricting the
        inputs leaves the flow with no gradient at all. Freeze the particles for the sweep instead."""
        frozen = [
            p
            for particle in self.sampler.term.particles
            for p in particle.parameters()
            if p.requires_grad
        ]
        for p in frozen:
            p.requires_grad_(False)
        try:
            yield
        finally:
            for p in frozen:
                p.requires_grad_(True)


# --------------------------------------------------------------------------- per-term sampler


@dataclass(frozen=True)
class FlowedDraw:
    """What the flow substitutes for a plain free-leg draw in CollisionTerm.sample_phase_space."""

    ys: list  # per free leg: flowed momentum
    angles: list  # per free leg: (phi, theta, base angle density)
    randoms: torch.Tensor  # the flowed final-state randoms
    factors: list  # per free leg: exp(ld_to + ld_from), the unit-map Jacobian pair
    det: torch.Tensor  # the flow's own volume change, masked


class MadnisSampler:
    """One CollisionTerm's MadNIS flow: build, sample through, score, train.

    `term.madnis is None` is the plain path; the flow is built lazily (MadnisFlows.build) because its
    condition width is only known once the particles carry the march's control points."""

    def __init__(self, term, cfg, device, state=None, seed_index=0):
        # `state` (warm start) replaces the fresh parameters. `seed_index` is this term's position in
        # its bath: the RNG seed must be reproducible from init_seed alone, so it cannot ride the
        # process-global flow counter below (which only keeps madspace prefixes unique in a Context).
        self.term = term
        self.layout = FlowLayout.of(term)
        self.dim = self.layout.dim
        self.march_updates = bool(cfg.training.march_updates)
        self.stash = None
        # (Ns,1) 2*E1*H handed down by the step term (see MadnisFlows.set_train_denom). Set on the
        # first step-term call and never cleared, so a later breakdown-only call reuses it.
        self.train_denom = None

        ctx = phasespace.context(device)
        self.condition = FlowCondition(term)
        flow = Flow(
            input_dim=self.dim,
            condition_dim=self.condition.dim,
            prefix=f"flow{next(_flow_counter)}_",
            bin_count=cfg.bin_count,
            subnet_hidden_dim=cfg.subnet_hidden_dim,
            subnet_layers=cfg.subnet_layers,
            invert_spline=False,  # the analytic RQS inverse: sampling runs the forward direction,
            # score() the inverse one
        )
        flow.initialize_globals(ctx)
        self.flow_fwd = FunctionModule(flow.forward_function(), context=ctx)
        self.flow_inv = FunctionModule(flow.inverse_function(), context=ctx)
        # dedicated generator: training subsample draw stays off the global RNG stream. Seeded
        # HERE (not in the reinit below) so a warm-started flow gets the same stream as a fresh one.
        self.rng = torch.Generator(device=device)
        if cfg.training.init_seed is not None:
            self.rng.manual_seed(cfg.training.init_seed + seed_index)
        n_params = sum(p.numel() for p in self.flow_fwd.parameters())
        LOGGER.info(
            f"MadNIS flow for {term!r}: D={self.dim}, cond={self.condition!r}, params={n_params}"
        )

        self.trainer = FlowTrainer(self, cfg.loss, cfg.training) if cfg.training.enabled else None
        if state is not None:
            self._load(state)  # replaces BOTH the madspace init and the seeded reinit
        elif cfg.training.init_seed is not None:
            self._reinit_seeded()

    # --- parameters and state ------------------------------------------------------------------

    def _reinit_seeded(self):
        # seeded redraw of the (madspace-unseeded) hidden-layer weights for reproducibility;
        # zero-init output layers (std == 0) keep identity-at-init
        with torch.no_grad():
            for t in self.flow_fwd.global_params.values():
                std = t.std(unbiased=False) if t.numel() > 1 else t.abs().max()
                t.copy_(
                    torch.randn(t.shape, generator=self.rng, dtype=t.dtype, device=t.device) * std
                )

    def parameters(self):
        """The flow's parameters as an iterable, for a torch optimizer."""
        return self.flow_inv.parameters()

    def state_dict(self):
        """The flow parameters, keyed without the build-order `flowN_:` prefix. `flow_inv` shares
        storage with `flow_fwd`, so one copy serves both."""
        return {_param_key(k): v.detach().clone() for k, v in self.flow_fwd.global_params.items()}

    def _load(self, state):
        term, gp = self.term, self.flow_fwd.global_params
        by_key = {_param_key(k): k for k in gp}
        if set(state) != set(by_key):
            raise ValueError(
                f"madnis flow state for {term!r} does not match this flow's parameters (missing "
                f"{sorted(set(by_key) - set(state))}, extra {sorted(set(state) - set(by_key))})"
            )
        with torch.no_grad():
            for key, tensor in state.items():
                param = gp[by_key[key]]
                if tuple(tensor.shape) != tuple(param.shape):
                    raise ValueError(
                        f"madnis flow state shape mismatch for {term!r}.{key}: "
                        f"{tuple(tensor.shape)} vs {tuple(param.shape)} -- a different condition set "
                        f"(now {self.condition!r}) or phase-space dimension (now D={self.dim})"
                    )
                param.copy_(tensor.to(param.device, param.dtype))
        LOGGER.info(f"Loaded MadNIS flow parameters for {term!r}")

    # --- sampling ------------------------------------------------------------------------------

    def transform(self, y1, ys, angles, log_probs, randoms, for_training):
        """Push a free-leg draw through the flow and map it back (see FlowLayout for the columns).

        The importance weight gains exp(ld_to+ld_from) per leg and det overall; an identity flow
        reproduces the plain path. Arms the training stash unless the caller opted out."""
        term, lay = self.term, self.layout
        i_rest = term.idxs_in[1:]
        base_shape = ys[0].shape  # (Ns, N)

        u_cols, ld_to = [], []
        for j, (idx, y_k, (phi_k, theta_k, _)) in enumerate(zip(i_rest, ys, angles, strict=True)):
            u_yk, ld_to_k = term.particles[idx].map_to_unit(y_k)
            ld_to.append(ld_to_k)
            u_cols += [u_yk, (theta_k.cos() + 1) / 2]
            if lay.dphi[j] is not None:  # leg 0's azimuth is the gauge angle: never flowed
                u_cols.append(phi_k / (2 * math.pi))
        u = torch.cat([torch.stack(u_cols, dim=-1), randoms], dim=-1)  # (Ns, N, D)

        # the flow sees one condition per row of the (Ns*N, D) grid, so repeat the per-outer-row
        # condition over the inner-MC axis
        cond = self.condition.columns(y1)
        cond_grid = (
            cond.unsqueeze(1).expand(*base_shape, cond.shape[-1]).reshape(-1, cond.shape[-1])
        )
        v_flat, det_flat = phasespace.apply_function(
            self.flow_fwd, u.reshape(-1, self.dim), cond_grid
        )
        v = v_flat.view(u.shape)
        det = det_flat.view(base_shape)
        # mirror det_out's masking: a non-finite or underflowed flow det zeroes the row's weight
        # instead of poisoning the inner-MC mean (its inf log q is dropped by FlowTrainer's row guard)
        det = torch.where(torch.isfinite(det) & (det > term.tiny), det, torch.zeros_like(det))

        ys_out, angles_out, factors = [], [], []
        for j, idx in enumerate(i_rest):
            y_kp, ld_from_k = term.particles[idx].map_from_unit(v[..., lay.y[j]])
            theta_k = torch.arccos((2 * v[..., lay.costheta[j]] - 1).clamp(-1.0, 1.0))
            # the gauge azimuth bypasses the flow, so it keeps its drawn value
            phi_k = angles[j][0] if lay.dphi[j] is None else 2 * math.pi * v[..., lay.dphi[j]]
            ys_out.append(y_kp)
            # angle prob stays the uniform BASE density; the flow's own volume change is det
            angles_out.append((phi_k, theta_k, 1 / (4 * math.pi)))
            factors.append((ld_to[j] + ld_from_k).exp())

        if self.trainer is not None and for_training:
            self._arm(y1, base_shape, v, det, log_probs, ld_to, cond_grid)
        return FlowedDraw(ys_out, angles_out, v[..., lay.randoms], factors, det)

    def _arm(self, y1, base_shape, v, det, log_probs, ld_to, cond_grid):
        """Stash the whole flattened draw; finish_stash resamples the minibatch once the integrand
        is known (the only place it is)."""
        # log q(v): base cube density (log_prob - ld_to per y-dim; uniform elsewhere) minus log det
        log_q = -det.log()
        for log_prob_k, ld_to_k in zip(log_probs, ld_to, strict=True):
            log_q = log_q + (log_prob_k - ld_to_k)
        # each outer row's DELIVERABLE weight w(y1)/(q(y1)*2*E1*H) -- exactly the factor the march's
        # estimator and the paper sigma_bar put on this row's inner samples. `train_denom` hands down
        # the step term's own 2*E1*H; unset (direct collision_contribution callers, no C/H context)
        # the weight is w/q alone. Training with it spends the flow's capacity where the answer is
        # made.
        term = self.term
        p_obs = term.particles[term.idxs_in[0]]
        y1_flat = y1.reshape(-1)
        with torch.no_grad():  # an importance weight is DATA, never differentiated
            q_outer = p_obs.outer_log_prob(y1_flat).exp().clamp(min=term.tiny)
            row_weight = p_obs.g_weight(y1_flat) / q_outer
            if self.train_denom is not None:
                row_weight = row_weight / self.train_denom.reshape(-1)
        self.stash = ArmedStash(
            v.reshape(-1, self.dim).detach(),
            log_q.reshape(-1).detach(),
            cond_grid,
            base_shape,
            row_weight,
        )

    # --- scoring -------------------------------------------------------------------------------

    @contextlib.contextmanager
    def i_rest_prepared(self, row):
        """Temporarily re-prepare each i_rest particle so its state broadcasts against a flat
        (n_train, D) training subsample, which mixes outer rows. `row` is the outer row each
        subsample row came from: with no control points every row shares one state, so narrowing to
        size 1 broadcasts (the cheap path); a condition-conditional march has one state PER row and
        gathers them. `row=None` leaves the state alone. Restores on exit; not re-entrant."""
        if row is None:
            yield
            return
        particles = self.term.particles
        idxs = sorted(set(self.term.idxs_in[1:]))
        saved = [(i, particles[i].condition) for i in idxs]
        # the prepared state is DATA for the score (never differentiated); keeping it off the tape
        # also keeps a grad-enabled caller from writing .grad into the distribution function
        with torch.no_grad():
            for i, condition in saved:
                particles[i].prepare(condition[:1] if condition.shape[-1] == 0 else condition[row])
        try:
            yield
        finally:
            with torch.no_grad():
                for i, condition in saved:
                    particles[i].prepare(condition)

    def score(self, v, cond, row=None):
        """log q(v) under the current flow + current particle proposals, for the MadNIS loss
        (arXiv:2212.06172). Differentiable w.r.t. the flow parameters (Adam trains through it).

        v: post-flow unit-cube points, cond: the matching condition rows, `row`: the outer row each
        came from (re-prepares the i_rest particles to match; None leaves them alone). For fresh v
        from transform() the result equals the stashed log_q -- the score identity."""
        u_flat, det_flat = phasespace.apply_function(
            self.flow_inv, v.reshape(-1, self.dim), cond.reshape(-1, self.condition.dim)
        )
        u = u_flat.view(v.shape)
        log_q = det_flat.log().view(v.shape[:-1])  # |du/dv| = 1/det_fwd
        term = self.term
        with self.i_rest_prepared(row):  # angle and final dims are uniform-base and contribute 0
            for j, idx in enumerate(term.idxs_in[1:]):
                # FlowLayout, not a stride: the gauge azimuth is absent from the flow's columns
                y_base, ld_from_k = term.particles[idx].map_from_unit(u[..., self.layout.y[j]])
                log_q = log_q + term.particles[idx].partner_log_prob(y_base) + ld_from_k
        return log_q

    # --- training ------------------------------------------------------------------------------

    def finish_stash(self, integrand):
        """Rewrite transform()'s ArmedStash as the TrainStash FlowTrainer.step consumes:
        IMPORTANCE-RESAMPLE the minibatch with p ~ c and hand the trainer uniform rows (hat_w = +-1).

        Identical in expectation to weighting a uniform subsample by c, but the deliverable weight's
        spread rides in the row SELECTION instead of starving the batch -- and for the variance loss
        p ~ c is exactly zero-variance at arm time (the draw came from the current flow, so
        exp(log_q_bar-log_g) = 1). Every collision_contribution override must call this."""
        if not isinstance(self.stash, ArmedStash):
            return
        s, trainer = self.stash, self.trainer
        self.stash = None  # a degenerate draw (no c mass) leaves no stash to train on
        if trainer is None:  # armed without a trainer (contract tests): nothing to resample FOR
            return
        with torch.no_grad():
            weighted = (s.row_weight.reshape(-1, 1) * integrand.detach()).reshape(-1)
            ok = torch.isfinite(weighted) & torch.isfinite(s.log_q) & torch.isfinite(s.v).all(-1)
            weighted = torch.where(ok, weighted, torch.zeros_like(weighted))
            # scale-free: c only sets a LAW, and the row weight carries 1/H which can be huge
            weighted = weighted / weighted.abs().amax().clamp(min=self.term.tiny)
            c = trainer.regression_weight(weighted)
            total = float(c.sum())
            if not math.isfinite(total) or total <= 0.0:
                return
            pool_ess = total**2 / (float(c.square().sum()) * c.numel())
            n_train = trainer.train_size(c.numel())
            # with replacement: duplicates are the faithful representation of a concentrated c
            idx = torch.multinomial(c, n_train, replacement=True, generator=self.rng)
            self.stash = TrainStash(
                s.v[idx],
                s.log_q[idx],
                s.cond[idx],
                # the OUTER sample each training row came from: its condition, and (in a
                # condition-conditional march) the control point its i_rest particles need
                row=idx // s.base_shape[1],
                hat_w=weighted[idx].sign(),  # c[idx] > 0 guarantees +-1
                pool_ess=pool_ess,
            )


# --------------------------------------------------------------------------- per-bath control


class MadnisFlows:
    """One Bath's MadNIS control surface: config, warm-start state, and the per-process samplers.

    Always present on a Bath; `enabled` is False when the config is off or absent, and then every
    method here is inert."""

    def __init__(self, bath, cfg):
        self.bath = bath
        self.cfg = cfg if (cfg and cfg.enabled) else None
        self._state = {}  # warm-start flow params, applied at lazy build time
        if self.cfg is not None and get_world_size() != 1:
            raise ValueError(
                "MadNIS flow needs synced params across ranks (not yet); run single-process"
            )

    @property
    def enabled(self) -> bool:
        return self.cfg is not None

    def _by_key(self):
        return zip(self.bath.process_keys(), self.bath.process_list, strict=True)

    def build(self, device):
        """Build every process's flow once, serially (two Flows may not share a Context prefix)."""
        if self.cfg is None:
            return
        for i, (key, proc) in enumerate(self._by_key()):
            proc._init_madnis(device, self.cfg, state=self._state.get(key), seed_index=i)

    def trainers(self, device):
        """Active FlowTrainers, building the flows if this is the first touch. The pretrain phase
        needs them BEFORE its first collision call (train_fraction override)."""
        self.build(device)
        return [
            p.madnis.trainer
            for p in self.bath.process_list
            if p.madnis is not None and p.madnis.trainer is not None
        ]

    def set_train_denom(self, procs, denom):
        """Hand down the step term's own 2*E1*H, so a training row weight carries the SAME factor
        the deliverable does and the two can never diverge."""
        for proc in procs:
            if proc.madnis is not None:
                proc.madnis.train_denom = denom

    def state_dict(self):
        """Flow parameters per process, keyed by `Bath.process_keys`, for _save_state."""
        return {key: p.madnis.state_dict() for key, p in self._by_key() if p.madnis is not None}

    def load_state(self, state):
        """Stash a state_dict for the lazy flow build to apply (warm start); it then skips the
        seeded reinit."""
        self._state = dict(state or {})

    def training_step(self, during_march=False):
        """One online update per process with an active trainer, consuming the stash its last
        collision_contribution left. Needs grad, so not @no_grad. `during_march` marks the stepper's
        in-march call: processes with training.march_updates=false drop their stash there (flow
        frozen after pretrain, sampling only)."""
        diagnostics = {}
        for key, proc in self._by_key():
            m = proc.madnis
            if m is None or m.trainer is None or m.stash is None:
                continue
            if isinstance(m.stash, ArmedStash):
                raise RuntimeError(
                    f"{key}: collision_contribution left an armed stash -- its override must call "
                    "madnis.finish_stash(integrand) before returning"
                )
            if during_march and not m.march_updates:
                m.stash = None
                continue
            diagnostics[key] = m.trainer.step(m.stash)
            m.stash = None
        return diagnostics
