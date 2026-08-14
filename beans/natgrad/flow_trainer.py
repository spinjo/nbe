"""Online training of a CollisionTerm's MadNIS flow: Adam on the variance or forward-KL loss.

A natural-gradient mode lived here too and lost every measured comparison; it is archived, with the
torch flow mirror its per-sample scores needed, in parked/madnis_natgrad.py.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass

import torch

_TINY = torch.finfo(torch.float64).tiny  # denominator / degeneracy floor for the scalar meters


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
    """What `FlowTrainer.step` consumes (built by `_finish_train_stash`).

    Rows are IMPORTANCE-RESAMPLED from the full draw with p ~ c (c = the loss's own regression
    weight, (a*hat_w)^2 for variance and |a*hat_w| for kl, a = the deliverable row weight), taken at
    UNIFORM weight (hat_w = +-1) -- identical in expectation to weighting a uniform subsample by c,
    but the weight spread rides in the row SELECTION instead of starving the batch.
    `pool_ess` is the Kish fraction of c over the whole (Ns*N) pool -- the honest concentration
    meter, reported as the `ess` diagnostic."""

    v: torch.Tensor
    log_q: torch.Tensor
    cond: torch.Tensor | None
    row: torch.Tensor  # (n_train,) outer row each training row came from
    hat_w: torch.Tensor  # (n_train,) +-1 after resampling (hand-built stashes may carry weights)
    pool_ess: float = float("nan")  # Kish fraction of c over the pool; nan -> compute from c
    idx: torch.Tensor | None = None  # (n_train,) flat pool index of each row (diagnostics/tests)


class FlowTrainer:
    """Per-CollisionTerm MadNIS flow trainer: Adam on the 'variance' or 'kl' loss.

    Trainer state is NOT checkpointed: `Bath.madnis_state_dict` persists the flow's global_params
    only, so a warm start resets Adam's moments (deliberately carried across steps) to their config
    values.
    """

    def __init__(self, term, loss, training_cfg):
        if loss not in ("variance", "kl"):
            raise ValueError(f"madnis loss must be variance|kl, got {loss!r}")
        self.term = term
        self.loss_name = loss
        self.mode = training_cfg.mode
        if self.mode != "gd":
            raise ValueError(f"madnis training.mode must be gd, got {self.mode!r}")
        self.train_fraction = training_cfg.train_fraction
        if not 0.0 < self.train_fraction <= 1.0:
            raise ValueError(
                f"madnis training.train_fraction={self.train_fraction} must be in (0, 1] -- it is "
                "the share of the (batchsize*nsamples) collision pool each update trains on"
            )
        self.lr = training_cfg.lr
        if self.lr > 0.1:
            raise ValueError(
                f"madnis training.lr={self.lr} is far too large for Adam; pass an explicit small "
                "lr, e.g. ~1e-3"
            )
        self.optimizer = torch.optim.Adam(term.flow_parameters(), lr=self.lr)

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

    _DIAG_KEYS = ("loss_pre", "loss_post", "gnorm", "step_scale", "ess")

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
        return min(pool, max(2, int(round(self.train_fraction * pool))))

    @staticmethod
    def _drop_bad_rows(v, log_q_bar, cond, row, hat_w):
        """Mask out non-finite rows. A det_flow underflow (log q = inf) or a blown flow (NaN v) must
        never reach backward/Adam -- one such row poisons theta permanently. Returns None when
        fewer than 2 rows survive."""
        ok = torch.isfinite(hat_w) & torch.isfinite(log_q_bar) & torch.isfinite(v).all(dim=-1)
        if bool(ok.all()):
            return v, log_q_bar, cond, row, hat_w
        if int(ok.sum()) < 2:
            return None
        return v[ok], log_q_bar[ok], (None if cond is None else cond[ok]), row[ok], hat_w[ok]

    def step(self, stash):
        """stash = the CollisionTerm's TrainStash (row-normalized already). Returns a diagnostics
        dict, or None if the batch is degenerate (skipped)."""
        if not isinstance(stash, TrainStash):  # armed: an override skipped _finish_train_stash
            raise RuntimeError(
                "madnis training stash was armed but never finished -- the CollisionTerm's "
                "collision_contribution override must call _finish_train_stash"
            )
        rows = self._drop_bad_rows(stash.v, stash.log_q, stash.cond, stash.row, stash.hat_w)
        if rows is None:
            return None
        v, log_q_bar, cond, row, hat_w = rows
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
        return self._step_gd(v, cond, row, c, log_q_bar, ess)

    @contextlib.contextmanager
    def _frozen_particles(self):
        """The score graph also touches the distribution-function parameters, whose .grad the flow
        loss must not accumulate into. backward(inputs=...) cannot fence that off: madspace's
        backward writes the flow's own .grad from outside the torch graph, so restricting the
        inputs leaves the flow with no gradient at all. Freeze the particles for the sweep instead."""
        frozen = [
            p for particle in self.term.particles for p in particle.parameters() if p.requires_grad
        ]
        for p in frozen:
            p.requires_grad_(False)
        try:
            yield
        finally:
            for p in frozen:
                p.requires_grad_(True)

    def _step_gd(self, v, cond, row, c, log_q_bar, ess):
        params = self.optimizer.param_groups[0]["params"]
        with torch.enable_grad(), self._frozen_particles():
            log_g = self.term.get_madnis_score(v, cond, row)
            loss = self._loss(log_g, c, log_q_bar)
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
            post = float(self._loss(self.term.get_madnis_score(v, cond, row), c, log_q_bar))
        return self._diagnostics(
            loss_pre=float(loss.detach()),
            loss_post=post,
            gnorm=gnorm,
            step_scale=self.lr,
            ess=ess,
        )
