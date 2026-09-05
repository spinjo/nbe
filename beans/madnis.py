"""MadNIS importance sampler for the collision integral."""

from __future__ import annotations

import contextlib
import itertools
import math
from dataclasses import dataclass

import torch
from madspace import Flow, default_context, default_cuda_context
from madspace.torch import FunctionModule

from beans import phasespace
from beans.distributed import get_world_size
from beans.logger import LOGGER

# two Flows sharing a prefix in one Context is a ValueError
_flow_counter = itertools.count()


def _param_key(name):
    # drop the build-order-dependent flowN_: prefix so saved params reload under any index
    return name.split(":", 1)[1]


@dataclass(frozen=True)
class FlowLayout:
    """Which flow column carries which integration variable. The first free leg's azimuth is the
    gauge angle about the pinned observed leg: drawn, never flowed."""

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


class FlowCondition:
    """One flow's condition columns, frozen at build time: y1 then the march's control points."""

    def __init__(self, term):
        # the incoming leg whose y1 is the outer variable (see Bath.process_list_by_particle)
        self.particle = term.particles[term.idxs_in[0]]
        # madspace freezes condition_dim at build time, so an unprepared particle cannot mean
        # "no condition columns"
        if self.particle.condition is None:
            raise RuntimeError(f"madnis flow for {term!r} built before prepare() -- prepare first")
        self.n_condition = int(self.particle.condition.shape[-1])
        self.dim = 1 + self.n_condition

    def __repr__(self):
        return f"[y1:1,condition:{self.n_condition}]"

    def columns(self, y1):
        """(Ns, dim) condition rows for this outer batch."""
        y1 = y1.reshape(-1, 1)
        p = self.particle
        # map_to_unit's own z = y^2/(E+m)/T on a bounded log scale, with T read live like the map
        # itself, so a learned-T species tracks its drift along the march
        mass = p.mass.view(-1, 1)
        temperature = p.get_temperature().view(-1, 1)
        z = y1**2 / (p.get_energy(y1) + mass).clamp(min=p.tiny) / temperature
        cols = torch.tanh(0.5 * z.clamp(min=torch.finfo(z.dtype).tiny).log())
        if self.n_condition:
            c = p.condition
            # a (1, condition_dim) state broadcasts against an Ns-point grid (particle._pad_like)
            cols = torch.cat([cols, c if c.shape[0] != 1 else c.expand(y1.shape[0], -1)], dim=-1)
        return cols


@dataclass(frozen=True)
class ArmedStash:
    """What MadnisSampler.transform leaves behind: the full flattened draw plus each outer row's
    deliverable weight."""

    v: torch.Tensor  # (Ns*N, D) post-flow points, the whole grid
    log_q: torch.Tensor  # (Ns*N,) log q of the draw
    cond: torch.Tensor  # (Ns*N, K) flow condition of each row
    base_shape: tuple  # (Ns, N)
    row_weight: torch.Tensor  # (Ns,) deliverable weight w(y)/(q(y)*2*E1*H) of each outer row


@dataclass(frozen=True)
class TrainStash:
    """What FlowTrainer.step consumes: rows importance-resampled from the full draw with p ~ c,
    handed on at uniform weight."""

    v: torch.Tensor
    log_q: torch.Tensor
    cond: torch.Tensor
    row: torch.Tensor  # (n_train,) outer row each training row came from
    hat_w: torch.Tensor  # (n_train,) +-1 after resampling
    pool_ess: float  # Kish fraction of c over the whole (Ns*N) pool, reported as the ess meter


class FlowTrainer:
    """One flow's online trainer: Adam on the variance or kl loss. Trainer state is not
    checkpointed, so a warm start restarts Adam from zeroed moments."""

    def __init__(self, sampler, loss, training_cfg):
        if loss not in ("variance", "kl"):
            raise ValueError(f"madnis loss must be variance|kl, got {loss!r}")
        self.sampler = sampler
        self.loss_name = loss
        self.train_nsamples = int(training_cfg.train_nsamples)
        if self.train_nsamples < 1:
            raise ValueError(f"madnis training.train_nsamples={self.train_nsamples} must be >= 1")
        self.optimizer = torch.optim.Adam(sampler.parameters(), lr=training_cfg.lr)

    def regression_weight(self, w):
        """c, the loss's own weight of a row whose deliverable weight is w."""
        return w.abs() if self.loss_name == "kl" else w.square()

    def _loss(self, log_g, c, log_q_bar):
        rows = -(c * log_g) if self.loss_name == "kl" else c * (log_q_bar - log_g).exp()
        return rows.mean()

    def train_size(self, base_shape):
        """train_nsamples inner samples per outer row, a cut fixed as collision.nsamples moves."""
        n_outer, n_inner = base_shape
        return min(n_outer * n_inner, max(2, n_outer * self.train_nsamples))

    def _host_step_state(self):
        """Re-host Adam's step counter on CPU: set_default_device(cuda) allocates it on the GPU,
        where torch does not expect it."""
        for st in self.optimizer.state.values():
            if isinstance(st.get("step"), torch.Tensor) and st["step"].is_cuda:
                st["step"] = st["step"].cpu()

    def step(self, stash):
        """One Adam update off a TrainStash; None if the batch was degenerate and skipped."""
        v, log_q_bar, cond, row = stash.v, stash.log_q, stash.cond, stash.row
        c = self.regression_weight(stash.hat_w)
        with torch.enable_grad(), self._frozen_particles():
            # v mixes the outer batch and inner MC axes, so the score needs each row's outer row
            loss = self._loss(self.sampler.score(v, cond, row), c, log_q_bar)
            if not math.isfinite(float(loss.detach())):
                return None  # Adam has no reject path: a non-finite loss must not reach it
            self.optimizer.zero_grad()
            loss.backward()
            # one stacked fetch, not one float() per parameter tensor
            sqs = [p.grad.pow(2).sum() for p in self.sampler.parameters() if p.grad is not None]
            gnorm = math.sqrt(sum(torch.stack(sqs).tolist()) if sqs else 0.0)
            if not math.isfinite(gnorm):  # finite loss, non-finite grad (0*inf in backward)
                self.optimizer.zero_grad()
                return None
            self.optimizer.step()
            self._host_step_state()
        # loss_pre is mean(c) under the variance loss, so only the post-step re-score informs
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
        """Keep the flow loss out of the distribution-function gradients. backward(inputs=...)
        cannot: madspace writes the flow's .grad from outside the graph, so it would get none."""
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


@dataclass(frozen=True)
class FlowedDraw:
    """What the flow substitutes for a plain free-leg draw in CollisionTerm.sample_phase_space."""

    ys: list  # per free leg: flowed momentum
    angles: list  # per free leg: (phi, theta)
    randoms: torch.Tensor  # the flowed final-state randoms
    factors: list  # per free leg: exp(ld_to + ld_from), the unit-map Jacobian pair
    det: torch.Tensor  # the flow's own volume change, masked


class MadnisSampler:
    """One CollisionTerm's MadNIS flow: build, sample through, score, train. Built lazily, once the
    particles carry the control points."""

    def __init__(self, term, cfg, device, state=None, seed_index=0):
        # seed_index is this term's position in its bath: the seed must be reproducible from
        # init_seed alone, not from the process-global flow counter
        self.term = term
        self.layout = FlowLayout.of(term)
        self.dim = self.layout.dim
        self.stash = None
        self.train_denom = None  # (Ns,1) 2*E1*H, handed down before every training draw

        ctx = default_cuda_context() if device.type == "cuda" else default_context()
        self.condition = FlowCondition(term)
        flow = Flow(
            input_dim=self.dim,
            condition_dim=self.condition.dim,
            prefix=f"flow{next(_flow_counter)}_",
            bin_count=cfg.bin_count,
            subnet_hidden_dim=cfg.subnet_hidden_dim,
            subnet_layers=cfg.subnet_layers,
            invert_spline=False,  # analytic RQS inverse: sampling is forward, score() inverse
        )
        flow.initialize_globals(ctx)
        self.flow_fwd = FunctionModule(flow.forward_function(), context=ctx)
        self.flow_inv = FunctionModule(flow.inverse_function(), context=ctx)
        # seeded here, not in the reinit below, so a warm-started flow gets the same stream
        self.rng = torch.Generator(device=device)
        if cfg.training.init_seed is not None:
            self.rng.manual_seed(cfg.training.init_seed + seed_index)
        n_params = sum(p.numel() for p in self.flow_fwd.parameters())
        LOGGER.info(
            f"MadNIS flow for {term!r}: D={self.dim}, cond={self.condition!r}, params={n_params}"
        )

        self.trainer = FlowTrainer(self, cfg.loss, cfg.training) if cfg.training.enabled else None
        if state is not None:
            self._load(state)  # replaces both the madspace init and the seeded reinit
        elif cfg.training.init_seed is not None:
            self._reinit_seeded()

    def _reinit_seeded(self):
        # seeded redraw of the madspace-unseeded hidden layers; std == 0 keeps the zero-init output
        # layers at identity
        with torch.no_grad():
            for t in self.flow_fwd.global_params.values():
                std = t.std(unbiased=False) if t.numel() > 1 else t.abs().max()
                t.copy_(
                    torch.randn(t.shape, generator=self.rng, dtype=t.dtype, device=t.device) * std
                )

    def parameters(self):
        # score() differentiates through flow_inv; flow_fwd's Parameters share their storage
        return self.flow_inv.parameters()

    def state_dict(self):
        """The flow parameters, keyed without the build-order prefix (fwd and inv share storage)."""
        return {_param_key(k): v.detach().clone() for k, v in self.flow_fwd.global_params.items()}

    def _load(self, state):
        params = {_param_key(k): v for k, v in self.flow_fwd.global_params.items()}
        if {k: v.shape for k, v in state.items()} != {k: v.shape for k, v in params.items()}:
            raise ValueError(
                f"madnis flow state for {self.term!r} does not match this flow at "
                f"cond={self.condition!r}, D={self.dim}"
            )
        with torch.no_grad():
            for key, param in params.items():
                param.copy_(state[key].to(param.device, param.dtype))
        LOGGER.info(f"Loaded MadNIS flow parameters for {self.term!r}")

    def transform(self, y1, ys, angles, log_probs, randoms, for_training):
        """Push a free-leg draw through the flow; an identity flow reproduces the plain path."""
        term, lay = self.term, self.layout
        i_rest = term.idxs_in[1:]
        base_shape = ys[0].shape  # (Ns, N)

        u_cols, ld_to = [], []
        for j, (idx, y_k, (phi_k, theta_k)) in enumerate(zip(i_rest, ys, angles, strict=True)):
            u_yk, ld_to_k = term.particles[idx].map_to_unit(y_k)
            ld_to.append(ld_to_k)
            u_cols += [u_yk, (theta_k.cos() + 1) / 2]
            if lay.dphi[j] is not None:
                u_cols.append(phi_k / (2 * math.pi))
        u = torch.cat([torch.stack(u_cols, dim=-1), randoms], dim=-1)  # (Ns, N, D)

        # the flow sees one condition per row of the (Ns*N, D) grid, so repeat over the inner axis
        cond = self.condition.columns(y1)
        cond_grid = cond.unsqueeze(1).expand(*base_shape, -1).reshape(-1, cond.shape[-1])
        v_flat, det_flat = phasespace.apply_function(
            self.flow_fwd, u.reshape(-1, self.dim), cond_grid
        )
        v = v_flat.view(u.shape)
        det = det_flat.view(base_shape)
        # mirror det_out's masking: a bad det zeroes the row instead of poisoning the inner-MC mean
        det = torch.where(torch.isfinite(det) & (det > term.tiny), det, torch.zeros_like(det))

        ys_out, angles_out, factors = [], [], []
        for j, idx in enumerate(i_rest):
            y_kp, ld_from_k = term.particles[idx].map_from_unit(v[..., lay.y[j]])
            theta_k = torch.arccos((2 * v[..., lay.costheta[j]] - 1).clamp(-1.0, 1.0))
            phi_k = angles[j][0] if lay.dphi[j] is None else 2 * math.pi * v[..., lay.dphi[j]]
            ys_out.append(y_kp)
            # the flow's reshaping of the angles rides in det, so their density stays uniform
            angles_out.append((phi_k, theta_k))
            factors.append((ld_to[j] + ld_from_k).exp())

        if self.trainer is not None and for_training:
            self._arm(y1, base_shape, v, det, log_probs, ld_to, cond_grid)
        return FlowedDraw(ys_out, angles_out, v[..., lay.randoms], factors, det)

    def _arm(self, y1, base_shape, v, det, log_probs, ld_to, cond_grid):
        """Stash the whole flattened draw; finish_stash resamples it once the integrand is known."""
        # log q(v): base cube density (log_prob - ld_to per y-dim; uniform elsewhere) minus log det
        log_q = -det.log()
        for log_prob_k, ld_to_k in zip(log_probs, ld_to, strict=True):
            log_q = log_q + (log_prob_k - ld_to_k)
        # the march estimator's own row weight w/(q*2*E1*H), so training weights rows as it does
        p_obs = self.condition.particle
        y1_flat = y1.reshape(-1)
        with torch.no_grad():  # an importance weight is data, never differentiated
            q_outer = p_obs.outer_log_prob(y1_flat).exp().clamp(min=self.term.tiny)
            row_weight = p_obs.g_weight(y1_flat) / q_outer / self.train_denom.reshape(-1)
        self.stash = ArmedStash(
            v.reshape(-1, self.dim).detach(),
            log_q.reshape(-1).detach(),
            cond_grid,
            base_shape,
            row_weight,
        )

    @contextlib.contextmanager
    def i_rest_prepared(self, row):
        """Re-prepare each i_rest particle so its state broadcasts against a flat training
        subsample, which mixes outer rows. row=None leaves it alone; restores on exit."""
        if row is None:
            yield
            return
        particles = self.term.particles
        idxs = sorted(set(self.term.idxs_in[1:]))
        saved = [(i, particles[i].condition) for i in idxs]
        # the prepared state is data for the score, and off the tape it cannot take a caller's .grad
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
        """log q(v) under the current flow and particle proposals (arXiv:2212.06172), differentiable
        in the flow parameters. For fresh v out of transform() this equals the stashed log_q."""
        u_flat, det_flat = phasespace.apply_function(
            self.flow_inv, v.reshape(-1, self.dim), cond.reshape(-1, self.condition.dim)
        )
        u = u_flat.view(v.shape)
        log_q = det_flat.log().view(v.shape[:-1])  # |du/dv| = 1/det_fwd
        term = self.term
        with self.i_rest_prepared(row):  # angle and final dims are uniform-base and contribute 0
            for j, idx in enumerate(term.idxs_in[1:]):
                y_base, ld_from_k = term.particles[idx].map_from_unit(u[..., self.layout.y[j]])
                log_q = log_q + term.particles[idx].partner_log_prob(y_base) + ld_from_k
        return log_q

    def finish_stash(self, integrand):
        """ArmedStash -> TrainStash: resample with p ~ c and hand the trainer uniform +-1 rows."""
        if not isinstance(self.stash, ArmedStash):
            return
        s, trainer = self.stash, self.trainer
        self.stash = None  # a degenerate draw (no c mass) leaves no stash to train on
        if trainer is None:  # armed without a trainer: nothing to resample for
            return
        with torch.no_grad():
            weighted = (s.row_weight.reshape(-1, 1) * integrand.detach()).reshape(-1)
            ok = torch.isfinite(weighted) & torch.isfinite(s.log_q) & torch.isfinite(s.v).all(-1)
            weighted = torch.where(ok, weighted, torch.zeros_like(weighted))
            # scale-free: c only sets a law, and the row weight carries 1/H which can be huge
            weighted = weighted / weighted.abs().amax().clamp(min=self.term.tiny)
            c = trainer.regression_weight(weighted)
            total = float(c.sum())
            if not math.isfinite(total) or total <= 0.0:
                return
            pool_ess = total**2 / (float(c.square().sum()) * c.numel())
            n_train = trainer.train_size(s.base_shape)
            # with replacement: duplicates are the faithful representation of a concentrated c
            idx = torch.multinomial(c, n_train, replacement=True, generator=self.rng)
            self.stash = TrainStash(
                s.v[idx],
                s.log_q[idx],
                s.cond[idx],
                row=idx // s.base_shape[1],
                hat_w=weighted[idx].sign(),  # c[idx] > 0 guarantees +-1
                pool_ess=pool_ess,
            )


class MadnisFlows:
    """One Bath's MadNIS control surface: config, warm-start state, and the per-process samplers.
    Always present on a Bath; every method is inert while enabled is False."""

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
        """Active FlowTrainers, building the flows on first touch, as pretrain's call needs."""
        self.build(device)
        return [
            p.madnis.trainer
            for p in self.bath.process_list
            if p.madnis is not None and p.madnis.trainer is not None
        ]

    def set_train_denom(self, procs, denom):
        """Hand down the step term's 2*E1*H, so a training row weight matches the deliverable."""
        for proc in procs:
            if proc.madnis is not None:
                proc.madnis.train_denom = denom

    def state_dict(self):
        """Flow parameters per process, keyed by Bath.process_keys, for _save_state."""
        return {key: p.madnis.state_dict() for key, p in self._by_key() if p.madnis is not None}

    def load_state(self, state):
        """Stash a state_dict for the lazy flow build to apply; it then skips the seeded reinit."""
        self._state = dict(state or {})

    def training_step(self):
        """One online update per process with an active trainer, consuming the stash its last
        collision_contribution left. Needs grad, so not @no_grad."""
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
            diagnostics[key] = m.trainer.step(m.stash)
            m.stash = None
        return diagnostics
