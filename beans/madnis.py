"""MadNIS importance sampler for the collision integral."""

from __future__ import annotations

import contextlib
import itertools
import math
from dataclasses import dataclass

import torch
from madspace import Flow, default_context, default_cuda_context
from madspace.torch import FunctionModule

from beans.generator import pad_like

# two Flows sharing a prefix in one Context is a ValueError
_flow_counter = itertools.count()


def apply_function(fn, x, cond):
    """(M, D) plus an (M, K) condition -> (y (M, D), det (M,)), copied out of madspace's pool."""
    y, det = fn(x, cond)
    return y.clone(), det.clone()


def flow_layout(term):
    """(legs, randoms, dim): per free leg its (momentum, polar, azimuth) flow columns, the trailing
    final-state randoms, and the flow dimension. The first free leg's azimuth is the gauge angle
    about the pinned observed leg: drawn, never flowed, so its column is None."""
    legs, col = [], 0
    for j in range(len(term.idxs_in) - 1):
        legs.append((col, col + 1, None if j == 0 else col + 2))
        col += 2 if j == 0 else 3  # 3 columns per free leg, minus the gauge leg's dphi
    n_random = 3 * len(term.idxs_out) - 4
    return tuple(legs), slice(col, col + n_random), col + n_random


_scales = {}  # id(particle) -> (the prepared state the scale was fit to, the scale)


@torch.no_grad()
def unit_map_scale(particle):
    """b = 1/E[z] of the bare mixture at the particle's latest prepare, so the cube stays uniform
    as the march cools and a fermion mismatch is variance, not bias; 1 without a mixture."""
    if particle.generator is None:
        return torch.ones(1)
    state = particle._state
    fitted = _scales.get(id(particle))
    if fitted is None or fitted[0] is not state:
        moment = particle.generator.mixture.power_moment(state.gen_params.detach(), 1)
        fitted = _scales[id(particle)] = (state, 1.0 / moment.clamp(min=particle.tiny))
    return fitted[1]


def map_to_unit(particle, y: torch.Tensor):
    """y -> unit-cube coordinate u (the flow base) with log|du/dy|; z = y^2/(E+m)/T at live T."""
    y = y.clamp(min=particle.eps)
    mass = pad_like(particle.mass, y)
    temperature = pad_like(particle.get_temperature(), y)
    energy = particle._energy_core(y, mass, particle.tiny)
    z = y**2 / (energy + mass) / temperature
    b = pad_like(unit_map_scale(particle), z)
    bz = b * z
    eps = torch.finfo(z.dtype).eps
    # u is clamped open for the RQ-spline, the log-det deliberately is not
    u = (-torch.expm1(-bz)).clamp(min=eps, max=1 - eps)
    return u, b.log() - bz + y.log() - energy.log() - temperature.log()


def map_from_unit(particle, u: torch.Tensor):
    """Inverse of map_to_unit, with log|dy/du| = -log|du/dy| evaluated at y(u)."""
    b = pad_like(unit_map_scale(particle), u)
    eps = torch.finfo(u.dtype).eps
    bz = -torch.log1p(-u.clamp(min=eps, max=1 - eps))
    z = bz / b
    mass = pad_like(particle.mass, u)
    temperature = pad_like(particle.get_temperature(), u)
    kin = temperature * z
    y = (kin * (kin + 2 * mass)).clamp(min=particle.tiny).sqrt()
    energy = particle._energy_core(y, mass, particle.tiny)
    log_det_du = bz - b.log() + energy.log() + temperature.log() - y.clamp(min=particle.eps).log()
    return y, log_det_du


@dataclass(frozen=True)
class TrainStash:
    """What train_step consumes: rows resampled from the last solve-path draw with p ~ c."""

    v: torch.Tensor
    log_q: torch.Tensor
    cond: torch.Tensor
    row: torch.Tensor  # (n_train,) outer row each training row came from
    pool_ess: float  # Kish fraction of c over the whole (Ns*N) pool, reported as the ess meter


@dataclass(frozen=True)
class FlowedDraw:
    """What the flow substitutes for a plain free-leg draw in CollisionTerm.sample_phase_space."""

    ys: list  # per free leg: flowed momentum
    angles: list  # per free leg: (phi, theta)
    randoms: torch.Tensor  # the flowed final-state randoms
    factors: list  # per free leg: exp(ld_to + ld_from), the unit-map Jacobian pair
    det: torch.Tensor  # the flow's own volume change, masked


class MadnisSampler:
    """One CollisionTerm's MadNIS flow: build, sample through, score, and train online with Adam on
    the variance loss. Built lazily, once the particles carry the control points; the Adam state is
    not checkpointed, so a warm start restarts it from zeroed moments."""

    def __init__(self, term, cfg, device, state=None, seed_index=0):
        # seed_index is this term's position in its bath: the seed must be reproducible from
        # init_seed alone, not from the process-global flow counter
        self.term = term
        self.legs, self.randoms, self.dim = flow_layout(term)
        self.stash = None
        self._draw = None  # (v, log_q, cond) of the latest transform, for finish_stash

        # the flow is conditioned on y1 of the observed leg (see Bath.process_list_by_particle),
        # then on the march's control points; madspace freezes that width at build time
        self.observed = term.particles[term.idxs_in[0]]
        if self.observed.condition is None:
            raise RuntimeError(f"madnis flow for {term!r} built before prepare() -- prepare first")
        self.n_condition = int(self.observed.condition.shape[-1])
        self.condition_dim = 1 + self.n_condition

        ctx = default_cuda_context() if device.type == "cuda" else default_context()
        flow = Flow(
            input_dim=self.dim,
            condition_dim=self.condition_dim,
            prefix=f"flow{next(_flow_counter)}_",
            bin_count=cfg["bin_count"],
            subnet_hidden_dim=cfg["subnet_hidden_dim"],
            subnet_layers=cfg["subnet_layers"],
            invert_spline=False,  # analytic RQS inverse: sampling is forward, score() inverse
        )
        flow.initialize_globals(ctx)
        self.flow_fwd = FunctionModule(flow.forward_function(), context=ctx)
        self.flow_inv = FunctionModule(flow.inverse_function(), context=ctx)
        # seeded here, not in the reinit below, so a warm-started flow gets the same stream
        seed = cfg["training"]["init_seed"]
        self.rng = torch.Generator(device=device)
        if seed is not None:
            self.rng.manual_seed(seed + seed_index)

        self.train_nsamples = int(cfg["training"]["train_nsamples"])
        self.optimizer = torch.optim.Adam(self.parameters(), lr=cfg["training"]["lr"])
        if state is not None:
            self._load(state)  # replaces both the madspace init and the seeded reinit
        elif seed is not None:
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

    def _params_by_key(self):
        """Parameters keyed without the build-order flowN_ prefix, so a state reloads anywhere."""
        return {k.split(":", 1)[1]: v for k, v in self.flow_fwd.global_params.items()}

    def state_dict(self):
        return {k: v.detach().clone() for k, v in self._params_by_key().items()}

    def _load(self, state):
        params = self._params_by_key()
        if {k: v.shape for k, v in state.items()} != {k: v.shape for k, v in params.items()}:
            raise ValueError(
                f"madnis flow state for {self.term!r} does not match this flow at "
                f"condition width {self.n_condition}, D={self.dim}"
            )
        with torch.no_grad():
            for key, param in params.items():
                param.copy_(state[key].to(param.device, param.dtype))

    def condition_columns(self, y1):
        """(Ns, condition_dim) flow condition rows for this outer batch."""
        y1 = y1.reshape(-1, 1)
        p = self.observed
        # map_to_unit's own z = y^2/(E+m)/T on a bounded log scale, with T read live like the map
        # itself, so a learned-T species tracks its drift along the march
        mass = p.mass.view(-1, 1)
        temperature = p.get_temperature().view(-1, 1)
        z = y1**2 / (p.get_energy(y1) + mass).clamp(min=p.tiny) / temperature
        cols = torch.tanh(0.5 * z.clamp(min=torch.finfo(z.dtype).tiny).log())
        if self.n_condition:  # a (1, K) state broadcasts against the grid (generator.pad_like)
            cols = torch.cat([cols, p.condition.expand(y1.shape[0], -1)], dim=-1)
        return cols

    def transform(self, y1, ys, angles, log_probs, randoms):
        """Push a free-leg draw through the flow; an identity flow reproduces the plain path."""
        term = self.term
        i_rest = term.idxs_in[1:]
        base_shape = ys[0].shape  # (Ns, N)

        u_cols, ld_to = [], []
        for (_, _, col_dphi), idx, y_k, (phi_k, theta_k) in zip(
            self.legs, i_rest, ys, angles, strict=True
        ):
            u_yk, ld_to_k = map_to_unit(term.particles[idx], y_k)
            ld_to.append(ld_to_k)
            u_cols += [u_yk, (theta_k.cos() + 1) / 2]
            if col_dphi is not None:
                u_cols.append(phi_k / (2 * math.pi))
        u = torch.cat([torch.stack(u_cols, dim=-1), randoms], dim=-1)  # (Ns, N, D)

        # the flow sees one condition per row of the (Ns*N, D) grid, so repeat over the inner axis
        cond = self.condition_columns(y1)
        cond_grid = cond.unsqueeze(1).expand(*base_shape, -1).reshape(-1, self.condition_dim)
        v_flat, det_flat = apply_function(self.flow_fwd, u.reshape(-1, self.dim), cond_grid)
        v = v_flat.view(u.shape)
        det = det_flat.view(base_shape)
        # mirror det_out's masking: a bad det zeroes the row instead of poisoning the inner-MC mean
        det = torch.where(torch.isfinite(det) & (det > term.tiny), det, torch.zeros_like(det))

        ys_out, angles_out, factors = [], [], []
        for (col_y, col_cos, col_dphi), idx, ld_to_k, (phi_drawn, _) in zip(
            self.legs, i_rest, ld_to, angles, strict=True
        ):
            y_kp, ld_from_k = map_from_unit(term.particles[idx], v[..., col_y])
            theta_k = torch.arccos((2 * v[..., col_cos] - 1).clamp(-1.0, 1.0))
            phi_k = phi_drawn if col_dphi is None else 2 * math.pi * v[..., col_dphi]
            ys_out.append(y_kp)
            # the flow's reshaping of the angles rides in det, so their density stays uniform
            angles_out.append((phi_k, theta_k))
            factors.append((ld_to_k + ld_from_k).exp())

        # log q(v): base cube density (log_prob - ld_to per y-dim; uniform elsewhere) minus log det
        log_q = -det.log()
        for log_prob_k, ld_to_k in zip(log_probs, ld_to, strict=True):
            log_q = log_q + (log_prob_k - ld_to_k)
        self._draw = (v.detach(), log_q.detach(), cond_grid)
        return FlowedDraw(ys_out, angles_out, v[..., self.randoms], factors, det)

    @contextlib.contextmanager
    def i_rest_prepared(self, row):
        """Prepare each i_rest particle at row's state so it broadcasts against a flat subsample."""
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
        in the flow parameters. For fresh v out of transform() this equals the recorded log_q."""
        u_flat, det_flat = apply_function(
            self.flow_inv, v.reshape(-1, self.dim), cond.reshape(-1, self.condition_dim)
        )
        u = u_flat.view(v.shape)
        log_q = det_flat.log().view(v.shape[:-1])  # |du/dv| = 1/det_fwd
        term = self.term
        with self.i_rest_prepared(row):  # angle and final dims are uniform-base and contribute 0
            for (col_y, _, _), idx in zip(self.legs, term.idxs_in[1:], strict=True):
                y_base, ld_from_k = map_from_unit(term.particles[idx], u[..., col_y])
                log_q = log_q + term.particles[idx].get_log_prob(y_base) + ld_from_k
        return log_q

    def train_size(self, base_shape):
        """train_nsamples inner samples per outer row, a cut fixed as collision.nsamples moves."""
        n_outer, n_inner = base_shape
        return min(n_outer * n_inner, max(2, n_outer * self.train_nsamples))

    def finish_stash(self, integrand, y1, denom):
        """Resample the latest draw with p ~ c into uniform training rows. denom is the bath's
        (Ns, 1) 2*E1*H, so rows carry the march estimator's own weight w(y)/(q(y)*2*E1*H)."""
        v, log_q, cond = self._draw
        base_shape = log_q.shape  # (Ns, N)
        self.stash = None  # a degenerate draw (no c mass) leaves no stash to train on
        with torch.no_grad():  # an importance weight is data, never differentiated
            y1_flat = y1.reshape(-1)
            q_outer = self.observed.outer_log_prob(y1_flat).exp().clamp(min=self.term.tiny)
            row_weight = self.observed.g_weight(y1_flat) / q_outer / denom.reshape(-1)
            v, log_q = v.reshape(-1, self.dim), log_q.reshape(-1)
            weighted = (row_weight.reshape(-1, 1) * integrand.detach()).reshape(-1)
            ok = torch.isfinite(weighted) & torch.isfinite(log_q) & torch.isfinite(v).all(-1)
            weighted = torch.where(ok, weighted, torch.zeros_like(weighted))
            # scale-free: c only sets a law, and the row weight carries 1/H which can be huge
            weighted = weighted / weighted.abs().amax().clamp(min=self.term.tiny)
            c = weighted.square()
            total = float(c.sum())
            if not math.isfinite(total) or total <= 0.0:
                return
            pool_ess = total**2 / (float(c.square().sum()) * c.numel())
            n_train = self.train_size(base_shape)
            # with replacement: duplicates are the faithful representation of a concentrated c
            idx = torch.multinomial(c, n_train, replacement=True, generator=self.rng)
            self.stash = TrainStash(
                v[idx], log_q[idx], cond[idx], row=idx // base_shape[1], pool_ess=pool_ess
            )

    def _host_step_state(self):
        """Re-host Adam's step counter on CPU: set_default_device(cuda) allocates it on the GPU,
        where torch does not expect it."""
        for st in self.optimizer.state.values():
            if isinstance(st.get("step"), torch.Tensor) and st["step"].is_cuda:
                st["step"] = st["step"].cpu()

    def train_step(self):
        """One Adam update off the stash, consuming it; None if the batch was degenerate."""
        stash, self.stash = self.stash, None
        with torch.enable_grad(), self._frozen_particles():
            # v mixes the outer batch and inner MC axes, so the score needs each row's outer row
            loss = (stash.log_q - self.score(stash.v, stash.cond, stash.row)).exp().mean()
            if not math.isfinite(float(loss.detach())):
                return None  # Adam has no reject path: a non-finite loss must not reach it
            self.optimizer.zero_grad()
            loss.backward()
            # one stacked fetch, not one float() per parameter tensor
            sqs = [p.grad.pow(2).sum() for p in self.parameters() if p.grad is not None]
            gnorm = math.sqrt(sum(torch.stack(sqs).tolist()) if sqs else 0.0)
            if not math.isfinite(gnorm):  # finite loss, non-finite grad (0*inf in backward)
                self.optimizer.zero_grad()
                return None
            self.optimizer.step()
            self._host_step_state()
        return {"gnorm": gnorm, "ess": stash.pool_ess}

    @contextlib.contextmanager
    def _frozen_particles(self):
        """Keep the flow loss out of the distribution-function gradients. backward(inputs=...)
        cannot: madspace writes the flow's .grad from outside the graph, so it would get none."""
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


class MadnisFlows:
    """One Bath's MadNIS control surface over the collision.madnis mapping cfg; inert when cfg is
    None or not enabled."""

    def __init__(self, bath, cfg):
        self.bath = bath
        self.cfg = cfg
        self.enabled = cfg is not None and cfg["enabled"]
        self._state = {}  # warm-start flow params, applied at lazy build time

    def _by_key(self):
        return zip(self.bath.process_keys(), self.bath.process_list, strict=True)

    def _samplers(self):
        """(key, MadnisSampler) of every built flow; empty until build."""
        return ((key, p.madnis) for key, p in self._by_key() if p.madnis is not None)

    def build(self, device):
        """Build every process's flow once, serially (two Flows may not share a Context prefix)."""
        if not self.enabled:
            return
        for i, (key, proc) in enumerate(self._by_key()):
            if proc.madnis is None:
                proc.madnis = MadnisSampler(proc, self.cfg, device, self._state.get(key), i)

    def state_dict(self):
        """Flow parameters per process, keyed by Bath.process_keys, for _save_state."""
        return {key: m.state_dict() for key, m in self._samplers()}

    def load_state(self, state):
        """Stash a state_dict for the lazy flow build to apply; it then skips the seeded reinit."""
        self._state = dict(state)

    def training_step(self):
        """One update per flow off the stash its last solve-path draw left; needs grad."""
        return {key: m.train_step() for key, m in self._samplers() if m.stash is not None}
