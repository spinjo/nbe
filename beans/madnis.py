"""MadNIS importance sampler for the collision integral."""

from __future__ import annotations

import contextlib
import itertools
import math
from dataclasses import dataclass

import torch
from madspace import Flow, default_context, default_cuda_context
from madspace.torch import FunctionModule

from beans.generator import kin_from_y, pad_like, y_from_kin

# two Flows sharing a prefix in one Context is a ValueError
_flow_counter = itertools.count()
# MadnisFlows.state_dict: a process's backward flow under its key plus this
BACKWARD_KEY = "|backward"


def apply_function(fn, x, cond):
    """(M, D) plus an (M, K) condition -> (y (M, D), det (M,)), copied out of madspace's pool."""
    y, det = fn(x, cond)
    return y.clone(), det.clone()


@torch.no_grad()
def unit_map_scale(particle):
    """(B,) mean kinetic energy of the particle's sample() proposal, so the unit cube stays near
    uniform at any temperature or clock."""
    log_w, conc, rate, T, _ = particle._proposal_mixture()
    mean = (log_w.softmax(dim=-1) * conc / rate).sum(dim=-1)
    return (mean * (T.reshape(-1) if torch.is_tensor(T) else T)).clamp(min=particle.tiny)


def unit_x(particle, y: torch.Tensor):
    """(y, mass, scale, kin, x): y clamped, x the kinetic energy over unit_map_scale."""
    y = y.clamp(min=particle.eps)
    mass = pad_like(particle.mass, y)
    scale = pad_like(unit_map_scale(particle), y)
    kin = kin_from_y(y, mass)
    return y, mass, scale, kin, kin / scale


def map_to_unit(particle, y: torch.Tensor):
    """y -> unit-cube coordinate u = 1 - exp(-x) (the flow base), with log|du/dy|."""
    y, mass, scale, kin, x = unit_x(particle, y)
    eps = torch.finfo(x.dtype).eps
    # u is clamped open for the RQ-spline, the log-det deliberately is not
    u = (-torch.expm1(-x)).clamp(min=eps, max=1 - eps)
    return u, y.log() - (kin + mass).log() - scale.log() - x  # dkin/dy = y/E


def map_from_unit(particle, u: torch.Tensor):
    """Inverse of map_to_unit, with log|dy/du| = -log|du/dy| evaluated at y(u)."""
    eps = torch.finfo(u.dtype).eps
    x = -torch.log1p(-u.clamp(min=eps, max=1 - eps))
    mass = pad_like(particle.mass, u)
    scale = pad_like(unit_map_scale(particle), u)
    kin = scale * x
    y = y_from_kin(kin, mass).clamp(min=particle.tiny)
    return y, x + scale.log() + (kin + mass).log() - y.clamp(min=particle.eps).log()


@dataclass(frozen=True)
class TrainStash:
    """TermFlows.training_step's batch: the latest inner draw resampled with p ~ c."""

    log_q: torch.Tensor  # the mixture's log density per dmu at the draw
    cond: torch.Tensor
    row: torch.Tensor  # (n_train,) outer row each training row came from
    # per flowed channel (index, v, log q_c - log q_flow_c(v), log share): q_c(theta) =
    # exp(log_jac + score_theta(v)); fixed: log sum of the flow-free channels' share x density
    flowed: list
    fixed: torch.Tensor | None
    # 0-dim tensors, fetched with the loss in training_step's one host read
    pool_ess: torch.Tensor  # Kish fraction of c over the whole (Ns*N) pool: the ess meter
    masked: torch.Tensor  # fraction of the pool dropped as non-finite
    degenerate: torch.Tensor  # no c mass in the pool: training_step skips it


class ChannelFlow:
    """One MadNIS flow over one bath.Channel's chart, trained online with Adam on the variance loss
    of the estimator its draws enter (TermFlows). Saved state: the flow parameters, not Adam's."""

    def __init__(self, term, channel, cfg, device, state=None, seed_index=0):
        self.term, self.channel, self.dim = term, channel, channel.dim

        # conditioned on the observed leg's y1, then the control points; madspace freezes the width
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
        if seed is not None:  # by position in the bath, not _flow_counter, so a rerun reproduces it
            self.rng.manual_seed(seed + seed_index)

        self.train_nsamples = int(cfg["training"]["train_nsamples"])
        self.optimizer = torch.optim.Adam(self.parameters(), lr=cfg["training"]["lr"])
        if state is not None:
            self.load_state_dict(state)  # replaces both the madspace init and the seeded reinit
        elif seed is not None:
            self._reinit_seeded()

    def _reinit_seeded(self):
        # std == 0 keeps madspace's zero-init output layers, so the flow starts at identity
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

    def load_state_dict(self, state):
        params = self._params_by_key()
        if {k: v.shape for k, v in state.items()} != {k: v.shape for k, v in params.items()}:
            raise ValueError(
                f"madnis flow state for {self.term!r} does not match this flow at "
                f"condition width {self.n_condition}, D={self.dim}"
            )
        with torch.no_grad():
            for key, param in params.items():
                param.copy_(state[key])

    def condition_columns(self, y1):
        """(Ns, M, condition_dim) flow conditions at the observed leg's momenta y1 (Ns, M) of the
        outer rows: one per row (M = 1), or one per event where each event has its own."""
        p = self.observed
        y1 = y1.reshape(y1.shape[0], -1)
        x = unit_x(p, y1)[-1]  # on a bounded log scale
        cols = torch.tanh(0.5 * x.clamp(min=torch.finfo(x.dtype).tiny).log()).unsqueeze(-1)
        if self.n_condition:  # a (1, K) state broadcasts against the grid (generator.pad_like)
            cols = torch.cat([cols, p.condition.unsqueeze(1).expand(*y1.shape, -1)], dim=-1)
        return cols

    @torch.no_grad()  # draws are data; the flow trains through score()
    def push(self, y1, u):
        """(v, det) of the chart coordinates u (Ns, N, D) pushed through the flow at the rows y1;
        det the flow's volume change, 0 where it is bad (a bad det zeroes the draw instead of
        poisoning the inner-MC mean)."""
        base_shape = u.shape[:-1]
        # the flow sees one condition per row of the (Ns*N, D) grid, so repeat over the inner axis
        cond_grid = self.condition_columns(y1).expand(*base_shape, -1)
        cond_grid = cond_grid.reshape(-1, self.condition_dim)
        v_flat, det_flat = apply_function(self.flow_fwd, u.reshape(-1, self.dim), cond_grid)
        det = det_flat.view(base_shape)
        return v_flat.view(u.shape), det.where(torch.isfinite(det) & (det > self.term.tiny), 0.0)

    @torch.no_grad()  # a density for the weights and the stash, never a training graph
    def score_coords(self, y1, v, valid):
        """(v, log q_flow(v)) at chart coordinates v (Ns, M, D) of the rows y1 (Ns, 1), so that
        the flowed draw's density there is g q_flow / q_base (bath.Channel.log_density's g and
        base). Points off valid (Ns, M) get a dummy in the cube."""
        valid = valid & torch.isfinite(v).all(dim=-1)
        v = torch.where(valid.unsqueeze(-1), v, 0.5)
        cond = self.condition_columns(y1).expand(*v.shape[:2], -1)
        return v, self.score(v, cond)

    @contextlib.contextmanager
    def prepared_at(self, row):
        """Prepare each |p| column's particle at row's state so it broadcasts against a flat
        subsample."""
        parts = {id(p): p for p in self.channel.t_parts}.values()
        saved = [(p, p.condition) for p in parts]
        # the prepared state is data for the score, and off the tape it cannot take a caller's .grad
        with torch.no_grad():
            for p, condition in saved:
                p.prepare(condition[:1] if condition.shape[-1] == 0 else condition[row])
        try:
            yield
        finally:
            with torch.no_grad():
                for p, condition in saved:
                    p.prepare(condition)

    def score(self, v, cond, row=None):
        """log q(v) under the current flow and proposals (arXiv:2212.06172), differentiable in the
        flow parameters; row is each v's outer row (None: v (Ns, M, D) at the particles' prepared
        rows)."""
        u_flat, det_flat = apply_function(
            self.flow_inv, v.reshape(-1, self.dim), cond.reshape(-1, self.condition_dim)
        )
        u = u_flat.view(v.shape)
        log_q = det_flat.log().view(v.shape[:-1])  # |du/dv| = 1/det_fwd
        prepared = contextlib.nullcontext() if row is None else self.prepared_at(row)
        with prepared:
            return log_q + self.channel.base_log_prob(u)


class TermFlows:
    """One CollisionTerm's flows, one per channel (None: flow-free), trained together on the
    variance loss of the mixture estimator their draws enter (one channel: its own)."""

    def __init__(self, flows):
        self.flows = flows
        self.lead = next(f for f in flows if f is not None)  # its rng resamples, its rows condition
        self.stash = None
        self._draw = None  # record's latest: (log_q, flowed, fixed)

    def record(self, log_q, flowed, fixed):
        """Make an inner draw the one the flows train on: log_q (Ns, N) its log density per dmu;
        flowed and fixed as in TrainStash."""
        self._draw = (log_q, flowed, fixed)

    def finish_stash(self, integrand, y1, denom, row_weight):
        """Resample the latest draw with p ~ c, c the march estimator's own weighted integrand:
        denom (Ns, 1) the bath's 2*E1*H, row_weight (Ns,) the rows' 1/density."""
        self.stash = None
        if self._draw is None:  # no flowed draw since the last stash
            return
        (log_q, flowed, fixed), self._draw = self._draw, None
        n_outer, n_inner = log_q.shape
        with torch.no_grad():  # an importance weight is data, never differentiated
            g = self.lead.observed.g_weight(y1.reshape(-1))
            w = g * row_weight.reshape(-1) / denom.reshape(-1)
            log_q = log_q.reshape(-1)
            flat = [(j, v.flatten(0, 1), jac.flatten(0, 1), share) for j, v, jac, share in flowed]
            weighted = (w.reshape(-1, 1) * integrand.detach()).reshape(-1)
            ok = torch.isfinite(weighted) & torch.isfinite(log_q)
            for _, v, jac, _ in flat:  # jac -inf: a draw that flow cannot reach, its term 0
                ok = ok & torch.isfinite(v).all(-1) & (jac < math.inf)
            weighted = weighted.where(ok, 0.0)
            # c only sets a law: normalise by the peak so its squares neither over- nor underflow
            peak = weighted.abs().amax()
            degenerate = peak == 0  # an all-zero draw: resampled uniformly, never trained on
            c = (weighted / peak).square().where(~degenerate, 1.0)
            pool_ess = c.sum().square() / (c.square().sum() * c.numel())
            masked = (~ok).to(c).mean()
            # train_nsamples inner draws per outer row, a cut fixed as collision.nsamples moves
            n_train = min(n_outer * n_inner, max(2, n_outer * self.lead.train_nsamples))
            # with replacement: duplicates are the faithful representation of a concentrated c
            idx = torch.multinomial(c, n_train, replacement=True, generator=self.lead.rng)
            row = idx // n_inner
            cond = self.lead.condition_columns(y1).reshape(n_outer, -1)  # one per outer row
            self.stash = TrainStash(
                log_q=log_q[idx],
                cond=cond[row],
                row=row,
                flowed=[(j, v[idx], jac[idx], share) for j, v, jac, share in flat],
                fixed=None if fixed is None else fixed.reshape(-1)[idx],
                pool_ess=pool_ess,
                masked=masked,
                degenerate=degenerate,
            )

    def training_step(self):
        """One Adam update of every flow off the stash, consuming it; None if it was degenerate."""
        stash, self.stash = self.stash, None
        flows = [self.flows[j] for j, *_ in stash.flowed]
        # the particles' prepared states are off the tape (prepared_at), so the loss reaches the
        # flows alone
        with torch.enable_grad():
            # v mixes the outer batch and inner MC axes, so the score needs each row's outer row
            terms = [
                share + jac + flow.score(v, stash.cond, stash.row)
                for flow, (_, v, jac, share) in zip(flows, stash.flowed, strict=True)
            ]
            if stash.fixed is not None:
                terms.append(stash.fixed)
            log_q = torch.logsumexp(torch.stack(terms), dim=0)
            loss = (stash.log_q - log_q).exp().mean()
            for flow in flows:
                flow.optimizer.zero_grad()
            loss.backward()
            grads = [p.grad for flow in flows for p in flow.parameters() if p.grad is not None]
            gnorm = torch.nn.utils.get_total_norm(grads)
            # the update's one host read: its checks and the telemetry
            fetched = [loss.detach(), gnorm, stash.pool_ess, stash.masked, stash.degenerate]
            fetched = torch.stack([t.to(gnorm) for t in fetched]).tolist()
            loss, gnorm, ess, masked, degenerate = fetched
            # Adam has no reject path: a degenerate pool, a non-finite loss or a non-finite grad
            # (0*inf in backward) must not reach it
            if degenerate or not (math.isfinite(loss) and math.isfinite(gnorm)):
                return None
            for flow in flows:
                flow.optimizer.step()
        return {"gnorm": gnorm, "ess": ess, "masked": masked}


class MadnisFlows:
    """One Bath's MadNIS flows over the collision.madnis cfg; inert unless enabled."""

    def __init__(self, bath, cfg):
        self.bath = bath
        self.cfg = cfg
        self.enabled = cfg is not None and cfg["enabled"]
        # collision.madnis.backward: the backward channel's own flow
        self.backward = self.enabled and cfg["backward"]
        self._state = {}  # warm-start flow params, applied at lazy build time

    def _by_key(self):
        return zip(self.bath.process_keys(), self.bath.process_list, strict=True)

    @staticmethod
    def _channel_key(key, c):
        return key if c == 0 else key + BACKWARD_KEY

    def _channel_flows(self):
        """(key, ChannelFlow) of every built flow; empty until build."""
        for key, term in self._by_key():
            if term.madnis is not None:
                for c, flow in enumerate(term.madnis.flows):
                    if flow is not None:
                        yield self._channel_key(key, c), flow

    def build(self, device):
        """Build each term's missing flows, serially: its forward channel's, and under backward its
        backward channel's once that is on, where the chart is Channel.flowable."""
        if not self.enabled:
            return
        n = len(self.bath.process_list)
        for i, (key, term) in enumerate(self._by_key()):
            flows = [None, None] if term.madnis is None else term.madnis.flows
            wanted = [True, self.backward and term.backward_channel]
            for c, chan in enumerate(term.channels):
                if flows[c] is None and wanted[c] and chan.flowable:
                    state = self._state.get(self._channel_key(key, c))
                    flows[c] = ChannelFlow(term, chan, self.cfg, device, state, i + c * n)
            if term.madnis is None and any(f is not None for f in flows):
                term.madnis = TermFlows(flows)

    def state_dict(self):
        """Flow parameters per term channel, keyed by Bath.process_keys, for _save_state."""
        return {key: flow.state_dict() for key, flow in self._channel_flows()}

    def load_state_dict(self, state):
        """Load built flows now; lazy builds pick it up and skip the seeded reinit."""
        self._state = dict(state)
        for key, flow in self._channel_flows():
            flow.load_state_dict(state[key])

    def training_step(self):
        """One update per term's flows off the stash its last solve-path draw left; needs grad."""
        return {
            key: term.madnis.training_step()
            for key, term in self._by_key()
            if term.madnis is not None and term.madnis.stash is not None
        }
