import functools
import itertools
import math
from dataclasses import dataclass

import torch
from madspace import FastRamboMapping, Invariant, TPropagatorMapping, TwoBodyDecay

from nbe.generator import pad_like
from nbe.kinematics import (
    UNIFORM_ANGLE_DENSITY,
    invariant_mass,
    matmul_small,
    restframe_boost,
    trafo_to_z_axis,
)
from nbe.madnis import MadnisFlows, map_from_unit, map_to_unit


def _largest_remainder(shares, total):
    # deterministic: a randomized split would consume the RNG stream inside the solve path
    exact = [s * total for s in shares]
    counts = [int(e) for e in exact]
    order = sorted(range(len(exact)), key=lambda i: exact[i] - counts[i], reverse=True)
    for i in order[: total - sum(counts)]:
        counts[i] += 1
    return counts


def _map_forward(mapping, inputs):
    """(p (..., n_out, 4), det) of (*randoms, e_cm, *masses) in the map's frame; det 0 off shell."""
    n_out = len(inputs) - mapping.random_dim() - 1
    out = mapping.map_forward(inputs)
    p = torch.stack(out[-1 - n_out : -1], dim=-2)
    e_cm, *masses = inputs[mapping.random_dim() :]
    return p, torch.where(torch.isfinite(out.det) & (e_cm >= sum(masses)), out.det, 0.0)


def _map_inverse(mapping, lab_to_frame, p_k, e_cm, masses):
    """(log q per dmu, -inf off the map's image; randoms (..., r)) of mapping's draw of the legs
    p_k (..., n, 4), turned into its frame by lab_to_frame (..., 4, 4)."""
    shape, n_k = p_k.shape[:-2], p_k.shape[-2]
    p_k = matmul_small(p_k, lab_to_frame.transpose(-1, -2)).reshape(-1, n_k, 4)
    masses = [pad_like(m, e_cm).expand(shape).reshape(-1) for m in masses]
    e_cm = e_cm.reshape(-1)
    legs = list(p_k.unbind(dim=-2))
    if isinstance(mapping, TwoBodyDecay):
        args = legs
    elif isinstance(mapping, TPropagatorMapping):
        # madspace's own initial state: massless beams along +-z, the first one along p1
        half, zero = e_cm / 2, torch.zeros_like(e_cm)
        beams = [torch.stack([half, zero, zero, s * half], dim=-1) for s in (1.0, -1.0)]
        args = [*beams, *legs, e_cm, *masses]
    else:
        args = [*legs, e_cm, *masses]
    inv = mapping.map_inverse([a.contiguous() for a in args])
    randoms = torch.stack(list(inv[: mapping.random_dim()]), dim=-1)
    # madspace inverts off its image to randoms outside [0, 1] at a finite det
    ok = torch.isfinite(inv.det) & (inv.det > 0) & (e_cm >= sum(masses))
    ok = ok & ((randoms >= 0) & (randoms <= 1)).all(dim=-1)
    log_q = torch.where(ok, inv.det.log(), -math.inf).view(shape)
    return log_q - (4 - 3 * n_k) * math.log(2 * math.pi), randoms.view(*shape, -1)


def _legs(p, order):
    """p[..., order, :] by Python-int indexing: a list index would be a host sync."""
    return torch.stack([p[..., k, :] for k in order], dim=-2)


def _log_dPi(y, E):
    # d^3p/((2 pi)^3 2E) per (y, cos, phi): y^2/((2 pi)^3 2E)
    return 2 * y.log() - (2 * E).log() - 3 * math.log(2 * math.pi)


LOG_ANGLE_DENSITY = math.log(UNIFORM_ANGLE_DENSITY)


def _onto_z(vecs, n):
    """(vecs (..., k, 3) turned by the minimal rotation taking the unit n onto +z, ok: n != -z)."""
    # backward rows need R(R_z n) = R_z R(n) R_z^-1 and R(R(n) z) = R(n)^-1, which this one has
    nx, ny, nz = n.unbind(dim=-1)
    k = torch.stack([ny, -nx, torch.zeros_like(nz)], dim=-1).unsqueeze(-2)  # n x z, |k| = sin
    kt2 = nx.square() + ny.square()
    one_plus_c = torch.where(nz > 0, 1 + nz, kt2 / (1 - nz))  # no cancellation near n = -z
    ok = one_plus_c > 0
    kv = torch.linalg.cross(k.expand_as(vecs), vecs, dim=-1)
    kkv = torch.linalg.cross(k.expand_as(vecs), kv, dim=-1)
    scale = (1 / one_plus_c.where(ok, 1.0)).unsqueeze(-1).unsqueeze(-1)
    return vecs + kv + kkv * scale, ok


# the moment sets of MomentParts' columns
MOMENT_SETS = ("n", "e", "ne")


@dataclass(frozen=True)
class MomentParts:
    """A pinned species' step-term parts per moment set (MOMENT_SETS), in step-term units."""

    changing: torch.Tensor  # (B, 3) the terms that change a moment of the set
    response: torch.Tensor  # (B, 3, S, 2) their response to species s's pin mode m
    changes: tuple  # whether any term does; else the part is exactly m = m_hist
    dropped: tuple = (False, False, False)  # a conserving term left out: closed-form state


@dataclass(frozen=True)
class MomentSource:
    """A source unknown's step term parts, in step-term units."""

    response: dict  # {unknown: (B, M)} to the pin modes of each unknown it reads, itself included
    std: torch.Tensor | None = None  # its MC std per row; None: a closed form of the state


@dataclass(frozen=True)
class CollisionStepTerm:
    """Per-row collision side s = y^2 C/H of the step equation dg/dlogx = s, all (B,)."""

    step_term: torch.Tensor
    std: torch.Tensor
    stiffness: torch.Tensor | None = None  # -d(C/H)/df at the observed leg, >= 0
    row_weight: torch.Tensor | None = None  # 1 / the rows' draw density; None: the skewed density
    moments: MomentParts | MomentSource | None = None  # a pinned species' or source's
    backward: dict | None = None  # backward-row telemetry


@dataclass(frozen=True)
class BackwardRows:
    """One species' test momenta under backward_test_momenta (Bath.draw_test_momenta), all (B,)."""

    y: torch.Tensor
    proc: torch.Tensor  # index into procs of a backward row's channel; -1: from the skewed density
    empty: torch.Tensor  # a backward row whose attempt is invalid: weight 0, y a placeholder from p
    events: list  # per channel in procs: (B, legs, 4) backward events, p1 on +z
    shares: list  # per channel in procs: its counted share of the rows; the rest from p
    procs: list  # the channels (Bath._backward_channels)


@dataclass(frozen=True)
class RowDensity:
    """The density rho BackwardRows were drawn from, as their step-term draw estimates it, (B,)."""

    weight: torch.Tensor  # 1/rho, 0 at an empty row and at one whose first event no channel reaches
    qhat: list  # per channel in rows.procs: its backward density
    p_skewed: torch.Tensor  # the skewed density p at the rows


@dataclass(frozen=True)
class EventDraw:
    """CollisionTerm.sample_events's draw: p (B, N, legs, 4), det (B, N), 0 where dropped."""

    p: torch.Tensor
    det: torch.Tensor
    fs: list | None = None  # per leg f (_leg_values), where both channels draw
    log_qs: list | None = None  # per leg f-draw log density per dPi, likewise
    strata: list | None = None  # (forward, backward) counts
    failed: torch.Tensor | None = None  # (B,) rows whose first event no channel reaches


@dataclass(frozen=True)
class CollisionBreakdown:
    """Per-row net/gain/loss collision rates normalized by H, all (B,). Diagnostic."""

    net: torch.Tensor
    gain: torch.Tensor
    loss: torch.Tensor
    net_std: torch.Tensor
    gain_std: torch.Tensor
    loss_std: torch.Tensor


class Bath:
    """The species, the reactions among them, and the Hubble rate.

    particles lists every species of the reactions; a reaction names its legs by their index in
    this list. The species the march evolves come first, in the stepper's order (or the stepper
    is given their indices), and particles[0] carries the clock value and the condition rows.
    H comes from the species' energy density and mP, or from a clock object with
    hubble(logx, condition) and tau(logx, condition), the comoving bath temperature; a subclass
    with another expansion history overrides get_hubble. set_reactions takes each reaction once."""

    def __init__(self, particles, mP=None, mass0=None, madnis=None, clock=None):
        """H from the species' energy density and mP (mass0: the clock mass), or clock.hubble."""
        assert mP is None or clock is None, "H from mP or from a clock, not both"
        self.particles = particles
        self.mP = mP
        self.mass0 = mass0
        self.clock = clock
        # the reaction views, all and per species
        self.process_list = []
        self.process_list_by_particle = {ip: [] for ip in range(len(particles))}

        self._shares = {}  # ip -> per-process share of the sample budget, from the last commit
        self._pending_var = {}  # ip -> (P,) per-sample variances from the latest solve-path draw
        self._backward_alpha = {}  # ip -> backward-row shares over _backward_channels, last commit
        self._pending_backward = {}  # ip -> (K,) backward channels' Gamma_k, latest solve-path draw
        self.backward_test_momenta = False  # set_backward
        self.backward_channel = False
        self.pinned = []  # set_pinned: (ip, particle) of the species whose moments are pinned

        self.madnis = MadnisFlows(self, madnis)
        self.tiny = self.particles[0].tiny
        self.eps = self.particles[0].eps

    def get_hubble(self):
        condition = self.particles[0].condition
        if self.clock is not None:
            hubble = self.clock.hubble(self.particles[0].logx, condition)
            if torch.is_tensor(hubble):  # a per-row clock: (B,)
                return hubble.reshape(-1, 1, 1).expand(condition.shape[0], 1, 1)
            return condition.new_full((condition.shape[0], 1, 1), hubble)
        x = condition.new_full((condition.shape[0], 1, 1), math.exp(self.particles[0].logx))
        grav = 1 / (self.mP * x / self.mass0).clamp(min=self.tiny) ** 2
        rho_total = sum(p.get_energy_density().view(-1, 1, 1) for p in self.particles)
        return (8 * math.pi / 3 * grav * rho_total).clamp(min=self.tiny).sqrt()

    def _allocation_counts(self, ip, nsamples, uniform=False):
        """Species ip's sample budget split by the last committed shares (even before the first
        commit), never the current draw's."""
        n_procs = len(self.process_list_by_particle[ip])
        if n_procs <= 1:
            return [nsamples] * n_procs
        even = [1.0 / n_procs] * n_procs
        shares = even if uniform else (self._shares.get(ip) or even)
        counts = _largest_remainder(shares, nsamples)
        # a variance (correction=1) needs 2 samples: overspend rather than hand madspace a 0
        return [max(2, n) for n in counts]

    @torch.no_grad()
    def commit_allocation(self):
        """Adopt the pending splits: samples N_i ~ sigma_i, backward rows alpha_k ~ Gamma_k."""
        for ip, var in self._pending_var.items():
            sigma = [math.sqrt(v) for v in var.tolist()]
            total = sum(sigma)
            if math.isfinite(total) and total > 0:  # else keep the previous split rather than crash
                self._shares[ip] = [s / total for s in sigma]
        for ip, rates in self._pending_backward.items():
            total = rates.sum().item()
            if math.isfinite(total) and total > 0:  # else (no row carried a rate) keep the previous
                self._backward_alpha[ip] = (rates / total).tolist()
        self._pending_var, self._pending_backward = {}, {}

    def set_pinned(self, particles_by_ip):
        """{ip: particle} whose moments the march pins: their step terms carry MomentParts."""
        self.pinned = sorted(particles_by_ip.items())

    def set_reactions(self, reactions, observed, species=None):
        """Each reaction viewed at the legs of the observed species: one view per side and leg
        particle; an elastic reaction on its in side alone (its out side is the same integral)."""
        species = species or {}  # bath idx -> the solved species it is a state of
        for reaction in reactions:
            legs = reaction.idxs_in + reaction.idxs_out
            n_in = len(reaction.idxs_in)
            elastic = sorted(reaction.idxs_in) == sorted(reaction.idxs_out)
            for ip in observed:
                for k, i in enumerate(legs):
                    side = range(n_in) if k < n_in else range(n_in, len(legs))
                    first = next(j for j in side if legs[j] == i)
                    if species.get(i, i) == ip and k == first and not (elastic and k >= n_in):
                        self.add_term(ip, CollisionTerm(reaction, self.particles, k, species))

    def add_term(self, ip, term):
        """A view, or a term with its own integrands, of species ip outside set_reactions."""
        self.process_list.append(term)
        self.process_list_by_particle[ip].append(term)

    def set_backward(self, test_momenta, channel):
        """collision.backward_test_momenta (backward rows) and
        collision.backward_channel (two-channel events)."""
        self.backward_test_momenta = bool(test_momenta)
        self.backward_channel = bool(channel)
        for proc in self.process_list:
            proc.backward_channel = self.backward_channel and len(proc.channels) == 2
        for ip, procs in self.process_list_by_particle.items():
            backward = self._backward_channels(ip)
            for proc in procs:
                proc.set_mirror(proc in backward)

    def _backward_channels(self, ip):
        """Species ip's views with a backward channel, under backward_test_momenta."""
        if not self.backward_test_momenta:
            return []
        return [p for p in self.process_list_by_particle[ip] if p.backward_channel]

    def _backward_shares(self, ip, procs):
        """The committed backward shares over procs; uniform before the first commit."""
        alpha = self._backward_alpha.get(ip)
        return alpha if alpha is not None else [1.0 / len(procs)] * len(procs)

    @torch.no_grad()
    def draw_test_momenta(self, ip):
        """(y, BackwardRows or None) of species ip: half backward rows at fixed counts, if any."""
        y = self.particles[ip].sample_skewed(1)[0]
        procs = self._backward_channels(ip)
        if not procs:
            return y, None
        y_flat = y.reshape(-1)
        n_rows = y_flat.numel()
        # one row per channel at least: Gamma_k is read where its own rows land, like the sample
        # split's 2 draws per view (_allocation_counts); the extra rows come out of p's half
        split = _largest_remainder(self._backward_shares(ip, procs), n_rows // 2)
        counts = [max(1, n) for n in split]
        counts = [n_rows - sum(counts), *counts]
        assert counts[0] > 0, "no row left for p: rho needs its share"
        # origin 0: p, 1 + i: channel i; Python-int counts, so no host sync
        perm = torch.randperm(n_rows, device=y.device)
        origin = sum((perm >= edge).long() for edge in itertools.accumulate(counts[:-1]))
        shares = [c / n_rows for c in counts[1:]]
        backward, which = origin > 0, (origin - 1).clamp(min=0)
        events, y_rows = [], y_flat
        filled = torch.zeros_like(backward)
        for i, proc in enumerate(procs):
            y_i, p_i, valid_i = proc.sample_backward(n_rows)  # one attempt per row
            got = backward & (which == i) & valid_i
            events.append(p_i)
            y_rows = torch.where(got, y_i, y_rows)
            filled = filled | got
        rows = BackwardRows(
            y=y_rows,
            proc=torch.where(filled, which, -1),
            empty=backward & ~filled,
            events=events,
            shares=shares,
            procs=procs,
        )
        return rows.y.reshape(y.shape), rows

    @staticmethod
    def _chunk_stats(raw, strata=None):
        """(mean, M2, count) along the last axis; strata (consecutive blocks): the stratified M2."""
        n = raw.shape[-1]
        if strata is None or min(strata) < 2:  # a one-draw block has no spread: pool, errs high
            return raw.mean(dim=-1), raw.var(dim=-1, correction=0) * n, n
        spread = sum(b.var(dim=-1) * b.shape[-1] for b in raw.split(strata, dim=-1))
        return raw.mean(dim=-1), spread * ((n - 1) / n), n

    @staticmethod
    def _combine_stats(a, b):
        # merge two (mean, M2, count) summaries without materializing the pooled data
        mean_a, m2_a, n_a = a
        mean_b, m2_b, n_b = b
        n = n_a + n_b
        delta = mean_b - mean_a
        return mean_a + delta * n_b / n, m2_a + m2_b + delta**2 * n_a * n_b / n, n

    def _reduce_mc_stats(self, mean, m2, n):
        """Per-row mean and standard error of a (mean, M2, count) summary."""
        var = m2 / (n - 1)
        # relative, or a tiny species' residuals would read as noise
        return mean, (var.clamp(min=self.tiny) / n).sqrt().clamp(min=self.eps * mean.abs())

    def process_keys(self):
        """One key per view: its name and legs."""
        keys = [f"{p.name}:{p!r}" for p in self.process_list]
        assert len(set(keys)) == len(keys), keys
        return keys

    def before_assemble(self, stepper, condition, dlogx, frozen, history, it):
        """Hook at each Picard iterate it, after the species' prepare, before the test momenta."""

    @torch.no_grad()  # detached data; also keeps madspace off the autograd tape
    def _draw_species(self, ip, y1, counts, accumulate, keys, for_training, rows=None):
        """Per view of species ip ([mean], [std]) per key of the integrands over 2 E1 H, and the
        rows' RowDensity (None without rows)."""
        procs = self.process_list_by_particle[ip]
        if rows is not None:
            chunk_of = torch.zeros_like(rows.proc)  # each first event's chunk
            if accumulate > 1:  # the first event's slot is uniform over all chunks' draws
                chunk_of = torch.randint(accumulate, rows.proc.shape, device=y1.device)
            q_sums, failed = [0.0] * len(rows.procs), torch.zeros_like(rows.empty)
        self.madnis.build(y1.device)
        E1 = self.particles[ip].get_energy(y1)
        H = self.get_hubble().reshape(-1, 1)

        stats = [None] * len(procs)  # per process: one (mean, M2, count) per key
        stashes = {}  # proc -> its flows' (flow, integrand) of the latest chunk
        for a in range(accumulate):
            for i, (proc, n_i) in enumerate(zip(procs, counts, strict=True)):
                j = None if rows is None or proc not in rows.procs else rows.procs.index(proc)
                first = None if j is None else ((rows.proc == j) & (chunk_of == a), rows.events[j])
                draw = proc.sample_events(n_i, y1, first)
                pinned = self.pinned if "response" in keys else None
                results = proc.integrands(y1, draw, pinned=pinned)
                if j is not None:
                    q_sums[j] = q_sums[j] + proc.backward_weights(draw, y1).sum(dim=-1)
                    failed = failed | draw.failed
                if for_training and proc.madnis is not None:
                    stashes[proc] = results["net"]
                chunk = [self._chunk_stats(results[k] / (2 * E1) / H, draw.strata) for k in keys]
                stats[i] = (
                    chunk if stats[i] is None else list(map(self._combine_stats, stats[i], chunk))
                )
        density = None
        if rows is not None:
            # a view's density at the rows is its draws' mean backward weight
            qhat = [
                s / (counts[procs.index(ch)] * accumulate)
                for ch, s in zip(rows.procs, q_sums, strict=True)
            ]
            density = self._row_density(ip, rows, qhat, failed)
        if stashes:  # after the draw: the row weight needs every process
            row_weight = self._row_weight(ip, y1, density)
            for proc, net in stashes.items():
                proc.madnis.finish_stash(net, y1, 2 * E1 * H, row_weight)
        reduced = [[self._reduce_mc_stats(*s) for s in chunks] for chunks in stats]
        return [([mean for mean, _ in r], [std for _, std in r]) for r in reduced], density

    def _row_weight(self, ip, y, density):
        """(B,) 1 / the density species ip's rows y were drawn from."""
        if density is not None:
            return density.weight
        return 1.0 / self.particles[ip].skewed_log_prob(y.reshape(-1)).exp()

    @staticmethod
    def _total(per_term):
        """(means, stds) per key of independent terms' ([mean], [std]): means and variances add."""
        n_keys = len(per_term[0][0])
        means = [sum(m[k] for m, _ in per_term) for k in range(n_keys)]
        stds = [
            torch.stack([s[k] for _, s in per_term]).square().sum(dim=0).sqrt()
            for k in range(n_keys)
        ]
        return means, stds

    def _row_density(self, ip, rows, qhat, failed):
        """RowDensity: rho = (1 - sum_i s_i) p + sum_i s_i qhat_i; failed rows weigh 0."""
        p_skewed = self.particles[ip].skewed_log_prob(rows.y).reshape(-1).exp()
        mix = sum(s * q for s, q in zip(rows.shares, qhat, strict=True))
        rho = (1.0 - sum(rows.shares)) * p_skewed + mix
        return RowDensity((1.0 / rho).masked_fill(rows.empty | failed, 0.0), qhat, p_skewed)

    def _moment_parts(self, ip, per_term, weight):
        """MomentParts of species ip from its per-term means (net first, response last)."""
        zero, zero_response = torch.zeros_like(weight), torch.zeros_like(per_term[0][0][-1])
        means = [m for m, _ in per_term]
        cons = [
            dict(zip("ne", t.conserves(ip), strict=True)) for t in self.process_list_by_particle[ip]
        ]
        changing, response, changes, dropped = [], [], [], []
        for moments in MOMENT_SETS:
            moved = [not all(c[m] for m in moments) for c in cons]
            dropped.append(not all(moved))
            net = sum((m[0] for m, k in zip(means, moved, strict=True) if k), zero) * weight
            changing.append(net)
            response.append(
                sum((m[-1] for m, k in zip(means, moved, strict=True) if k), zero_response)
            )
            changes.append(any(moved))
        n_sets = len(MOMENT_SETS)
        resp = torch.stack(response).reshape(n_sets, len(self.pinned), 2, -1).permute(3, 0, 1, 2)
        return MomentParts(
            changing=torch.stack(changing, -1),
            response=resp * weight[:, None, None, None],
            changes=tuple(changes),
            dropped=tuple(dropped),
        )

    @torch.no_grad()
    def get_collision_step_term(self, y1, nsamples, ip=0, accumulate=1, rows=None):
        """CollisionStepTerm of species ip at y1, one prepared row each; feeds flows and shares."""
        y = y1.reshape(-1)  # (B,)
        particle = self.particles[ip]
        assert rows is None or rows.y.shape == y.shape, "rows of another draw"

        pinned = ip in {i for i, _ in self.pinned}
        keys = ("net", "stiffness") + (("response",) if pinned else ())
        counts = self._allocation_counts(ip, nsamples)
        per_term, density = self._draw_species(
            ip, y.unsqueeze(-1), counts, accumulate, keys, True, rows=rows
        )
        (c_over_h, stiffness_over_h, *_), (std, *_) = self._total(per_term)

        weight = particle.g_weight(y)
        row_weight = None if density is None else density.weight
        step_term = weight * c_over_h
        if len(counts) > 1:
            # undoing the 1/N in the standard error leaves what one more sample of each process buys
            w = weight * self._row_weight(ip, y, density)
            self._pending_var[ip] = torch.stack(
                [
                    (w * s[0]).square().sum() * (n_i * accumulate)
                    for (_, s), n_i in zip(per_term, counts, strict=True)
                ]
            )
        moments = self._moment_parts(ip, per_term, weight) if pinned else None
        if density is not None and len(rows.procs) > 1:
            # backward rows by the net rate a channel's own rows carry, Gamma_k = int dy y^2
            # |C_k / H| q_k / (p + q_k), the last factor q_k's balance weight against p;
            # row_weight is 0 at an empty row
            procs, p_skewed = self.process_list_by_particle[ip], density.p_skewed
            self._pending_backward[ip] = torch.stack(
                [
                    (
                        weight
                        * row_weight
                        * per_term[procs.index(ch)][0][0].abs()
                        * (q / (p_skewed + q).clamp(min=self.tiny))
                    ).sum()
                    for ch, q in zip(rows.procs, density.qhat, strict=True)
                ]
            )
        # no y^2 weight on the stiffness (it cancels in d(step_term)/dg); clamped >= 0 for bosons
        return CollisionStepTerm(
            step_term=step_term,
            std=weight * std,
            stiffness=stiffness_over_h.clamp(min=0.0),
            row_weight=row_weight,
            moments=moments,
            backward=None if density is None else self._backward_stats(rows, density),
        )

    @staticmethod
    def _backward_stats(rows, density):
        """Telemetry: backward and empty row shares, the Kish fraction of p/rho."""
        w = density.weight
        ratio = density.p_skewed * w
        empty = w == 0
        is_backward = (rows.proc >= 0) & ~empty
        n = ratio.numel()
        # 0-dim tensors: telemetry reads them, the solve path never waits on them
        return {
            "backward_share": is_backward.sum() / n,
            "empty_share": empty.sum() / n,
            "row_ess": ratio.sum().square() / ratio.square().sum() / n,
        }

    @torch.no_grad()
    def get_collision_breakdown(self, y1, nsamples, ip=0, accumulate=1):
        """Total and per-term CollisionBreakdown at y1, nsamples split evenly over the views."""
        keys = ("net", "gain", "loss")
        counts = self._allocation_counts(ip, nsamples, uniform=True)
        per_term, _ = self._draw_species(
            ip, y1.reshape(-1, 1), counts, accumulate, keys, for_training=False
        )
        names = dict(zip(self.process_list, self.process_keys(), strict=True))
        means, stds = self._total(per_term)
        return CollisionBreakdown(*means, *stds), {
            names[t]: CollisionBreakdown(*m, *s)
            for t, (m, s) in zip(self.process_list_by_particle[ip], per_term, strict=True)
        }


class RadiationBath(Bath):
    """H from radiation at a constant gstar alone; the species are left out of H."""

    def __init__(self, particles, mP, gstar, mass0=1.0, madnis=None):
        super().__init__(particles, mP=mP, mass0=mass0, madnis=madnis)
        self.h_rad = math.sqrt(8 * math.pi / 3 * (math.pi**2 / 30 * gstar))  # H mP at T = 1

    def get_hubble(self):
        condition = self.particles[0].condition
        x = math.exp(self.particles[0].logx)
        hubble = self.h_rad * self.mass0 / (self.mP * x)
        return condition.new_full((condition.shape[0], 1, 1), hubble)


class Reaction:
    """I -> O by bath idxs and its physical |M|^2 at p (..., legs, 4) in order idxs_in + idxs_out,
    internal states summed, 1/n! per n identical legs on a side (Kolb & Turner Eq. 5.8)."""

    mapping = None  # the out legs' map, outputs in the view's order; None: madspace's t-channel map

    def __init__(self, idxs_in, idxs_out, particles):
        self.idxs_in, self.idxs_out = tuple(idxs_in), tuple(idxs_out)
        assert self.idxs_in and self.idxs_out, "a reaction needs both sides"
        assert len(self.idxs_in) + len(self.idxs_out) >= 3, "1 <-> 1 is no reaction"
        self.particles = particles

    def __repr__(self):
        return "".join(map(str, self.idxs_in)) + "->" + "".join(map(str, self.idxs_out))

    def get_amplitude(self, p):
        raise NotImplementedError


class ConstantAmplitude(Reaction):
    """|M|^2 a constant, or per row of particles[0].condition when amplitude is callable."""

    def __init__(self, idxs_in, idxs_out, particles, amplitude):
        super().__init__(idxs_in, idxs_out, particles)
        self.amplitude = amplitude

    def get_amplitude(self, p):
        if not callable(self.amplitude):
            return self.amplitude
        return self.amplitude(self.particles[0].condition).reshape(-1, 1)


@dataclass(frozen=True)
class ChannelDraw:
    """Channel.draw: p (B, N, legs, 4), det = 1 / density per dmu (0: dropped), flow coords."""

    p: torch.Tensor
    det: torch.Tensor
    coords: tuple | None = None


def _log_mix(log_q, sizes):
    """log sum_c n_c q_c of the channels' densities log_q at their draw counts sizes."""
    terms = [q + math.log(n) for q, n in zip(log_q, sizes, strict=True)]
    return functools.reduce(torch.logaddexp, terms)


def _leg_log_density(leg, y, log_prob):
    # an isotropic draw of |p| at density exp(log_prob), per dPi = y^2/((2 pi)^3 2E) dy dOmega
    return log_prob + LOG_ANGLE_DENSITY - _log_dPi(y, leg.get_energy(y))


def _roll_frame(t, tiny):
    """(f1, f2) across the unit t (..., 3): f1 towards +z, f2 = t x f1; blind to the gauge."""
    z = torch.zeros_like(t)
    z[..., 2] = 1.0
    f1 = z - t[..., 2:] * t
    f1 = f1 / f1.norm(dim=-1, keepdim=True).clamp(min=tiny)
    return f1, torch.linalg.cross(t, f1, dim=-1)


class Channel:
    """One phase-space channel of a view at p1 = (E1, 0, 0, y1): the legs T (thermal) drawn
    from their f laws, the legs K (kinematic) on the opposite side solved or from a map."""

    def __init__(self, term, thermal, kinematic):
        self.term = term
        self.T, self.K = tuple(thermal), tuple(kinematic)
        assert self.K, "a channel needs a kinematic leg"
        n_in, legs, particles = len(term.idxs_in), term.legs, term.particles
        self.observed = particles[legs[0]]
        self.t_parts = [particles[legs[k]] for k in self.T]
        self.k_parts = [particles[legs[k]] for k in self.K]
        # zeta: +1 T on the observed leg's side (or none), -1 across; K on the side opposite T
        self.zeta = -1.0 if self.T and self.T[0] >= n_in else 1.0
        assert (self.K[0] >= n_in) == (self.zeta > 0), "T and K on opposite sides"
        n_t, n_k = len(self.T), len(self.K)
        self.n_angle = 2 * n_t - 2 if n_t >= 2 else 0
        self.n_orient = 1 if n_t and n_k >= 2 else 0
        reaction = term.reaction
        # the observed leg's side drawn, the other side mapped: s_K is the reaction's s
        s_k_is_s = bool(self.T) and self.zeta > 0
        if n_k == 1:
            self.mapping = None
        elif s_k_is_s:
            on_in = term.order[0] < len(reaction.idxs_in)
            custom = reaction.mapping if on_in else None
            self.mapping = (
                custom
                if custom is not None
                else TPropagatorMapping(integration_order=list(range(n_k - 1)), invariant_power=0.7)
            )
        else:
            self.mapping = TwoBodyDecay(com=True) if n_k == 2 else FastRamboMapping(n_k, False)
        self.window = n_t == 1 and n_k == 1
        if self.n_orient:
            self._invariant = Invariant(power=0.0)
        n_random = 0 if self.mapping is None else self.mapping.random_dim()
        self.dim = n_t + self.n_angle + self.n_orient + n_random
        # a flow needs two coordinates and the plain f law per |p| (a window's moves with the row)
        self.flowable = self.dim >= 2 and not self.window

    def _line(self, y1, E_P, P_abs, MT2):
        """(A, B) of s_K = A - zeta B c at P_T's energy, |P_T| and mass^2."""
        m1 = pad_like(self.observed.mass, y1)
        A = m1.square() + MT2 + 2 * self.zeta * self.observed.get_energy(y1) * E_P
        return A, 2 * y1.clamp(min=self.term.tiny) * P_abs

    def _mk2(self, y1):
        """(B, 1) the window's target s_K: the lone K leg's m^2."""
        return pad_like(self.k_parts[0].mass, y1).square()

    def _window(self, y1):
        """(window, open) of the lone T leg's |p| where s_K = _mk2 has a polar solution."""
        part = self.t_parts[0]
        mk2 = self._mk2(y1)
        E1, y1c = self.observed.get_energy(y1), y1.clamp(min=self.term.tiny)
        m1, mt = pad_like(self.observed.mass, y1), pad_like(part.mass, y1)
        a = self.zeta * (mk2 - m1.square() - mt.square()) / 2
        open_ = a > m1 * mt
        root = (a.square() - (m1 * mt).square()).clamp(min=0).sqrt()
        span = y1c * a + E1 * root  # m1^2 y_hi, and |E1^2 m_T^2 - a^2| / y_lo
        y_lo = ((E1 * mt).square() - a.square()).abs() / span
        y_hi = torch.where(m1 > 0, span / m1.square(), math.inf)
        window = part.window(y_lo.where(open_, 1.0), y_hi.where(open_, 2.0))
        return window, open_ & window.log_mass.isfinite()

    def _window_log_prob(self, y, y1):
        """The lone windowed T leg's log law per dy."""
        window, open_ = self._window(y1)
        return window.log_prob(y).where(open_, -math.inf)

    def _draw_thermal(self, nsamples, y1):
        """(ys, log laws per dy, ok) of the T legs' |p| (B, N); ok False on a closed window."""
        if not self.window:
            return (*self._draw_plain(nsamples), True)
        window, open_ = self._window(y1)
        y, log_q = window.sample(nsamples)
        return [y], [log_q], open_

    def _draw_plain(self, nsamples):
        """(ys, log_probs) of nsamples f draws per T leg, one sampler call per species."""
        out, idxs = [None] * len(self.T), [self.term.legs[k] for k in self.T]
        for i in dict.fromkeys(idxs):
            legs = [j for j, q in enumerate(idxs) if q == i]
            y, log_prob = self.term.particles[i].sample(nsamples * len(legs))
            parts = zip(legs, y.split(nsamples, -1), log_prob.split(nsamples, -1), strict=True)
            for j, y_j, lp_j in parts:
                out[j] = (y_j, lp_j)
        return [y for y, _ in out], [lp for _, lp in out]

    def _unit_base(self, ys, log_laws):
        """Per T leg map_to_unit's (u, log du/dy), and the flow base's log density at ys."""
        to_unit = [map_to_unit(part, y) for part, y in zip(self.t_parts, ys, strict=True)]
        log_base = sum((lp - ld for lp, (_, ld) in zip(log_laws, to_unit, strict=True)), 0.0)
        return to_unit, log_base

    def base_log_prob(self, u):
        """The flow base's log density at u (..., dim): f per |p| column, the rest uniform."""
        log_q = 0.0
        for k, part in enumerate(self.t_parts):
            y, log_dy = map_from_unit(part, u[..., k])
            log_q = log_q + part.get_log_prob(y) + log_dy
        return log_q

    def _mt2(self, y1, E_P, P_abs):
        """The T legs' invariant mass^2 (B, N): the lone leg's m^2, or (E_P - |P|)(E_P + |P|)."""
        if len(self.T) == 1:
            return pad_like(self.t_parts[0].mass, y1).square()
        return (E_P - P_abs) * (E_P + P_abs)

    def draw(self, nsamples, y1, flow=None):
        """ChannelDraw of nsamples per row y1 (B, 1), pushed through flow if given."""
        ys, log_laws, ok = self._draw_thermal(nsamples, y1)
        n_t = len(self.T)
        cols = torch.rand((y1.shape[0], nsamples, self.dim - n_t), device=y1.device, dtype=y1.dtype)
        coords, log_flow = None, 0.0
        if flow is not None:
            to_unit, log_base = self._unit_base(ys, log_laws)
            u = torch.cat([*(u_k.unsqueeze(-1) for u_k, _ in to_unit), cols], dim=-1)
            v, det_flow = flow.push(y1, u)
            back = [map_from_unit(part, v[..., k]) for k, part in enumerate(self.t_parts)]
            ys, cols = [y for y, _ in back], v[..., n_t:]
            # the unit map's Jacobian pair per |p| and the flow's volume change
            pairs = zip(to_unit, back, strict=True)
            log_flow = det_flow.log() + sum((a + b for (_, a), (_, b) in pairs), 0.0)
            coords = (v, (log_base - det_flow.log()).detach())
        p, log_kin, valid = self._event(ys, cols, y1)
        # each law at its draw before the flow, dPi after: the Jacobian pair carries the rest
        log_t = sum(
            (_leg_log_density(*a) for a in zip(self.t_parts, ys, log_laws, strict=True)), 0.0
        )
        det = (log_kin - log_t + log_flow).exp()
        keep = valid & ok & torch.isfinite(det) & (det > 0)
        p = p.masked_fill(~keep.unsqueeze(-1).unsqueeze(-1), 0.0)
        return ChannelDraw(p, det.where(keep, 0.0), coords)

    @staticmethod
    def _config(ys, angles):
        """The T legs' 3-momenta (..., n_t, 3) at |p| ys, first on +z, second in the xz plane."""
        one, zero = torch.ones_like(ys[0]), torch.zeros_like(ys[0])
        dirs = [torch.stack([zero, zero, one], dim=-1)]
        if len(ys) >= 2:
            c = 2 * angles[..., 0] - 1
            dirs.append(torch.stack([(1 - c.square()).clamp(min=0).sqrt(), zero, c], dim=-1))
        for k in range(len(ys) - 2):
            c, phi = 2 * angles[..., 1 + 2 * k] - 1, 2 * math.pi * angles[..., 2 + 2 * k]
            s = (1 - c.square()).clamp(min=0).sqrt()
            dirs.append(torch.stack([s * phi.cos(), s * phi.sin(), c], dim=-1))
        return torch.stack([y.unsqueeze(-1) * d for y, d in zip(ys, dirs, strict=True)], dim=-2)

    def _turn(self, vecs, target, roll):
        """vecs turned rigidly: P_T along target, the first leg's transverse part at roll."""
        if roll is None:
            return vecs.norm(dim=-1, keepdim=True) * target.unsqueeze(-2)
        tiny = self.term.tiny
        P = vecs.sum(dim=-2)
        axis = P / P.norm(dim=-1, keepdim=True).clamp(min=tiny)
        lead = vecs[..., 0, :]
        e1 = lead - (lead * axis).sum(-1, keepdim=True) * axis
        e1 = e1 / e1.norm(dim=-1, keepdim=True).clamp(min=tiny)
        e2 = torch.linalg.cross(axis, e1, dim=-1)
        f1, f2 = _roll_frame(target, tiny)
        c, s = roll.cos().unsqueeze(-1), roll.sin().unsqueeze(-1)
        g1, g2 = c * f1 + s * f2, c * f2 - s * f1
        comps = [(vecs * e.unsqueeze(-2)).sum(dim=-1, keepdim=True) for e in (e1, e2, axis)]
        return sum(x * g.unsqueeze(-2) for x, g in zip(comps, (g1, g2, target), strict=True))

    def _invariant_map(self, u, lo, hi):
        """(s_K, log ds_K/du) of the orientation column u, flat on [lo, hi]."""
        out = self._invariant.map_forward([x.reshape(-1).detach() for x in (u, lo, hi)])
        return out[0].view_as(u), out.det.view_as(u).log()

    def _invariant_inverse(self, s_k, lo, hi):
        """(u, log ds_K/du) of _invariant_map at s_K (B, M)."""
        inv = self._invariant.map_inverse([x.reshape(-1).contiguous() for x in (s_k, lo, hi)])
        return inv[0].view_as(s_k), (1 / inv.det.view_as(s_k)).log()

    def _window_s_k(self, A, B, y1):
        """(lo, hi, ok) of s_K's reachable window above K's threshold; closed: [A, A + 1]."""
        threshold = sum(pad_like(part.mass, y1) for part in self.k_parts).square()
        lo, hi = torch.maximum(A - B, threshold), A + B
        ok = hi > lo
        return lo.where(ok, A), hi.where(ok, A + 1.0), ok

    def _event(self, ys, cols, y1):
        """(p (B, N, legs, 4), log kinematic det, valid) at the T legs' |p| ys and columns cols."""
        term = self.term
        shape = cols.shape[:-1]
        n_t, n_k = len(self.T), len(self.K)
        p1 = term._p1(y1).expand(*shape, 4)
        out = [p1] + [None] * (len(term.legs) - 1)
        if not n_t:  # a decay: K in the observed leg's rest frame, the boost of the reflected p1
            e_cm = self.observed.mass.unsqueeze(-1).expand(shape)
            reflected = torch.cat([p1[..., :1], -p1[..., 1:]], dim=-1)
            frame_to_lab = restframe_boost(reflected, e_cm.unsqueeze(-1))
            log_kin, valid = 0.0, torch.ones(shape, dtype=torch.bool, device=y1.device)
        else:
            E_t = [part.get_energy(y) for part, y in zip(self.t_parts, ys, strict=True)]
            angles = cols[..., : self.n_angle]
            vecs = self._config(ys, angles)
            E_P, P_abs = sum(E_t), vecs.sum(dim=-2).norm(dim=-1)
            A, B = self._line(y1, E_P, P_abs, self._mt2(y1, E_P, P_abs))
            if n_k == 1:  # int dc 2 pi delta(s_K - m_K^2) per the isotropic 1/2: pi/B
                c = self.zeta * (A - self._mk2(y1)) / B
                log_kin, valid = (math.pi / B).log(), c.abs() <= 1
            else:  # the orientation density B dc/ds_K per the isotropic 1/2
                lo, hi, valid = self._window_s_k(A, B, y1)
                s_k, log_ds_k = self._invariant_map(cols[..., self.n_angle], lo, hi)
                c = self.zeta * (A - s_k) / B
                log_kin = log_ds_k - (2 * B).log()
            c = c.clamp(-1.0, 1.0)
            psi = 2 * math.pi * torch.rand_like(c)  # the gauge
            sin = (1 - c.square()).clamp(min=0).sqrt()
            target = torch.stack([sin * psi.cos(), sin * psi.sin(), c], dim=-1)
            roll = 2 * math.pi * angles[..., -1] if n_t >= 2 else None
            vecs = self._turn(vecs, target, roll)
            p_t = torch.cat([torch.stack(E_t, dim=-1).unsqueeze(-1), vecs], dim=-1)
            for j, k in enumerate(self.T):
                out[k] = p_t[..., j, :]
            Q = self.zeta * p1 + p_t.sum(dim=-2)  # K's total: zeta (p1 + zeta P_T)
            valid = valid & (Q[..., 0] > 0)
            if n_k >= 2:
                e_cm = invariant_mass(Q)
                _, frame_to_lab = trafo_to_z_axis(p1, Q, e_cm.unsqueeze(-1))
        if n_k == 1:
            out[self.K[0]] = Q
        else:  # K in Q's rest frame, p1 along +z
            masses = [part.mass.unsqueeze(-1).expand(shape) for part in self.k_parts]
            randoms = cols[..., cols.shape[-1] - self.mapping.random_dim() :].unbind(dim=-1)
            inputs = [x.reshape(-1).detach() for x in (*randoms, e_cm, *masses)]
            p_k, det_k = _map_forward(self.mapping, inputs)
            p_k = matmul_small(p_k.view(*shape, n_k, 4), frame_to_lab.transpose(-1, -2))
            log_kin = log_kin + det_k.view(shape).log() + (4 - 3 * n_k) * math.log(2 * math.pi)
            for j, k in enumerate(self.K):
                out[k] = p_k[..., j, :]
        return torch.stack(out, dim=-2), log_kin, valid

    @torch.no_grad()
    def log_density(self, p, y1, log_qs=None, coords=False):
        """(log density per dmu at p (B, M, legs, 4), -inf off reach; with coords chart v and
        base log density). NaN at zeroed events: the callers mask them."""
        tiny = self.term.tiny
        n_t, n_k = len(self.T), len(self.K)
        ys = [p[..., k, 1:].norm(dim=-1) for k in self.T]
        log_laws = []
        for k, part, y in zip(self.T, self.t_parts, ys, strict=True):
            if self.window:
                log_laws.append(self._window_log_prob(y, y1))
            elif log_qs is None:
                log_laws.append(part.get_log_prob(y))
            else:  # _leg_values' per dPi, back to the law per dy
                log_laws.append(log_qs[k] - LOG_ANGLE_DENSITY + _log_dPi(y, part.get_energy(y)))
        legs = zip(self.t_parts, ys, log_laws, strict=True)
        log_q = sum((_leg_log_density(*a) for a in legs), 0.0)
        p1, cols = p[..., 0, :], []
        if not n_t:
            e_cm = pad_like(self.observed.mass, p[..., 0, 0]).expand(p.shape[:-2])
            lab_to_frame = restframe_boost(p1, e_cm.unsqueeze(-1))
            valid = True
        else:
            P = sum(p[..., k, :] for k in self.T)
            P_abs = P[..., 1:].norm(dim=-1)
            Q = self.zeta * p1 + P
            valid = Q[..., 0] > 0
            A, B = self._line(y1, P[..., 0], P_abs, self._mt2(y1, P[..., 0], P_abs))
            if n_k == 1:
                log_q = log_q + (B / math.pi).log()
            else:
                Q_abs = Q[..., 1:].norm(dim=-1)
                s_k = (Q[..., 0] - Q_abs) * (Q[..., 0] + Q_abs)
                lo, hi, ok = self._window_s_k(A, B, y1)
                valid = valid & ok & (s_k >= lo) & (s_k <= hi)
                u, log_ds_k = self._invariant_inverse(s_k.clamp(lo, hi), lo, hi)
                log_q = log_q + (2 * B).log() - log_ds_k
            if coords and n_t >= 2:
                cols += self._angle_columns(p, P, tiny)
            if n_k >= 2:
                cols.append(u)
                e_cm = invariant_mass(Q)
                lab_to_frame, _ = trafo_to_z_axis(p1, Q, e_cm.unsqueeze(-1))
        if n_k >= 2:
            masses = [part.mass for part in self.k_parts]
            p_k = _legs(p, self.K)
            log_map, randoms = _map_inverse(self.mapping, lab_to_frame, p_k, e_cm, masses)
            log_q = log_q + log_map
            cols += list(randoms.unbind(dim=-1))
        log_q = log_q.where(valid, -math.inf) if torch.is_tensor(valid) else log_q
        if not coords:
            return log_q, None, None
        to_unit, log_base = self._unit_base(ys, log_laws)
        v = torch.stack([u_k for u_k, _ in to_unit] + cols, dim=-1)
        return log_q, v, log_base + torch.zeros_like(log_q)

    def _angle_columns(self, p, P, tiny):
        """The relative-angle and roll columns (_config, _turn) of the T legs at the events p."""
        dirs = [
            p[..., k, 1:] / p[..., k, 1:].norm(dim=-1, keepdim=True).clamp(min=tiny) for k in self.T
        ]
        n1, n2 = dirs[0], dirs[1]
        c12 = (n1 * n2).sum(-1)
        cols = [(c12.clamp(-1.0, 1.0) + 1) / 2]
        x = n2 - c12.unsqueeze(-1) * n1
        x = x / x.norm(dim=-1, keepdim=True).clamp(min=tiny)
        y = torch.linalg.cross(n1, x, dim=-1)
        for nk in dirs[2:]:
            c = (nk * n1).sum(-1).clamp(-1.0, 1.0)
            phi = torch.atan2((nk * y).sum(-1), (nk * x).sum(-1))
            cols += [(c + 1) / 2, torch.remainder(phi, 2 * math.pi) / (2 * math.pi)]
        t = P[..., 1:] / P[..., 1:].norm(dim=-1, keepdim=True).clamp(min=tiny)
        f1, f2 = _roll_frame(t, tiny)
        lead = n1 - (n1 * t).sum(-1, keepdim=True) * t
        roll = torch.atan2((lead * f2).sum(-1), (lead * f1).sum(-1))
        return cols + [torch.remainder(roll, 2 * math.pi) / (2 * math.pi)]


class CollisionTerm:
    """A reaction seen from its leg observed, which goes first with its side:
    C = count / (2 E1 g1) int dmu |M|^2 (gain - loss)."""

    def __init__(self, reaction, particles, observed=0, species=None):
        self.reaction, self.particles = reaction, particles
        canon = reaction.idxs_in + reaction.idxs_out
        n_in = len(reaction.idxs_in)
        own, other = range(n_in), range(n_in, len(canon))
        if observed >= n_in:
            own, other = other, own
        # the observed particle first on the other side: the t-map's first leg, elastic forward peak
        other = sorted(other, key=lambda k: canon[k] != canon[observed])
        # canonical per view leg
        self.order = (observed, *(k for k in own if k != observed), *other)
        self.idxs_in = tuple(canon[k] for k in self.order[: len(own)])
        self.idxs_out = tuple(canon[k] for k in self.order[len(own) :])
        self.legs = self.idxs_in + self.idxs_out
        n, n_side = len(self.legs), len(self.idxs_in)
        identity = self.order == tuple(range(n))
        self._to_canonical = None if identity else sorted(range(n), key=self.order.__getitem__)
        self.count = self.idxs_in.count(self.idxs_in[0])
        self.species = tuple((species or {}).get(i, i) for i in self.legs)
        self.tiny = particles[0].tiny
        self.f_eval_floor = None  # f read flat below this |p|; None: the particles' eps
        # backward: the other side drawn, the partners solved; none at a decay's parent (no
        # partners, and a same-side solve would match one daughter's f of the product)
        self.channels = [Channel(self, range(1, n_side), range(n_side, n))]
        if n_side >= 2:
            self.channels.append(Channel(self, range(n_side, n), range(1, n_side)))
        self.backward_channel = False  # Bath.set_backward: the two-channel draw
        self.madnis = None  # MadnisFlows.build: its channels' flows (TermFlows); None: plain
        # set_mirror: the view whose forward channel draws the backward rows, and its leg maps
        self.mirror = self._mirror_order = self._mirror_back = None

    def __repr__(self):
        return "".join(map(str, self.idxs_in)) + "<->" + "".join(map(str, self.idxs_out))

    @property
    def name(self):
        """The reaction's class name; a subclass's own (a term with its own integrands)."""
        return type(self.reaction if type(self) is CollisionTerm else self).__name__

    @property
    def g1(self):
        return self.particles[self.species[0]].dofs

    def get_amplitude(self, p):
        """The reaction's |M|^2 at the events p (..., legs, 4) in this layout."""
        return self.reaction.get_amplitude(
            p if self._to_canonical is None else _legs(p, self._to_canonical)
        )

    def _weight(self, y1):
        """count / g1, and at a state of the observed species E1 / E_state (B, 1)."""
        weight = self.count / self.g1
        if self.species[0] == self.legs[0]:
            return weight
        host, state = self.particles[self.species[0]], self.particles[self.legs[0]]
        return weight * host.get_energy(y1) / state.get_energy(y1)

    def conserves(self, ip):
        """(number, energy) of species ip conserved: as often in as out; every leg ip."""
        n_in = len(self.idxs_in)
        number = self.species[:n_in].count(ip) == self.species[n_in:].count(ip)
        return number, all(s == ip for s in self.species)

    def strata(self, nsamples):
        """(forward, backward) draw counts: all forward, or half each (minimax) if two-channel."""
        if not self.backward_channel:
            return [nsamples, 0]
        assert len(self.channels) == 2, "a decay's parent view has no backward channel"
        assert nsamples >= 2, "the two-channel draw needs a draw in each channel"
        return [nsamples - nsamples // 2, nsamples // 2]

    def collision_contribution(self, nsamples, y1, occupancies=None):
        """integrands of nsamples events per row; occupancies {bath idx: y -> f} for get_f."""
        return self.integrands(y1, self.sample_events(nsamples, y1), occupancies)

    def sample_events(self, nsamples, y1, first=None):
        """EventDraw per row y1 (B, 1) at the balance-heuristic mixture density; first (mask (B,),
        events): backward rows' events, each taking one draw's slot."""
        assert first is None or self.backward_channel, "backward rows need the two-channel draw"
        flows = [None] * len(self.channels) if self.madnis is None else self.madnis.flows
        sizes = self.strata(nsamples)
        live = [c for c, n in enumerate(sizes) if n]
        draws = [self.channels[c].draw(sizes[c], y1, flows[c]) for c in live]
        p = torch.cat([d.p for d in draws], dim=1)
        at = p if first is None else torch.cat([p, first[1].unsqueeze(1)], dim=1)
        # the densities at the other's draws read the legs' f draws (and the first events')
        fs, log_qs = self._leg_values(at) if len(live) > 1 else (None, None)
        log_q, coords = [], []  # per live channel over at: its density with its flow; its coords
        for c, draw in zip(live, draws, strict=True):
            flow, lo, hi = flows[c], sum(sizes[:c]), sum(sizes[: c + 1])
            own = [-draw.det.log(), *(draw.coords or ())]  # its own draws: 1/det
            if at.shape[1] > hi - lo:  # at the other's draws and the first events: g
                rest = [torch.cat([x[:, :lo], x[:, hi:]], dim=1) for x in (at, *log_qs)]
                log_g, v, log_base = self.channels[c].log_density(
                    rest[0], y1, rest[1:], flow is not None
                )
                at_rest = [log_g]
                if flow is not None:  # off its reach, -inf at a dummy point of its chart
                    reach = torch.isfinite(log_g)
                    v, log_flow = flow.score_coords(y1, v, reach)
                    at_rest = [(log_g + log_flow - log_base).where(reach, -math.inf), v, log_flow]
                own = [
                    torch.cat([x[:, :lo], o, x[:, lo:]], dim=1)
                    for o, x in zip(own, at_rest, strict=True)
                ]
            log_q.append(own[0])
            coords.append(own[1:] or None)
        live_sizes = [sizes[c] for c in live]
        failed = None
        if first is not None:
            failed = self._include_first(first, live_sizes, p, log_q, coords, fs + log_qs)
        log_n = [math.log(n) for n in live_sizes]
        with torch.no_grad():
            pool = [q[:, :nsamples] for q in log_q]
            log_mix = _log_mix(pool, live_sizes)
        det = (math.log(nsamples) - log_mix).exp()
        keep = (det > 0) & torch.isfinite(det)
        p = p.masked_fill(~keep.unsqueeze(-1).unsqueeze(-1), 0.0)
        if fs is not None:
            fs, log_qs = [x[:, :nsamples] for x in fs], [x[:, :nsamples] for x in log_qs]
        if any(xc is not None for xc in coords):
            flowed, fixed = [], None
            for c, xc, q, n in zip(live, coords, pool, log_n, strict=True):
                share = n - math.log(nsamples)
                if xc is None:
                    fixed = q + share
                else:
                    v, log_flow = (x[:, :nsamples] for x in xc)
                    flowed.append((c, v, q - log_flow, share))
            self.madnis.record(log_mix - math.log(nsamples), flowed, fixed)
        return EventDraw(p, det.where(keep, 0.0), fs, log_qs, sizes, failed)

    @torch.no_grad()
    def _include_first(self, first, sizes, p, log_q, coords, per_leg):
        """In place: each masked row's first event (the column after the pool) takes a uniform
        slot of a channel drawn by responsibility; returns the masked rows no channel reaches."""
        # the overwritten draw is independent of the rest: the draw keeps its law given the row
        mask, events = first
        n = sum(sizes)
        lw = [q[:, n] for q in log_q]
        log_mix = _log_mix(lw, sizes)
        ok = mask & torch.isfinite(log_mix)
        alpha_f = (lw[0] + math.log(sizes[0]) - log_mix).exp()
        u = torch.rand((2, *mask.shape), device=p.device, dtype=p.dtype)
        backward = u[0] >= alpha_f
        n_c = torch.where(backward, sizes[1], sizes[0])
        slot = (u[1] * n_c).long().clamp(max=n_c - 1) + torch.where(backward, sizes[0], 0)
        # every row computed, the ok ones written: no host sync on the row count
        at = (torch.arange(len(slot), device=slot.device), slot)
        p[at] = torch.where(ok.view(-1, 1, 1), events, p[at])
        tensors = [*log_q, *per_leg, *(x for c in coords if c is not None for x in c)]
        for x in tensors:
            x[at] = torch.where(ok.view(-1, *([1] * (x.dim() - 2))), x[:, n], x[at])
        return mask & ~ok

    def set_mirror(self, on):
        """Backward rows on or off: the mirror is the reaction seen from the other side."""
        self.mirror = self._mirror_order = self._mirror_back = None
        if not on:
            return
        b = self.order[len(self.idxs_in)]
        self.mirror = CollisionTerm(self.reaction, self.particles, b)
        position = {c: k for k, c in enumerate(self.order)}
        self._mirror_order = [position[c] for c in self.mirror.order]  # p_mirror = _legs(p, ...)
        self._mirror_back = sorted(range(len(self.order)), key=self._mirror_order.__getitem__)

    @staticmethod
    def _lead_onto_z(p, tiny):
        """(p turned by _onto_z so that leg 0 is on +z, its |p|, ok)."""
        vecs = p[..., 1:]
        y = vecs[..., 0, :].norm(dim=-1)
        n = vecs[..., 0, :] / y.clamp(min=tiny).unsqueeze(-1)
        vecs, ok = _onto_z(vecs, n)
        return torch.cat([p[..., :1], vecs], dim=-1), y, ok & (y > 0)

    @torch.no_grad()
    def sample_backward(self, n):
        """(y1 (B,), p (B, legs, 4), valid (B,)): one flow-free mirror draw per prepared row,
        turned so the observed leg is on +z; invalid: y1 = 1, momenta zeroed."""
        mirror = self.mirror
        y_b, _ = mirror.particles[mirror.idxs_in[0]].sample(1)
        assert y_b.shape[0] == n, "one backward row per prepared row"
        draw = mirror.channels[0].draw(1, y_b)
        p, y1, ok = self._lead_onto_z(_legs(draw.p, self._mirror_back), self.tiny)
        valid = (draw.det > 0) & ok & torch.isfinite(y1)
        y1 = y1.where(valid, 1.0)
        p[..., 0, :] = self._p1(y1)  # on +z exactly
        p = p.masked_fill(~valid.unsqueeze(-1).unsqueeze(-1), 0.0)
        return y1.reshape(-1), p.flatten(0, 1), valid.reshape(-1)

    @torch.no_grad()
    def backward_log_density(self, p, y1, log_qs):
        """log of sample_backward's density per dy1 dmu at the events p, -inf off its reach."""
        # dPi_1 dmu = dPi_b dmu_b: b's f draw per dPi x the mirror's forward channel
        order = self._mirror_order
        q, y_b, ok = self._lead_onto_z(_legs(p, order), self.tiny)
        qs = [log_qs[k] for k in order]
        log_q = self.mirror.channels[0].log_density(q, y_b, qs)[0].where(ok, -math.inf)
        E1 = self.particles[self.idxs_in[0]].get_energy(y1)
        return log_q + qs[0] + 2 * y1.clamp(min=self.tiny).log() - (4 * math.pi**2 * E1).log()

    @torch.no_grad()
    def backward_weights(self, draw, y1):
        """(B, N) backward density x det per draw: its mean is the backward rows' density at y1."""
        assert draw.log_qs is not None, "a backward density needs the two-channel draw"
        log_q = self.backward_log_density(draw.p, y1, draw.log_qs)
        return torch.where(draw.det > 0, log_q.exp() * draw.det, 0.0)

    def integrands(self, y1, draw, occupancies=None, pinned=None):
        """{net, gain, loss, stiffness} (B, N) of an EventDraw; for pinned "response"
        (2S, B, N)."""
        p, det = draw.p, draw.det
        ys, fs, blocked = self.occupations(p, occupancies, draw.fs)
        Lambda, Lambda_gain, Lambda_loss, stiffness_Lambda = self.statistical_factors(fs, blocked)
        # |M|^2 only on the phase space: a dropped row's zeroed momenta are 0/0 in any propagator
        amplitude = torch.where(det > 0, self.get_amplitude(p), 0.0)
        prefactor = amplitude * det * self._weight(y1)
        out = {
            "net": prefactor * Lambda,
            "gain": prefactor * Lambda_gain,
            "loss": prefactor * Lambda_loss,
            "stiffness": prefactor * stiffness_Lambda,
        }
        if pinned is not None:
            out["response"] = prefactor * self._response(
                ys, fs, blocked, Lambda_gain, Lambda_loss, pinned
            )
        return out

    def _leg_values(self, p):
        """Per leg f (EventDraw.fs) and its f draw's log density per dPi at the true |p|."""
        fs, log_qs = [], []
        for i, y in zip(self.legs, self._leg_momenta(p, floor=False), strict=True):
            leg = self.particles[i]
            f, log_prob = leg.get_f_and_log_prob(y)
            if self.f_eval_floor is not None:
                floor = y.new_full((y.shape[0], 1), self.f_eval_floor)
                f = torch.where(y < self.f_eval_floor, leg.get_f(floor), f)
            fs.append(f)
            log_qs.append(_leg_log_density(leg, y, log_prob))
        return fs, log_qs

    def _p1(self, y1):
        zero = torch.zeros_like(y1)
        return torch.stack([self.particles[self.idxs_in[0]].get_energy(y1), zero, zero, y1], dim=-1)

    def _leg_momenta(self, p, floor=True):
        ys = p[..., 1:].square().sum(dim=-1).clamp(min=self.tiny).sqrt()
        if floor and self.f_eval_floor is not None:
            ys = ys.clamp(min=self.f_eval_floor)
        return ys.unbind(dim=-1)

    def leg_response(self, ys, fs, blocked, ip, particle):
        """(d ln gain, d ln loss) (..., M) under d ln f = pin modes on ip's legs; None if none."""
        n_in = len(self.idxs_in)
        r_gain = r_loss = None
        legs = zip(self.species, ys, fs, blocked, strict=True)
        for k, (s, y, f, b) in enumerate(legs):
            if s != ip:
                continue
            m = particle.pin_modes(y, f)
            blk = (particle.sign * f / b.clamp(min=self.tiny)).unsqueeze(-1) * m
            d_gain, d_loss = (blk, m) if k < n_in else (m, blk)
            r_gain = d_gain if r_gain is None else r_gain + d_gain
            r_loss = d_loss if r_loss is None else r_loss + d_loss
        return r_gain, r_loss

    def _response(self, ys, fs, blocked, gain, loss, pinned):
        """(2S, B, N): the net's response to each pinned species' pin modes, padded to 2."""
        rows = []
        for ip, particle in pinned:
            r_gain, r_loss = self.leg_response(ys, fs, blocked, ip, particle)
            resp = gain.new_zeros(2, *gain.shape)
            if r_gain is not None:
                net = gain.unsqueeze(-1) * r_gain - loss.unsqueeze(-1) * r_loss
                resp[: net.shape[-1]] = net.movedim(-1, 0)
            rows.append(resp)
        return torch.cat(rows)

    def occupations(self, p, occupancies=None, fs=None):
        """(ys, fs, 1 +- f) per leg of the events p; occupancies replace get_f, fs: f at hand."""
        idxs = self.legs
        ys = self._leg_momenta(p)
        occupancies = occupancies or {}
        if fs is None:
            get_f = {i: self.particles[i].get_f for i in idxs} | occupancies
            fs = [get_f[idx](y) for idx, y in zip(idxs, ys, strict=True)]
        else:
            fs = [
                occupancies[i](y) if i in occupancies else f
                for i, y, f in zip(idxs, ys, fs, strict=True)
            ]
        blocked = [1 + self.particles[idx].sign * f for idx, f in zip(idxs, fs, strict=True)]
        return ys, fs, blocked

    def statistical_factors(self, fs, blocked):
        """(net, gain, loss, stiffness) Lambda from the per-leg f and 1 +- f (occupations)."""
        n_in = len(self.idxs_in)
        f_in, f_out = fs[:n_in], fs[n_in:]
        blocked_in, blocked_out = blocked[:n_in], blocked[n_in:]

        # df1/dt = gain - loss for the observed leg: gain = f_out*(1+-f_in), loss = f_in*(1+-f_out)
        Lambda_gain = math.prod(f_out + blocked_in)
        Lambda_loss = math.prod(f_in + blocked_out)

        # net is affine in f1: stiffness = -d(net)/df1, folded without leg 1's factor: no division
        sign1 = self.particles[self.idxs_in[0]].sign
        loss_ex1 = math.prod(f_in[1:] + blocked_out)
        gain_ex1 = math.prod(f_out + blocked_in[1:])
        return Lambda_gain - Lambda_loss, Lambda_gain, Lambda_loss, loss_ex1 - sign1 * gain_ex1
