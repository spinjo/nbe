import functools
import itertools
import math
from dataclasses import dataclass

import torch
from madspace import FastRamboMapping, Invariant, TPropagatorMapping, TwoBodyDecay

from beans.generator import pad_like
from beans.kinematics import (
    UNIFORM_ANGLE_DENSITY,
    get_mass,
    matmul_small,
    onshell_restframe_boost,
    trafo_to_z_axis,
)
from beans.madnis import MadnisFlows, map_from_unit, map_to_unit
from beans.particle import tilt_weight


def _mixture_shares(a, base, q, total):
    """beta (K,) on the simplex minimising the convex J = sum_r a_r / (base_r + total beta.q_r)."""
    K = q.shape[0]
    # from uniform each time, so a share near 0 can return; Douc et al. 2007's update
    beta = q.new_full((K,), 1.0 / K)
    for _ in range(200):
        mix = base + total * (beta.unsqueeze(-1) * q).sum(0)
        g = (a * total * q / mix.square()).sum(-1)
        beta = beta * g / (beta * g).sum()
    return beta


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
    # reverse rows need R(R_z n) = R_z R(n) R_z^-1 and R(R(n) z) = R(n)^-1, which this one has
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

    changing: torch.Tensor  # (Ns, 3) the terms that change a moment of the set
    response: torch.Tensor  # (Ns, 3, S, 2) their response to species s's pin mode m
    changes: tuple  # whether any term does; else the part is exactly m = m_hist
    dropped: tuple = (False, False, False)  # a conserving term left out: closed-form state


@dataclass(frozen=True)
class MomentSource:
    """A source unknown's step term parts, in step-term units."""

    response: dict  # {unknown: (Ns, M)} to the pin modes of each unknown it reads, itself included
    std: torch.Tensor | None = None  # its MC std per row; None: a closed form of the state


@dataclass(frozen=True)
class CollisionStepTerm:
    """Per-outer-sample Euler step term g_p*(C/H) in the particle's tilted measure, all (Ns,)."""

    step_term: torch.Tensor
    std: torch.Tensor
    kappa: torch.Tensor | None = None  # -d(C/H)/df at the observed leg, >=0, a rate on f
    row_weight: torch.Tensor | None = None  # 1 / the rows' draw density; None: the outer law
    moments: MomentParts | MomentSource | None = None  # a pinned species' or source's
    reverse: dict | None = None  # reverse-row telemetry


@dataclass(frozen=True)
class ReverseRows:
    """One species' outer rows under reverse_sampling_outer (Bath.draw_outer), all (Ns,)."""

    y: torch.Tensor
    proc: torch.Tensor  # index into procs of a reverse row's channel; -1: a row from p
    empty: torch.Tensor  # a reverse row whose attempt is invalid: weight 0, y a placeholder from p
    events: list  # per channel in procs: (Ns, legs, 4) reverse events, p1 on +z; None: an operator
    shares: list  # per channel in procs: its counted share of the rows; the rest from p
    procs: list  # the channels (Bath._reverse_channels)


@dataclass(frozen=True)
class RowDensity:
    """The density rho ReverseRows were drawn from, as their step-term draw estimates it, (Ns,)."""

    weight: torch.Tensor  # 1/rho, 0 at an empty row and at one whose first event no channel reaches
    qhat: list  # per channel in rows.procs: its reverse density (an operator's exact)
    p_out: torch.Tensor  # the outer law p at the rows


@dataclass(frozen=True)
class InnerDraw:
    """CollisionTerm.sample_inner's draw: p (B, N, legs, 4), det (B, N), 0 where dropped."""

    p: torch.Tensor
    det: torch.Tensor
    fs: list | None = None  # per leg f (_leg_values), where both channels draw
    log_qs: list | None = None  # per leg f-draw log density per dPi, likewise
    strata: list | None = None  # (forward, backward) counts
    failed: torch.Tensor | None = None  # (B,) rows whose first event no channel reaches


class Operator:
    """A closed-form, exact part of one species' collision term; law True: a reverse channel."""

    law = False

    @property
    def name(self):
        return type(self).__name__

    def conserves(self, ip):
        """(number, energy) of species ip it conserves; neither unless it says so."""
        return False, False

    def rates(self, y, hubble, pinned=None):
        """{net, gain, loss, kappa} (Ns,) of C/H at rows y; for pinned also "response" (2S, Ns)."""
        raise NotImplementedError

    def sample(self, n):
        raise NotImplementedError

    def density(self, y):
        raise NotImplementedError

    def sample_reverse(self, n):
        """n rows from the product law: no event, all valid."""
        y = self.sample(n).reshape(-1)
        return y, None, torch.ones_like(y, dtype=torch.bool)


@dataclass(frozen=True)
class CollisionBreakdown:
    """Per-outer-sample net/gain/loss collision rates normalized by H, all (Ns,). Diagnostic."""

    net: torch.Tensor
    gain: torch.Tensor
    loss: torch.Tensor
    net_std: torch.Tensor
    gain_std: torch.Tensor
    loss_std: torch.Tensor


class Bath:
    def __init__(self, particles, mP=None, mass0=None, madnis=None, clock=None):
        """H from the species' energy density and mP (mass0: the clock mass), or clock.hubble."""
        assert mP is None or clock is None, "H from mP or from a clock, not both"
        self.particles = particles
        self.mP = mP
        self.mass0 = mass0
        self.clock = clock
        # the reaction views, all and per species; the closed-form operators per species
        self.process_list = []
        self.process_list_by_particle = {ip: [] for ip in range(len(particles))}
        self.operators = {ip: [] for ip in range(len(particles))}

        self._shares = {}  # ip -> per-process share of the inner-MC budget, from the last commit
        self._pending_var = {}  # ip -> (P,) per-sample variances from the latest solve-path draw
        self._reverse_beta = {}  # ip -> reverse-row shares over _reverse_channels, last commit
        self._pending_reverse = {}  # ip -> _mixture_shares' inputs from the latest solve-path draw
        self.reverse_sampling_outer = False  # set_reverse_sampling
        self.reverse_sampling_inner = False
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
        """Species ip's inner-MC budget split by the committed shares, never the current draw's."""
        n_procs = len(self.process_list_by_particle[ip])
        if n_procs <= 1:
            return [nsamples] * n_procs
        shares = [1.0 / n_procs] * n_procs if uniform else self._process_shares(ip)
        counts = _largest_remainder(shares, nsamples)
        # a variance (correction=1) needs 2 samples: overspend rather than hand madspace a 0
        return [max(2, n) for n in counts]

    def _process_shares(self, ip):
        """The inner-MC shares over species ip's views: the last committed; uniform before."""
        n_procs = len(self.process_list_by_particle[ip])
        return self._shares.get(ip) or [1.0 / n_procs] * n_procs

    @torch.no_grad()
    def commit_allocation(self):
        """Adopt the pending splits: inner draws N_i ~ sigma_i, reverse rows by _mixture_shares."""
        for ip, var in self._pending_var.items():
            sigma = [math.sqrt(v) for v in var.tolist()]
            total = sum(sigma)
            if math.isfinite(total) and total > 0:  # else keep the previous split rather than crash
                self._shares[ip] = [s / total for s in sigma]
        for ip, inputs in self._pending_reverse.items():
            beta = _mixture_shares(*inputs).tolist()
            if all(map(math.isfinite, beta)):  # else (no row carried a rate) keep the previous
                self._reverse_beta[ip] = beta
        self._pending_var, self._pending_reverse = {}, {}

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

    def add_operator(self, ip, operator):
        """An Operator of species ip: a closed-form part of its collision term."""
        assert operator.name not in {op.name for op in self.operators[ip]}, "one per name"
        self.operators[ip].append(operator)

    def terms(self, ip):
        """Species ip's views, then its operators: the parts its step term sums."""
        return self.process_list_by_particle[ip] + self.operators[ip]

    def set_reverse_sampling(self, outer, inner):
        """collision.reverse_sampling_outer / _inner (PHASESPACE.md sec. 10)."""
        self.reverse_sampling_outer = bool(outer)
        self.reverse_sampling_inner = bool(inner)
        for proc in self.process_list:
            proc.backward_channel = self.reverse_sampling_inner
        for ip, procs in self.process_list_by_particle.items():
            reverse = self._reverse_channels(ip)
            for proc in procs:
                proc.set_mirror(proc in reverse)

    def _reverse_channels(self, ip):
        """Species ip's reverse channels: views with a backward channel, operators with a law."""
        if not self.reverse_sampling_outer:
            return []
        views = [p for p in self.process_list_by_particle[ip] if p.backward_channel]
        return views + [op for op in self.operators[ip] if op.law]

    def _reverse_shares(self, ip, procs):
        """The committed reverse shares over procs; uniform before the first commit."""
        beta = self._reverse_beta.get(ip)
        return beta if beta is not None else [1.0 / len(procs)] * len(procs)

    def allocation_shares(self):
        """Telemetry: the next draw's share_<ip> and beta_<ip>, where there are two or more."""
        out = {}
        for ip, procs in self.process_list_by_particle.items():
            if len(procs) > 1:
                out[f"share_{ip}"] = self._process_shares(ip)
            rev = self._reverse_channels(ip)
            if len(rev) > 1:
                out[f"beta_{ip}"] = self._reverse_shares(ip, rev)
        return out

    @torch.no_grad()
    def _pending_reverse_shares(self, ip, moments, rows, density):
        """Stash _mixture_shares' inputs: shares minimising the noise of species ip's closed
        moment parts (MomentParts.dropped); every other reader cancels against the same rows."""
        from beans.natgrad.moments import MomentEquations, moment_kinds, part_columns

        if len(rows.procs) < 2 or moments is None:
            return
        particle = self.particles[ip]
        kinds = moment_kinds(particle)
        closed = [c and d for c, d in zip(moments.changes, moments.dropped, strict=True)]
        if not any(closed[c] for cols in part_columns(kinds) for c in cols):
            return
        w = density.weight
        n_k, e_k = particle._prepared_moments()  # the units: the moments at the drawn state
        eq = MomentEquations.build(
            particle, kinds, rows.y, w, n_k, e_k, moments.changes, moments.dropped
        )
        # (k, Ns) per equation its closed parts' rate per row; a = sum_k rate_k^2 / rho
        rates = torch.where(eq.on_rows, 0.0, eq.collision_rates(particle, moments.changing))
        a = rates.sum(0).square().sum(0) * w  # 0 at an empty row; all 0: NaN, kept at commit
        reverse_share = sum(rows.shares)
        base = (1.0 - reverse_share) * density.p_out
        self._pending_reverse[ip] = (a, base, torch.stack(density.qhat), reverse_share)

    @torch.no_grad()
    def draw_outer(self, ip):
        """(y, ReverseRows or None) of species ip: half reverse rows at fixed counts, if any."""
        y = self.particles[ip].sample_outer(1)[0]
        procs = self._reverse_channels(ip)
        if not procs:
            return y, None
        y_flat = y.reshape(-1)
        n_rows = y_flat.numel()
        beta = self._reverse_shares(ip, procs)
        # a channel without rows keeps its qhat at every row, so its share can come back
        counts = _largest_remainder([0.5] + [b / 2 for b in beta], n_rows)
        # origin 0: p, 1 + i: channel i; Python-int counts, so no host sync
        perm = torch.randperm(n_rows, device=y.device)
        origin = sum((perm >= edge).long() for edge in itertools.accumulate(counts[:-1]))
        shares = [c / n_rows for c in counts[1:]]
        reverse, which = origin > 0, (origin - 1).clamp(min=0)
        events, y_rows = [], y_flat
        filled = torch.zeros_like(reverse)
        for i, proc in enumerate(procs):
            y_i, p_i, valid_i = proc.sample_reverse(n_rows)  # one attempt per row
            got = reverse & (which == i) & valid_i
            events.append(p_i)
            y_rows = torch.where(got, y_i, y_rows)
            filled = filled | got
        rows = ReverseRows(
            y=y_rows,
            proc=torch.where(filled, which, -1),
            empty=reverse & ~filled,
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
        """Per-outer-sample mean and standard error of a (mean, M2, count) summary."""
        var = m2 / (n - 1)
        # relative, or a tiny species' residuals would read as noise
        return mean, (var.clamp(min=self.tiny) / n).sqrt().clamp(min=self.eps * mean.abs())

    def process_keys(self):
        """One key per view: its name and legs."""
        keys = [f"{p.name}:{p!r}" for p in self.process_list]
        assert len(set(keys)) == len(keys), keys
        return keys

    def before_assemble(self, stepper, condition, dlogx, frozen, history, it):
        """Hook at each Picard iterate it, after the species' prepare, before the outer draws."""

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
                draw = proc.sample_inner(n_i, y1, first)
                pinned = self.pinned if "response" in keys else None
                results = proc.integrands(y1, draw, pinned=pinned)
                if j is not None:
                    q_sums[j] = q_sums[j] + proc.reverse_weights(draw, y1).sum(dim=-1)
                    failed = failed | draw.failed
                if for_training and proc.madnis is not None:
                    stashes[proc] = results["net"]
                chunk = [self._chunk_stats(results[k] / (2 * E1) / H, draw.strata) for k in keys]
                stats[i] = (
                    chunk if stats[i] is None else list(map(self._combine_stats, stats[i], chunk))
                )
        density = None
        if rows is not None:
            # a view's density at the rows is its draws' mean reverse weight, an operator's exact
            qhat = [
                s / (counts[procs.index(ch)] * accumulate) if ch in procs else ch.density(rows.y)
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
        """(Ns,) 1 / the density species ip's rows y were drawn from."""
        if density is not None:
            return density.weight
        return 1.0 / self.particles[ip].outer_log_prob(y.reshape(-1)).exp()

    def _operator_rates(self, ip, y, keys):
        """Per operator of species ip ([value], [0]) per key at rows y; no response reads 0."""
        if not self.operators[ip]:
            return []
        hubble = self.get_hubble().reshape(-1)
        pinned = self.pinned if "response" in keys else None
        out = []
        for op in self.operators[ip]:
            rates = op.rates(y, hubble, pinned)
            if pinned is not None and "response" not in rates:
                rates["response"] = y.new_zeros(2 * len(pinned), len(y))
            values = [rates[k] for k in keys]
            out.append((values, [torch.zeros_like(v) for v in values]))
        return out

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
        p_out = self.particles[ip].outer_log_prob(rows.y).reshape(-1).exp()
        mix = sum(s * q for s, q in zip(rows.shares, qhat, strict=True))
        rho = (1.0 - sum(rows.shares)) * p_out + mix
        return RowDensity((1.0 / rho).masked_fill(rows.empty | failed, 0.0), qhat, p_out)

    def _moment_parts(self, ip, per_term, weight):
        """MomentParts of species ip from its per-term means (net first, response last)."""
        zero, zero_response = torch.zeros_like(weight), torch.zeros_like(per_term[0][0][-1])
        means = [m for m, _ in per_term]
        cons = [dict(zip("ne", t.conserves(ip), strict=True)) for t in self.terms(ip)]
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
        """CollisionStepTerm of species ip at y1 (prepared at B = Ns); feeds flows and shares."""
        y = y1.reshape(-1)  # (Ns,)
        particle = self.particles[ip]
        assert rows is None or rows.y.shape == y.shape, "rows of another draw"

        pinned = ip in {i for i, _ in self.pinned}
        keys = ("net", "kappa") + (("response",) if pinned else ())
        counts = self._allocation_counts(ip, nsamples)
        per_view, density = self._draw_species(
            ip, y.unsqueeze(-1), counts, accumulate, keys, True, rows=rows
        )
        per_term = per_view + self._operator_rates(ip, y, keys)
        (c_over_h, kappa_over_h, *_), (std, *_) = self._total(per_term)

        # tilt_weight on the energy directly: g_weight would rebuild it
        E1 = particle.get_energy(y)
        weight = tilt_weight(y**2, E1.clamp(min=self.tiny), particle.g_power)
        row_weight = None if density is None else density.weight
        step_term = weight * c_over_h
        if len(counts) > 1:
            # undoing the 1/N in the standard error leaves what one more sample of each process buys
            w = weight * self._row_weight(ip, y, density)
            self._pending_var[ip] = torch.stack(
                [
                    (w * s[0]).square().sum() * (n_i * accumulate)
                    for (_, s), n_i in zip(per_view, counts, strict=True)
                ]
            )
        moments = self._moment_parts(ip, per_term, weight) if pinned else None
        if density is not None:
            self._pending_reverse_shares(ip, moments, rows, density)
        # kappa carries no g_p weight (it cancels in d(step_term)/dg); clamped >=0 for explicit-in-f
        return CollisionStepTerm(
            step_term=step_term,
            std=weight * std,
            kappa=kappa_over_h.clamp(min=0.0),
            row_weight=row_weight,
            moments=moments,
            reverse=None if density is None else self._reverse_stats(rows, density),
        )

    @staticmethod
    def _reverse_stats(rows, density):
        """Telemetry: reverse and empty row shares, the Kish fraction of p/rho."""
        w = density.weight
        ratio = density.p_out * w
        empty = w == 0
        is_reverse = (rows.proc >= 0) & ~empty
        n = ratio.numel()
        # 0-dim tensors: telemetry reads them, the solve path never waits on them
        return {
            "reverse_share": is_reverse.sum() / n,
            "empty_share": empty.sum() / n,
            "row_ess": ratio.sum().square() / ratio.square().sum() / n,
        }

    @torch.no_grad()
    def get_collision_breakdown(self, y1, nsamples, ip=0, accumulate=1):
        """Total and per-term CollisionBreakdown at y1, nsamples split evenly over the views."""
        keys = ("net", "gain", "loss")
        counts = self._allocation_counts(ip, nsamples, uniform=True)
        per_view, _ = self._draw_species(
            ip, y1.reshape(-1, 1), counts, accumulate, keys, for_training=False
        )
        per_term = per_view + self._operator_rates(ip, y1.reshape(-1), keys)
        names = dict(zip(self.process_list, self.process_keys(), strict=True))
        names |= {op: op.name for op in self.operators[ip]}
        means, stds = self._total(per_term)
        return CollisionBreakdown(*means, *stds), {
            names[t]: CollisionBreakdown(*m, *s)
            for t, (m, s) in zip(self.terms(ip), per_term, strict=True)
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
        self.tiny = particles[0].tiny
        self.s_channel = None  # set_s_channel: (m^2 getter, Gamma / m)

    def __repr__(self):
        return "".join(map(str, self.idxs_in)) + "->" + "".join(map(str, self.idxs_out))

    def set_s_channel(self, mass2, width):
        """An s-channel pole of this 2 -> 2: mass2() its m^2 (a float or (B,)), width Gamma / m."""
        assert len(self.idxs_in) == 2 and len(self.idxs_out) == 2, "s-channel map: 2 -> 2 only"
        self.s_channel = (mass2, float(width))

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
    """One phase-space channel of a view at p1 = (E1, 0, 0, y1) (PHASESPACE.md sec. 3, 11)."""

    def __init__(self, term, thermal, kinematic):
        self.term = term
        self.T, self.K = tuple(thermal), tuple(kinematic)
        assert self.K, "a channel needs a kinematic leg"
        n_in, legs, particles = len(term.idxs_in), term.legs, term.particles
        self.anchor = particles[legs[0]]
        self.t_parts = [particles[legs[k]] for k in self.T]
        self.k_parts = [particles[legs[k]] for k in self.K]
        self.sigma_t = -1.0 if self.T and self.T[0] >= n_in else 1.0
        self.sigma_k = -1.0 if self.K[0] >= n_in else 1.0
        n_t, n_k = len(self.T), len(self.K)
        self.n_angle = 2 * n_t - 2 if n_t >= 2 else 0
        self.n_orient = 1 if n_t and n_k >= 2 else 0
        reaction = term.reaction
        # the anchor's side drawn, the other side mapped: Q^2 is the reaction's s
        q_is_s = bool(self.T) and self.sigma_t > 0 and self.sigma_k < 0
        if n_k == 1:
            self.mapping = None
        elif q_is_s:
            on_in = term.order[0] < len(reaction.idxs_in)
            custom = reaction.mapping if on_in else None
            self.mapping = (
                custom
                if custom is not None
                else TPropagatorMapping(integration_order=list(range(n_k - 1)), invariant_power=0.7)
            )
        else:
            self.mapping = TwoBodyDecay(com=True) if n_k == 2 else FastRamboMapping(n_k, False)
        self.pole = reaction.s_channel if q_is_s else None
        self.window = n_t == 1 and (n_k == 1 or self.pole is not None)
        if self.n_orient:
            pole = {} if self.pole is None else {"mass": 1.0, "width": self.pole[1]}
            self._invariant = Invariant(power=0.0, **pole)  # Q^2 / m^2 at a pole
        n_random = 0 if self.mapping is None else self.mapping.random_dim()
        self.dim = n_t + self.n_angle + self.n_orient + n_random
        # a flow needs two coordinates and the plain f law per |p| (a window's moves with the row)
        self.flowable = self.dim >= 2 and not self.window

    def _line(self, y1, E_P, P_abs, MT2):
        """(A, B) of Q^2 = A - sigma_T B c at P_T's energy, |P_T| and mass^2."""
        m1 = pad_like(self.anchor.mass, y1)
        A = m1.square() + MT2 + 2 * self.sigma_t * self.anchor.get_energy(y1) * E_P
        return A, 2 * y1.clamp(min=self.term.tiny) * P_abs

    def _mk2(self, y1):
        """(B, 1) the window's target Q^2: m_K^2, or the pole's m^2."""
        if self.pole is None:
            return pad_like(self.k_parts[0].mass, y1).square()
        mass2 = self.pole[0]()  # a float fills on the device: no host copy
        return pad_like(mass2, y1) if torch.is_tensor(mass2) else y1.new_full((1, 1), mass2)

    def _window(self, y1):
        """(window, open) of the lone T leg's |p| where Q^2 = _mk2 has a polar solution."""
        part = self.t_parts[0]
        mk2 = self._mk2(y1)
        E1, y1c = self.anchor.get_energy(y1), y1.clamp(min=self.term.tiny)
        m1, mt = pad_like(self.anchor.mass, y1), pad_like(part.mass, y1)
        a = self.sigma_t * (mk2 - m1.square() - mt.square()) / 2
        open_ = a > m1 * mt
        root = (a.square() - (m1 * mt).square()).clamp(min=0).sqrt()
        span = y1c * a + E1 * root  # m1^2 y_hi, and |E1^2 m_T^2 - a^2| / y_lo
        y_lo = ((E1 * mt).square() - a.square()).abs() / span
        y_hi = torch.where(m1 > 0, span / m1.square(), math.inf)
        window = part.window(y_lo.where(open_, 1.0), y_hi.where(open_, 2.0))
        return window, open_ & window.log_mass.isfinite()

    def _law_log_prob(self, y, y1, log_prob=None, window=None):
        """The lone windowed T leg's log law per dy: its window's, or at a pole half f, half it."""
        part = self.t_parts[0]
        window, open_ = window or self._window(y1)
        log_w = window.log_prob(y)
        if self.pole is None:
            return log_w.where(open_, -math.inf)
        log_f = part.get_log_prob(y) if log_prob is None else log_prob
        # on the window: the pair's Q^2 range at this |p| holds the pole
        A, B = self._line(y1, part.get_energy(y), y, pad_like(part.mass, y1).square())
        mk2 = self._mk2(y1)
        log_w = log_w.where((A - B <= mk2) & (mk2 <= A + B), -math.inf)
        return (torch.logaddexp(log_f, log_w) + math.log(0.5)).where(open_, log_f)

    def _draw_thermal(self, nsamples, y1):
        """(ys, log laws per dy, ok) of the T legs' |p| (B, N); ok False on a closed window."""
        if not self.window:
            return (*self._draw_plain(nsamples), True)
        part = self.t_parts[0]
        window, open_ = self._window(y1)
        y, log_q = window.sample(nsamples)
        if self.pole is None:
            return [y], [log_q], open_
        y_f, _ = part.sample(nsamples)
        y = torch.where(open_ & (torch.rand_like(y) < 0.5), y, y_f)
        return [y], [self._law_log_prob(y, y1, window=(window, open_))], True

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

    def _invariant_scale(self, y1):
        # the invariant map's unit: 1, or the pole's m^2
        return 1.0 if self.pole is None else self._mk2(y1)

    def _invariant_map(self, u, lo, hi, y1):
        """(Q^2, log dQ^2/du) of the orientation column u on [lo, hi]: flat or Breit-Wigner."""
        m2 = self._invariant_scale(y1)
        out = self._invariant.map_forward([x.reshape(-1).detach() for x in (u, lo / m2, hi / m2)])
        return out[0].view_as(u) * m2, (out.det.view_as(u) * m2).log()

    def _invariant_inverse(self, q2, lo, hi, y1):
        """(u, log dQ^2/du) of _invariant_map at Q^2 (B, M)."""
        m2 = self._invariant_scale(y1)
        args = [x.reshape(-1).contiguous() for x in (q2 / m2, lo / m2, hi / m2)]
        inv = self._invariant.map_inverse(args)
        return inv[0].view_as(q2), (m2 / inv.det.view_as(q2)).log()

    def _window_q2(self, A, B, y1):
        """(lo, hi, ok) of Q^2's reachable window above K's threshold; closed: [A, A + 1]."""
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
        if not n_t:  # a decay: K in the anchor's rest frame, the boost of the reflected p1
            e_cm = self.anchor.mass.unsqueeze(-1).expand(shape)
            reflected = torch.cat([p1[..., :1], -p1[..., 1:]], dim=-1)
            frame_to_lab = onshell_restframe_boost(reflected, e_cm.unsqueeze(-1))
            log_kin, valid = 0.0, torch.ones(shape, dtype=torch.bool, device=y1.device)
        else:
            E_t = [part.get_energy(y) for part, y in zip(self.t_parts, ys, strict=True)]
            angles = cols[..., : self.n_angle]
            vecs = self._config(ys, angles)
            E_P, P_abs = sum(E_t), vecs.sum(dim=-2).norm(dim=-1)
            A, B = self._line(y1, E_P, P_abs, self._mt2(y1, E_P, P_abs))
            if n_k == 1:  # int dc 2 pi delta(Q^2 - m_K^2) per the isotropic 1/2: pi/B
                c = self.sigma_t * (A - self._mk2(y1)) / B
                log_kin, valid = (math.pi / B).log(), c.abs() <= 1
            else:  # the orientation density B dc/dQ^2 per the isotropic 1/2
                lo, hi, valid = self._window_q2(A, B, y1)
                q2, log_dq2 = self._invariant_map(cols[..., self.n_angle], lo, hi, y1)
                c = self.sigma_t * (A - q2) / B
                log_kin = log_dq2 - (2 * B).log()
            c = c.clamp(-1.0, 1.0)
            psi = 2 * math.pi * torch.rand_like(c)  # the gauge
            sin = (1 - c.square()).clamp(min=0).sqrt()
            target = torch.stack([sin * psi.cos(), sin * psi.sin(), c], dim=-1)
            roll = 2 * math.pi * angles[..., -1] if n_t >= 2 else None
            vecs = self._turn(vecs, target, roll)
            p_t = torch.cat([torch.stack(E_t, dim=-1).unsqueeze(-1), vecs], dim=-1)
            for j, k in enumerate(self.T):
                out[k] = p_t[..., j, :]
            Q = -self.sigma_k * (p1 + self.sigma_t * p_t.sum(dim=-2))
            valid = valid & (Q[..., 0] > 0)
            if n_k >= 2:
                e_cm = get_mass(Q)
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
            plain = None
            if log_qs is not None:  # _leg_values' per dPi, back to the law per dy
                plain = log_qs[k] - LOG_ANGLE_DENSITY + _log_dPi(y, part.get_energy(y))
            if self.window:
                log_laws.append(self._law_log_prob(y, y1, plain))
            else:
                log_laws.append(part.get_log_prob(y) if plain is None else plain)
        legs = zip(self.t_parts, ys, log_laws, strict=True)
        log_q = sum((_leg_log_density(*a) for a in legs), 0.0)
        p1, cols = p[..., 0, :], []
        if not n_t:
            e_cm = pad_like(self.anchor.mass, p[..., 0, 0]).expand(p.shape[:-2])
            lab_to_frame = onshell_restframe_boost(p1, e_cm.unsqueeze(-1))
            valid = True
        else:
            P = sum(p[..., k, :] for k in self.T)
            P_abs = P[..., 1:].norm(dim=-1)
            Q = -self.sigma_k * (p1 + self.sigma_t * P)
            valid = Q[..., 0] > 0
            A, B = self._line(y1, P[..., 0], P_abs, self._mt2(y1, P[..., 0], P_abs))
            if n_k == 1:
                log_q = log_q + (B / math.pi).log()
            else:
                Q_abs = Q[..., 1:].norm(dim=-1)
                q2 = (Q[..., 0] - Q_abs) * (Q[..., 0] + Q_abs)
                lo, hi, ok = self._window_q2(A, B, y1)
                valid = valid & ok & (q2 >= lo) & (q2 <= hi)
                u, log_dq2 = self._invariant_inverse(q2.clamp(lo, hi), lo, hi, y1)
                log_q = log_q + (2 * B).log() - log_dq2
            if coords and n_t >= 2:
                cols += self._angle_columns(p, P, tiny)
            if n_k >= 2:
                cols.append(u)
                e_cm = get_mass(Q)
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
    """A reaction observed at its leg anchor, which goes first with its side (PHASESPACE.md sec.
    11): C = count / (2 E1 g1) int dmu |M|^2 (gain - loss)."""

    def __init__(self, reaction, particles, anchor=0, species=None):
        self.reaction, self.particles = reaction, particles
        canon = reaction.idxs_in + reaction.idxs_out
        n_in = len(reaction.idxs_in)
        own, other = range(n_in), range(n_in, len(canon))
        if anchor >= n_in:
            own, other = other, own
        # the other side the anchor's particle first: the t-map's first leg, elastic forward peak
        other = sorted(other, key=lambda k: canon[k] != canon[anchor])
        self.order = (anchor, *(k for k in own if k != anchor), *other)  # canonical per view leg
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
        forward = Channel(self, range(1, n_side), range(n_side, n))
        if n_side >= 2:
            backward = Channel(self, range(n_side, n), range(1, n_side))
        else:  # a decay: its daughters but the last drawn, the last one solved
            backward = Channel(self, range(n_side, n - 1), (n - 1,))
        self.channels = [forward, backward]
        self.backward_channel = False  # Bath.set_reverse_sampling: the two-channel draw
        self.madnis = None  # MadnisFlows.build: its channels' flows (TermFlows); None: plain
        # set_mirror: the view whose forward channel draws the reverse rows, and its leg maps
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
        assert nsamples >= 2, "the two-channel draw needs a draw in each channel"
        return [nsamples - nsamples // 2, nsamples // 2]

    def collision_contribution(self, nsamples, y1, occupancies=None):
        """integrands of nsamples inner draws per row; occupancies {bath idx: y -> f} for get_f."""
        return self.integrands(y1, self.sample_inner(nsamples, y1), occupancies)

    def sample_inner(self, nsamples, y1, first=None):
        """InnerDraw per row y1 (B, 1) at the balance-heuristic mixture density (PHASESPACE.md
        sec. 4); first (mask (B,), events): reverse rows' events, each taking one draw's slot."""
        assert first is None or self.backward_channel, "reverse rows need the two-channel draw"
        flows = [None, None] if self.madnis is None else self.madnis.flows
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
        return InnerDraw(p, det.where(keep, 0.0), fs, log_qs, sizes, failed)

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
        """Reverse rows on or off: the mirror is the reaction seen at the other side's first leg."""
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
    def sample_reverse(self, n):
        """(y1 (B,), p (B, legs, 4), valid (B,)): one flow-free mirror draw per prepared row,
        turned so the observed leg is on +z; invalid: y1 = 1, momenta zeroed."""
        mirror = self.mirror
        y_b, _ = mirror.particles[mirror.idxs_in[0]].sample(1)
        assert y_b.shape[0] == n, "one reverse row per prepared row"
        draw = mirror.channels[0].draw(1, y_b)
        p, y1, ok = self._lead_onto_z(_legs(draw.p, self._mirror_back), self.tiny)
        valid = (draw.det > 0) & ok & torch.isfinite(y1)
        y1 = y1.where(valid, 1.0)
        p[..., 0, :] = self._p1(y1)  # on +z exactly
        p = p.masked_fill(~valid.unsqueeze(-1).unsqueeze(-1), 0.0)
        return y1.reshape(-1), p.flatten(0, 1), valid.reshape(-1)

    @torch.no_grad()
    def reverse_log_density(self, p, y1, log_qs):
        """log of sample_reverse's density per dy1 dmu at the events p, -inf off its reach."""
        # dPi_1 dmu = dPi_b dmu_b: b's f draw per dPi x the mirror's forward channel
        order = self._mirror_order
        q, y_b, ok = self._lead_onto_z(_legs(p, order), self.tiny)
        qs = [log_qs[k] for k in order]
        log_q = self.mirror.channels[0].log_density(q, y_b, qs)[0].where(ok, -math.inf)
        E1 = self.particles[self.idxs_in[0]].get_energy(y1)
        return log_q + qs[0] + 2 * y1.clamp(min=self.tiny).log() - (4 * math.pi**2 * E1).log()

    @torch.no_grad()
    def reverse_weights(self, draw, y1):
        """(B, N) reverse density x det per draw: its mean is the reverse rows' density at y1."""
        assert draw.log_qs is not None, "a reverse density needs the two-channel draw"
        log_q = self.reverse_log_density(draw.p, y1, draw.log_qs)
        return torch.where(draw.det > 0, log_q.exp() * draw.det, 0.0)

    def integrands(self, y1, draw, occupancies=None, pinned=None):
        """{net, gain, loss, kappa} (B, N) of an InnerDraw; for pinned "response" (2S, B, N)."""
        p, det = draw.p, draw.det
        ys, fs, blocked = self.occupations(p, occupancies, draw.fs)
        Lambda, Lambda_gain, Lambda_loss, kappa_Lambda = self.statistical_factors(fs, blocked)
        # |M|^2 only on the phase space: a dropped row's zeroed momenta are 0/0 in any propagator
        amplitude = torch.where(det > 0, self.get_amplitude(p), 0.0)
        prefactor = amplitude * det * self._weight(y1)
        out = {
            "net": prefactor * Lambda,
            "gain": prefactor * Lambda_gain,
            "loss": prefactor * Lambda_loss,
            "kappa": prefactor * kappa_Lambda,
        }
        if pinned is not None:
            out["response"] = prefactor * self._response(
                ys, fs, blocked, Lambda_gain, Lambda_loss, pinned
            )
        return out

    def _leg_values(self, p):
        """Per leg f (InnerDraw.fs) and its f draw's log density per dPi at the true |p|."""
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
        """(2S, Ns, N): the net's response to each pinned species' pin modes, padded to 2."""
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
        """(net, gain, loss, kappa) Lambda from the per-leg f and 1 +- f (occupations)."""
        n_in = len(self.idxs_in)
        f_in, f_out = fs[:n_in], fs[n_in:]
        blocked_in, blocked_out = blocked[:n_in], blocked[n_in:]

        # df1/dt = gain - loss for the observed leg: gain = f_out*(1+-f_in), loss = f_in*(1+-f_out)
        Lambda_gain = math.prod(f_out + blocked_in)
        Lambda_loss = math.prod(f_in + blocked_out)

        # net is affine in f1: kappa = -d(net)/df1, folded without leg-1's factor so no division
        sign1 = self.particles[self.idxs_in[0]].sign
        loss_ex1 = math.prod(f_in[1:] + blocked_out)
        gain_ex1 = math.prod(f_out + blocked_in[1:])
        return Lambda_gain - Lambda_loss, Lambda_gain, Lambda_loss, loss_ex1 - sign1 * gain_ex1
