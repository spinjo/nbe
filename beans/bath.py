import contextlib
import functools
import math
import operator
from dataclasses import dataclass

import torch

from beans import phasespace
from beans.distributed import all_reduce_sum_, get_world_size
from beans.kinematics import (
    get_mass,
    sample_spherical_angles,
    spherical_to_cartesian,
    trafo_to_z_axis,
)
from beans.linalg import matmul_small
from beans.madnis import MadnisFlows, MadnisSampler
from beans.particle import tilt_weight


def _product(factors):
    return functools.reduce(operator.mul, factors)


def _largest_remainder(shares, total):
    # deterministic: a randomized split would consume the RNG stream inside the solve path
    exact = [s * total for s in shares]
    counts = [int(e) for e in exact]
    order = sorted(range(len(exact)), key=lambda i: exact[i] - counts[i], reverse=True)
    for i in order[: total - sum(counts)]:
        counts[i] += 1
    return counts


@dataclass(frozen=True)
class CollisionStepTerm:
    """Per-outer-sample Euler step term g_p*(C/H) in the particle's tilted measure, all (Ns,)."""

    step_term: torch.Tensor  # tilt_weight * (C/H)(y_s)
    std: torch.Tensor
    c_over_h: torch.Tensor  # C/H = df/dlogx
    kappa: torch.Tensor | None = None  # -d(C/H)/df at the observed leg, >=0, a rate on f


@dataclass(frozen=True)
class CollisionBreakdown:
    """Per-outer-sample gain/loss/net collision rates normalized by H, all (Ns,). Diagnostic."""

    gain: torch.Tensor  # Gamma_+ / H
    loss: torch.Tensor  # Gamma_- / H
    net: torch.Tensor  # C / H = gain - loss
    gain_std: torch.Tensor
    loss_std: torch.Tensor
    net_std: torch.Tensor
    hubble: torch.Tensor


class Bath:
    def __init__(self, particles, mP, mass0, madnis=None, allocate_dynamic=True):
        self.particles = particles
        self.mP = mP
        self.mass0 = mass0
        self.process_list = []  # derived classes fill these
        self.process_list_by_particle = {}

        self.allocate_dynamic = allocate_dynamic
        self._alloc_var = {}  # ip -> last committed per-sample variance, one per process
        self._alloc_pending = {}  # ip -> (P,) device tensor, the latest solve-path measurement

        self.madnis = MadnisFlows(self, madnis)  # inert unless collision.madnis.enabled
        self.tiny = self.particles[0].tiny
        self.eps = self.particles[0].eps

    def reset(self):
        for proc in self.process_list:
            proc.reset()

    def prepare(self, condition):
        for particle in self.particles:
            particle.prepare(condition)
            # populate the cheap moments every process below reads
            particle.get_number_density()
            particle.get_energy_density()

    def on_iterate(self):
        """Refresh bath state that depends on the whole fit, once per Picard iterate."""

    def get_hubble(self):
        condition = self.particles[0].condition
        x = math.exp(self.particles[0].logx) * condition.new_ones(condition.shape[0]).view(-1, 1, 1)
        grav = 1 / (self.mP * x / self.mass0).clamp(min=self.tiny) ** 2
        rho_total = sum(p.get_energy_density().view(-1, 1, 1) for p in self.particles)
        return (8 * math.pi / 3 * grav * rho_total).clamp(min=self.tiny).sqrt()

    def _split_nsamples(self, nsamples):
        return -(-nsamples // get_world_size())  # each rank draws its ceil'd share

    def _allocation_counts(self, ip, nsamples, uniform=False):
        """Split species `ip`'s TOTAL inner-MC budget across its processes, at N_i ~ sigma_i.

        Reads only the LAST COMMITTED step's sigma, so every Picard iterate and every retry of a
        step draws the same counts and N_i never depends on the draw it is deciding for."""
        procs = self.process_list_by_particle[ip]
        if len(procs) <= 1:
            return [nsamples] * len(procs)
        var = self._alloc_var.get(ip)
        if uniform or not self.allocate_dynamic or var is None:
            shares = [1.0 / len(procs)] * len(procs)
        else:
            sigma = [math.sqrt(max(v, 0.0)) for v in var]
            total = sum(sigma)
            shares = [s / total for s in sigma] if total > 0 else [1.0 / len(procs)] * len(procs)
        # a variance (correction=1) needs 2 samples: overspend rather than hand madspace a 0
        return [max(2, n) for n in _largest_remainder(shares, nsamples)]

    @torch.no_grad()
    def _observe_allocation(self, ip, per_process, counts, accumulate, y1, weight):
        """Stash this draw's per-process per-SAMPLE variance for the next commit to adopt.

        Weighted like `sigma_rel` (beans/ode/stepper.py); multiplying by the GLOBAL count undoes the
        1/N in the standard error, leaving what one more sample of that process buys."""
        if not self.allocate_dynamic or len(counts) <= 1:
            return
        q = self.particles[ip].outer_log_prob(y1.reshape(-1)).reshape(-1).exp()
        w = weight / q.clamp(min=self.tiny)
        self._alloc_pending[ip] = torch.stack(
            [
                (w * reduced[0][1]).square().sum() * (n_i * accumulate)
                for reduced, n_i in zip(per_process, counts, strict=True)
            ]
        )

    @torch.no_grad()
    def commit_allocation(self):
        """Adopt the last committed step's per-process variances as the ones the split reads.

        Called once per committed step (experiments/march.py). A non-finite measurement is skipped
        rather than left to crash the NEXT step's integerization."""
        for ip, pending in self._alloc_pending.items():
            var = pending.tolist()
            if all(math.isfinite(v) for v in var):
                self._alloc_var[ip] = var
        self._alloc_pending = {}

    def _keys_by_process(self):
        return dict(zip(self.process_list, self.process_keys(), strict=True))

    def _reduce_kappa(self, kappa_local):
        # equal local counts, so sum/world_size is the pooled mean; kappa carries no variance
        if get_world_size() == 1:
            return kappa_local
        return all_reduce_sum_(kappa_local.clone()) / get_world_size()

    @staticmethod
    def _chunk_stats(raw):
        n = raw.shape[-1]
        return raw.mean(dim=-1), raw.var(dim=-1, correction=0) * n, n

    @staticmethod
    def _combine_stats(a, b):
        # Chan et al.: merge two (mean, M2, count) summaries without materializing the pooled data
        mean_a, m2_a, n_a = a
        mean_b, m2_b, n_b = b
        n = n_a + n_b
        delta = mean_b - mean_a
        return mean_a + delta * n_b / n, m2_a + m2_b + delta**2 * n_a * n_b / n, n

    def _reduce_mc_stats(self, mean, m2, n_local):
        """Per-outer-sample mean and standard error from a combined (mean, M2, count) summary, so a
        caller folds arbitrarily many chunks at O(1) memory. Multi-rank folds ranks the same way."""
        world = get_world_size()
        n_total = n_local * world
        if world == 1:
            var = m2 / (n_local - 1)
        else:
            mean_local = mean
            mean = all_reduce_sum_(mean_local * n_local) / n_total
            m2_global = all_reduce_sum_(m2 + n_local * (mean_local - mean).square())
            var = m2_global / (n_total - 1)
        std = (var.clamp(min=self.tiny) / n_total).sqrt().clamp(min=self.eps)
        return mean, std

    def process_keys(self):
        """One identity key per entry of `process_list`: the madnis state dict, the diagnostics and
        `get_collision_breakdown(by_process=True)` all name processes by these.

        `repr(proc)` is only idxs_in<->idxs_out and collides across classes on the same indices, so
        keys are class-qualified; a still-duplicate key falls back to its position."""
        keys, seen = [], set()
        for i, p in enumerate(self.process_list):
            k = f"{type(p).__name__}:{p!r}"
            if k in seen:
                k = f"{k}#{i}"
            seen.add(k)
            keys.append(k)
        return keys

    def coupling_source_ips(self):
        """Particle indices whose energy flux another species is coupled to. The stepper hands their
        per-condition flux to `set_coupling_source` each Picard iterate; empty means no coupling."""
        return ()

    @torch.no_grad()
    def set_coupling_source(self, sources):
        """{ip: (Ns,) dmoment/dlogx} at the current iterate, by exact quadrature of the fit change
        (see IntegratorScheme.history_weights). Baths coupling species through a flux integrate it."""

    @contextlib.contextmanager
    def diagnostic_eval(self):
        """Marks collision evaluations made off the solve path: per-iterate state a derived bath
        caches inside get_collision_step_term must not survive the block."""
        yield

    @torch.no_grad()  # detached data; also keeps madspace off the autograd tape
    def _draw_species(
        self,
        ip,
        y1,
        nsamples,
        accumulate,
        keys,
        scale,
        for_training=True,
        with_kappa=False,
        kappa_scale=None,
        uniform=False,
    ):
        """Inner-MC draw for every process of species `ip`, each at its own allocated budget.

        `nsamples` is the TOTAL for this outer point; `_allocation_counts` splits it. The counts
        differ, so each process is reduced separately and the independent estimators are combined as
        mean = sum_i mean_i, var = sum_i var_i. `scale`/`kappa_scale` divide a raw integrand grid by
        the step term's own 2*E1*H, as callables so each caller keeps its own operation order.

        Returns (totals, per_process, kappa, counts): totals[k] and per_process[i][k] are
        (mean, standard error) over `keys`; kappa is the summed per-process mean."""
        procs = self.process_list_by_particle[ip]
        counts = self._allocation_counts(ip, nsamples, uniform=uniform)
        kappa_scale = scale if kappa_scale is None else kappa_scale
        stats = [None] * len(procs)  # per process: one (mean, M2, count) per key
        kappa_chunks = []
        for _ in range(accumulate):
            kappa_chunk = 0.0
            for i, (proc, n_i) in enumerate(zip(procs, counts, strict=True)):
                proc.collision_contribution(
                    self._split_nsamples(n_i),
                    y1=y1,
                    breakdown=len(keys) > 1,
                    with_kappa=with_kappa,
                    for_training=for_training,
                )
                chunk = [self._chunk_stats(scale(proc.results[k])) for k in keys]
                stats[i] = (
                    chunk
                    if stats[i] is None
                    else [self._combine_stats(a, b) for a, b in zip(stats[i], chunk, strict=True)]
                )
                if with_kappa:
                    scaled = kappa_scale(proc.results["integrand_kappa"])
                    kappa_chunk = kappa_chunk + scaled.mean(dim=-1)
            kappa_chunks.append(kappa_chunk)
        per_process = [[self._reduce_mc_stats(*s) for s in per_key] for per_key in stats]

        totals = []
        for k in range(len(keys)):
            means = [reduced[k][0] for reduced in per_process]
            sems = [reduced[k][1] for reduced in per_process]
            if len(procs) == 1:  # bit-exact: hand back its own reduction, untouched
                totals.append((means[0], sems[0]))
            else:  # independent draws: the means add and so do the variances
                totals.append((sum(means), torch.stack(sems).square().sum(dim=0).sqrt()))
        kappa = None
        if with_kappa:
            pooled = kappa_chunks[0] if accumulate == 1 else torch.stack(kappa_chunks).mean(dim=0)
            kappa = self._reduce_kappa(pooled)
        return totals, per_process, kappa, counts

    @torch.no_grad()  # detached data; also keeps madspace off the autograd tape
    def get_collision_step_term(self, y1, nsamples, ip=0, accumulate=1, for_training=True):
        """Per-outer-sample step term y^2*(C/H) and its MC std, for particle `ip`.

        y1 (Ns,)/(Ns,1) is the fixed outer momentum and `nsamples` the TOTAL inner-MC budget for it;
        particles must be prepared at batch B=Ns. `accumulate` (>=1) draws that many independent
        chunks and pools them. Multi-GPU splits each process's share across ranks; y1 must match.

        `for_training=False` keeps a diagnostic draw out of both the flow-trainer stash and the
        allocator, which must only ever see the solve path."""
        y1 = y1.reshape(-1, 1)  # (Ns, 1)
        self.madnis.build(y1.device)
        E1 = self.particles[ip].get_energy(y1)
        H = self.get_hubble().reshape(-1, 1)
        self.madnis.set_train_denom(self.process_list_by_particle[ip], 2 * E1 * H)

        totals, per_proc, kappa_over_h, counts = self._draw_species(
            ip,
            y1,
            nsamples,
            accumulate,
            ("integrand",),
            lambda raw: raw / (2 * E1) / H,
            for_training=for_training,
            with_kappa=True,
        )
        c_over_h, std = totals[0]

        # the particle's tilt weight, on the E this draw already carries (g_weight would rebuild it)
        weight = tilt_weight(
            y1.squeeze(-1) ** 2, E1.reshape(-1).clamp(min=self.tiny), self.particles[ip].g_power
        )
        if for_training:
            self._observe_allocation(ip, per_proc, counts, accumulate, y1, weight)
        # kappa carries no g_p weight: it cancels in d(step_term)/d(g). Clamped >=0 so a growth
        # direction falls back to explicit-in-f.
        return CollisionStepTerm(
            step_term=weight * c_over_h,
            std=weight * std,
            c_over_h=c_over_h,
            kappa=kappa_over_h.clamp(min=0.0),
        )

    @torch.no_grad()  # detached data; also keeps madspace off the autograd tape
    def get_collision_breakdown(self, y1, nsamples, ip=0, accumulate=1, by_process=False):
        """Per-outer-sample gain/loss/net collision rates normalized by H, with MC std (diagnostic).

        Same machinery and B=Ns requirement as get_collision_step_term, and `nsamples` is likewise
        the TOTAL budget -- but split EVENLY, so every process comes back at comparable precision.
        gain/loss/net are drawn jointly, so net = gain - loss exactly. `by_process` additionally
        returns {process_keys() name: CollisionBreakdown}; the total is the sum over processes."""
        y1 = y1.reshape(-1, 1)  # (Ns, 1)
        self.madnis.build(y1.device)
        E1 = self.particles[ip].get_energy(y1)
        H = self.get_hubble().reshape(-1, 1)
        denom = 2 * E1 * H

        totals, per_proc, _, _ = self._draw_species(
            ip,
            y1,
            nsamples,
            accumulate,
            ("integrand", "integrand_pls", "integrand_mns"),  # net, gain, loss
            lambda raw: raw / denom,
            for_training=False,
            uniform=True,
        )

        def to_breakdown(reduced):
            (net, net_std), (gain, gain_std), (loss, loss_std) = reduced
            return CollisionBreakdown(
                gain=gain,
                loss=loss,
                net=net,
                gain_std=gain_std,
                loss_std=loss_std,
                net_std=net_std,
                hubble=H.squeeze(-1),
            )

        total = to_breakdown(totals)
        if not by_process:
            return total
        keys = self._keys_by_process()
        procs = self.process_list_by_particle[ip]
        return total, {keys[p]: to_breakdown(r) for p, r in zip(procs, per_proc, strict=True)}


class CollisionTerm:
    def __init__(self, idxs_in, idxs_out, particles, multiplicity=1.0, f_eval_floor=None):
        self.particles = particles

        assert len(idxs_in) >= 2 and len(idxs_out) >= 2
        self.idxs_in = idxs_in
        self.idxs_out = idxs_out
        self.multiplicity = multiplicity  # identical-particle decomposition, e.g. 2C2+3C3

        self.tiny = self.particles[0].tiny
        self.eps = self.particles[0].eps
        # momentum floor for get_Lambda's get_f, so it reads f flat instead of the g=y^2*f spike at
        # |p|->0; subclasses raise it where a soft final leg can reach |p|=0
        self.f_eval_floor = self.eps if f_eval_floor is None else f_eval_floor

        self.mapping = phasespace.t_propagator_mapping(len(idxs_out))
        self.madnis = None  # built lazily by MadnisFlows.build; None is the plain path
        self.results = None

    def reset(self):
        self.results = None

    def __repr__(self):
        string_in = "".join([str(idx) for idx in self.idxs_in])
        string_out = "".join([str(idx) for idx in self.idxs_out])
        return f"{string_in}<->{string_out}"

    def _init_madnis(self, device, cfg, state=None, seed_index=0):
        """Build this term's MadNIS sampler once; a term without a scalar training weight overrides
        this to refuse."""
        if self.madnis is None:
            self.madnis = MadnisSampler(self, cfg, device, state=state, seed_index=seed_index)

    def collision_contribution(
        self, nsamples, y1, breakdown=True, for_training=True, with_kappa=False
    ):
        # `nsamples` is THIS process's rank-local count, already through Bath._allocation_counts
        # and _split_nsamples
        p, det = self.sample_phase_space(nsamples, y1=y1, for_training=for_training)
        Lambda, Lambda_pls, Lambda_mns, kappa_Lambda = self.get_Lambda(p, with_kappa=with_kappa)
        amplitude, _ = self.get_amplitude(p)

        prefactor = self.multiplicity * amplitude * det
        self.results = {"integrand": prefactor * Lambda}
        if breakdown:
            self.results["integrand_pls"] = prefactor * Lambda_pls
            self.results["integrand_mns"] = prefactor * Lambda_mns
        if with_kappa:
            self.results["integrand_kappa"] = prefactor * kappa_Lambda

        if for_training and self.madnis is not None:
            self.madnis.finish_stash(self.results["integrand"])

    def sample_phase_space(self, nsamples, y1, for_training=True):
        # y1 is the outer momentum (B, 1) broadcast over inner N; p_lab is (B, N, n_in+n_out, 4).
        # i1 is the observed leg; the other incoming legs are free samples, only the outgoing
        # side is a phase-space-constrained (n_out-body, madspace) mapping.
        i1, *i_rest = self.idxs_in
        n_out = len(self.idxs_out)

        # the observed leg needs no angles: it is pinned to +z below (legal, the integrand is
        # rotation-invariant), which makes each free leg's polar angle its RELATIVE angle to it
        ys_rest, log_prob_rest = [], []
        for idx in i_rest:
            y_k, log_prob_k = self.particles[idx].sample_partner(nsamples=nsamples)
            ys_rest.append(y_k)
            log_prob_rest.append(log_prob_k)
        angles_rest = [sample_spherical_angles(y_k.shape, y_k.device, y_k.dtype) for y_k in ys_rest]
        base_shape = ys_rest[0].shape  # (Ns, N); len(idxs_in)>=2 guarantees >=1 free leg
        randoms = torch.rand((*base_shape, 3 * n_out - 4), device=y1.device, dtype=y1.dtype)

        # optional MadNIS flow: the drawn free legs and final randoms are replaced by their flowed
        # counterparts, and its Jacobians extend the determinant below (see beans/madnis.py)
        flow = None
        if self.madnis is not None:
            flow = self.madnis.transform(
                y1, ys_rest, angles_rest, log_prob_rest, randoms, for_training
            )
            ys_rest, angles_rest, randoms = flow.ys, flow.angles, flow.randoms

        # initial state, lab frame. phis[0] is the residual gauge rotation about the observed leg's
        # +z axis and the others are relative to it; the shear onto lab azimuths preserves the
        # measure on the torus, so each stays uniform at 1/(2 pi).
        E1 = self.particles[i1].get_energy(y1)
        zero = torch.zeros_like(y1)
        p1 = torch.stack([E1, zero, zero, y1], dim=-1)
        phis = [angles[0] for angles in angles_rest]
        phis_lab = [phis[0], *(phis[0] + phi for phi in phis[1:])]
        p_rest, E_rest = [], []
        for idx, y_k, phi_k, (_, theta_k, _) in zip(
            i_rest, ys_rest, phis_lab, angles_rest, strict=True
        ):
            E_k = self.particles[idx].get_energy(y_k)
            p_rest.append(torch.stack([E_k, *spherical_to_cartesian(y_k, phi_k, theta_k)], dim=-1))
            E_rest.append(E_k)
        p_rest_sum = sum(p_rest[1:], p_rest[0])

        # final state, madspace z-aligned frame
        e_cm = get_mass(p1 + p_rest_sum)
        masses = [
            self.particles[i].mass.view(-1, *([1] * (e_cm.ndim - 1))).expand(*e_cm.shape)
            for i in self.idxs_out
        ]
        inputs = [x.reshape(-1).detach() for x in (*randoms.unbind(dim=-1), e_cm, *masses)]
        p, det_out = phasespace.map_forward(self.mapping, inputs, y1.device)
        p = p.view(*e_cm.shape, n_out + 2, 4)
        det_out = det_out.view(*e_cm.shape)
        det_out *= (2 * math.pi) ** (4 - 3 * n_out)  # madspace convention

        # boost back to lab frame
        p1_bcast = p1.expand_as(p_rest_sum)
        _, trafo_inv = trafo_to_z_axis(p1_bcast, p_rest_sum)
        p_final = matmul_small(p[..., 2:, :], trafo_inv.transpose(-1, -2))
        p_lab = torch.cat([torch.stack([p1_bcast, *p_rest], dim=-2), p_final], dim=-2)
        p_lab.masked_fill_(~(det_out >= self.tiny).unsqueeze(-1).unsqueeze(-1), 0.0)

        # one determinant factor per freely-sampled incoming leg; the fixed outer leg i1 is not
        # integrated. The flow's own Jacobians extend it when madnis is on.
        flow_factors = [None] * len(ys_rest) if flow is None else flow.factors
        factors = []
        for y_k, E_k, log_prob_k, angles_k, flow_k in zip(
            ys_rest, E_rest, log_prob_rest, angles_rest, flow_factors, strict=True
        ):
            prob_k = log_prob_k.exp() * angles_k[2]
            factor_k = y_k**2 / ((2 * math.pi) ** 3 * 2 * E_k) / prob_k.clamp(min=self.tiny)
            factors.append(factor_k if flow_k is None else factor_k * flow_k)
        det = det_out * _product(factors)
        return p_lab, det if flow is None else det * flow.det

    def get_Lambda(self, p, with_kappa=False):
        idxs = self.idxs_in + self.idxs_out
        n_in = len(self.idxs_in)

        ys = p[..., 1:].square().sum(dim=-1).clamp(min=self.tiny).sqrt()  # tiny: sqrt guard
        ys = ys.clamp(min=self.f_eval_floor).unbind(dim=-1)
        fs = [self.particles[idx].get_f(y) for idx, y in zip(idxs, ys, strict=True)]
        blocked = [1 + self.particles[idx].sign * f for idx, f in zip(idxs, fs, strict=True)]
        f_in, f_out = fs[:n_in], fs[n_in:]
        blocked_in, blocked_out = blocked[:n_in], blocked[n_in:]

        # df1/dt = gain - loss for the observed incoming leg 1:
        #   gain = f_out * (1 +- f_in)  = f3 f4 (1+f1)(1+f2)
        #   loss = f_in  * (1 +- f_out) = f1 f2 (1+f3)(1+f4)
        Lambda_pls = _product(f_out + blocked_in)
        Lambda_mns = _product(f_in + blocked_out)

        kappa_Lambda = None
        if with_kappa:
            # net is affine in f1, so kappa = -d(net)/df1 = loss/f1 - sign1*gain/(1+sign1*f1),
            # folded WITHOUT leg-1's own factor (no division -> tail-safe)
            sign1 = self.particles[idxs[0]].sign
            loss_ex1 = _product(f_in[1:] + blocked_out)
            gain_ex1 = _product(f_out + blocked_in[1:])
            kappa_Lambda = loss_ex1 - sign1 * gain_ex1
        return Lambda_pls - Lambda_mns, Lambda_pls, Lambda_mns, kappa_Lambda

    def get_amplitude(self, p):
        raise NotImplementedError
