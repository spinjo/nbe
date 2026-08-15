import contextlib
import math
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
from beans.madnis import MadnisFlows, MadnisSampler
from beans.particle import tilt_weight


def _product(factors):
    out = factors[0]
    for factor in factors[1:]:
        out = out * factor
    return out


def _largest_remainder(shares, total):
    """Integerize `shares` (summing to 1) into counts summing exactly to `total`.

    Deterministic, unlike stratified.systematic_counts: that draws a uniform, which would jitter the
    split on every step and consume from the global RNG stream inside the solve path."""
    exact = [s * total for s in shares]
    counts = [int(e) for e in exact]  # shares >= 0, so int() is floor
    order = sorted(range(len(exact)), key=lambda i: exact[i] - counts[i], reverse=True)
    for i in order[: total - sum(counts)]:  # hand the leftover units to the largest remainders
        counts[i] += 1
    return counts


@dataclass(frozen=True)
class CollisionStepTerm:
    """Per-outer-sample Euler step term g_p*(C/H) in the particle's tilted measure. All shape (Ns,)."""

    step_term: torch.Tensor  # tilt_weight * (C/H)(y_s), p = the particle's g_power
    std: torch.Tensor
    c_over_h: torch.Tensor  # C/H = df/dlogx
    # -d(C/H)/df at the observed leg, >=0: the Patankar diagonal, unweighted (a rate on f)
    kappa: torch.Tensor | None = None


@dataclass(frozen=True)
class CollisionBreakdown:
    """Per-outer-sample gain/loss/net collision rates normalized by H (diagnostic). All shape (Ns,)."""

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
        # derived classes fill these; declared here so every Bath has them
        self.process_list = []
        self.process_list_by_particle = {}

        # how a species' TOTAL inner-MC budget is split across its processes (see _allocation_counts)
        self.allocate_dynamic = allocate_dynamic
        self._alloc_var = {}  # ip -> last committed per-sample variance, one per process
        self._alloc_pending = {}  # ip -> (P,) device tensor, the latest solve-path measurement
        self._alloc_counts = {}  # ip -> the counts last drawn (telemetry only)

        self.madnis = MadnisFlows(self, madnis)  # inert unless collision.madnis.enabled
        self.tiny = self.particles[0].tiny
        self.eps = self.particles[0].eps

    def reset(self):
        for proc in self.process_list:
            proc.reset()

    def prepare(self, condition):
        for particle in self.particles:
            particle.prepare(condition)
            # populate the cheap moments once, since every process below reads them
            particle.get_number_density()
            particle.get_energy_density()

    def get_hubble(self):
        condition = self.particles[0].condition
        x = math.exp(self.particles[0].logx) * condition.new_ones(condition.shape[0]).view(-1, 1, 1)
        grav = 1 / (self.mP * x / self.mass0).clamp(min=self.tiny) ** 2
        rho_total = 0.0
        for particle in self.particles:
            # a signed off-diagonal of a coupled matrix state carries no energy of its own -- the
            # bath's rho is the TRACE, so it opts out via in_energy_budget
            if particle.in_energy_budget:
                rho_total += particle.get_energy_density().view(-1, 1, 1)
        return (8 * math.pi / 3 * grav * rho_total).clamp(min=self.tiny).sqrt()

    def _split_nsamples(self, nsamples):
        # data-parallel inner-MC split: each rank draws ceil(nsamples/world_size) inner samples
        return -(-nsamples // get_world_size())

    def _allocation_counts(self, ip, nsamples, uniform=False):
        """Split `nsamples`, one outer point's TOTAL inner-MC budget for species `ip`, across that
        species' processes. Optimal at N_i ~ sigma_i (MadNIS Reloaded eq. 25).

        Reads only the LAST COMMITTED step's sigma, so every Picard iterate and every retry of a step
        draws the same counts: the exit criteria and the retry classification see a stationary
        estimator, and N_i never depends on the draw it is deciding for. `uniform=True` forces the
        even split (diagnostics, where every process must come back at comparable precision)."""
        procs = self.process_list_by_particle[ip]
        if len(procs) <= 1:  # nothing to allocate; the single process takes the whole budget
            return [nsamples] * len(procs)
        var = self._alloc_var.get(ip)
        if uniform or not self.allocate_dynamic or var is None:
            shares = [1.0 / len(procs)] * len(procs)
        else:
            sigma = [math.sqrt(max(v, 0.0)) for v in var]  # ~ sigma, NOT ~ variance
            total = sum(sigma)
            shares = [s / total for s in sigma] if total > 0 else [1.0 / len(procs)] * len(procs)
        # edge-case floor, not a production path: a variance (correction=1) needs 2 samples, so a
        # budget too small to seat everyone rounds up and overspends rather than handing madspace a 0
        return [max(2, n) for n in _largest_remainder(shares, nsamples)]

    @torch.no_grad()
    def _observe_allocation(self, ip, per_process, counts, accumulate, y1, weight):
        """Stash this draw's per-process per-SAMPLE variance for the next commit to adopt.

        Weighted like `sigma_rel` (beans/ode/stepper.py): the deliverable is the 1/q-weighted sum over
        outer rows, whose variance is sum_rows (w*sem)^2, and multiplying by the count undoes the 1/N
        in the standard error -- leaving what one more sample of that process actually buys. n_i is
        already the GLOBAL count, so world_size does not enter again. Stays on device; the host fetch
        happens once per committed step, in commit_allocation."""
        self._alloc_counts[ip] = counts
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
        """Adopt the last COMMITTED step's per-process variances as the ones the split reads.

        Called once per committed step (experiments/utils.py); a rolled-back attempt simply leaves its
        measurement to be overwritten by the next draw. A non-finite measurement is skipped: it would
        crash the NEXT step's integerization, far from where the trouble actually is."""
        for ip, pending in self._alloc_pending.items():
            var = pending.tolist()
            if all(math.isfinite(v) for v in var):
                self._alloc_var[ip] = var
        self._alloc_pending = {}

    def _keys_by_process(self):
        return dict(zip(self.process_list, self.process_keys(), strict=True))

    def allocation_report(self):
        """{process key: (inner-MC count, per-sample sigma)} of the last solve draw, for the step
        telemetry. The sigma carries the deliverable's own units (rows weighted by tilt/q, as in
        `sigma_rel`), so read it across processes, not as an absolute."""
        keys = self._keys_by_process()
        report = {}
        for ip, counts in self._alloc_counts.items():
            if len(counts) <= 1:  # single-process species allocate nothing; no curve worth a column
                continue
            var = self._alloc_var.get(ip)
            for i, proc in enumerate(self.process_list_by_particle[ip]):
                sigma = None if var is None else math.sqrt(max(var[i], 0.0))
                report[keys[proc]] = (counts[i], sigma)
        return report

    def _reduce_mc(self, delta):
        """Per-outer-sample inner-MC mean and standard error of `delta` (Ns, n_local), across ranks."""
        return self._reduce_mc_stats(*self._chunk_stats(delta))

    def _reduce_kappa(self, kappa_local):
        # every rank draws a different inner-MC subset at the same local count (see _split_nsamples),
        # so a plain sum/world_size is the pooled mean; kappa's variance never leaves this call
        if get_world_size() == 1:
            return kappa_local
        return all_reduce_sum_(kappa_local.clone()) / get_world_size()

    @staticmethod
    def _chunk_stats(raw):
        # one chunk's (mean, M2, count) via torch's own two-pass var: stable within the chunk
        n = raw.shape[-1]
        return raw.mean(dim=-1), raw.var(dim=-1, correction=0) * n, n

    @staticmethod
    def _combine_stats(a, b):
        # Chan et al.: merge two (mean, M2, count) summaries exactly as if computed from the pooled
        # data, without ever materializing that pooled data
        mean_a, m2_a, n_a = a
        mean_b, m2_b, n_b = b
        n = n_a + n_b
        delta = mean_b - mean_a
        return mean_a + delta * n_b / n, m2_a + m2_b + delta**2 * n_a * n_b / n, n

    def _reduce_mc_stats(self, mean, m2, n_local):
        """Per-outer-sample mean and standard error from a combined local (mean, M2, count) summary,
        so a caller can fold arbitrarily many chunks at O(1) memory instead of concatenating them.

        Multi-rank folds the ranks with the same Chan et al. combination, in two collectives. The
        one-pass (S2 - S1^2/n) form cancels catastrophically on this estimator (large mean, small
        spread) and can go negative."""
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
        """One identity key per entry of `process_list`, used everywhere a process needs a name: the
        madnis state dict, the training diagnostics and `get_collision_breakdown(by_process=True)`.

        `repr(proc)` alone is only idxs_in<->idxs_out and genuinely collides (NeffMixingBath builds
        MixingNuSelf and MixingNuPair on the same indices), which would cross-load flow parameters and
        merge diagnostics. Qualifying by class separates those; a still-duplicate key falls back to
        its position, so construction order is only load-bearing for true duplicates."""
        keys, seen = [], set()
        for i, p in enumerate(self.process_list):
            k = f"{type(p).__name__}:{p!r}"
            if k in seen:
                k = f"{k}#{i}"
            seen.add(k)
            keys.append(k)
        return keys

    @torch.no_grad()
    def set_committed_step_term(self, ip, y, step_term):
        """The scheme's COMMITTED end-of-step term s_eff for particle `ip`, at the outer y the live
        term was drawn at. Baths coupling species through a flux integrate this. Default: no-op."""

    @contextlib.contextmanager
    def diagnostic_eval(self):
        """Marks collision evaluations made for telemetry only, off the solve path (e.g. a shadow
        redraw): per-iterate state a derived bath caches inside get_collision_step_term must not
        survive the block. Default: no-op."""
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

        `nsamples` is the TOTAL for this outer point; `_allocation_counts` splits it. Because the
        counts differ, each process is reduced SEPARATELY and the estimators are combined as
        mean = sum_i mean_i, var = sum_i var_i -- the draws are independent, so their variances add.

        `scale`/`kappa_scale` divide a raw integrand grid by the step term's own 2*E1*H; they are
        callables so each caller keeps its own operation order. `accumulate` (>=1) pools that many
        independent chunks per process via Chan et al., at one chunk's peak memory.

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
            if len(procs) == 1:  # one process: hand back its own reduction, untouched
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
        chunks and pools them, equivalent to one nsamples*accumulate draw (std ~1/sqrt(accumulate)).
        Multi-GPU splits each process's share across ranks; y1 must match across ranks.

        `for_training=False` (diagnostic callers, e.g. the shadow redraw) keeps the draw out of both
        the flow-trainer stash -- madnis would otherwise train on an off-solution draw -- and the
        allocator, which must only ever see the solve path."""
        y1 = y1.reshape(-1, 1)  # (Ns, 1)
        self.madnis.build(y1.device)
        E1 = self.particles[ip].get_energy(y1)
        H = self.get_hubble().reshape(-1, 1)  # global per outer sample
        self.madnis.set_train_denom(self.process_list_by_particle[ip], 2 * E1 * H)

        totals, per_proc, kappa_over_h, counts = self._draw_species(
            ip,
            y1,
            nsamples,
            accumulate,
            ("integrand",),  # amp * Lambda * det (net)
            lambda raw: raw / (2 * E1) / H,
            for_training=for_training,
            with_kappa=True,  # amp * (-d net/df1) * det (>=0 at equilib)
        )
        c_over_h, std = totals[0]

        # the tilt weight y^2*E1^(p-1) at the particle's own g_power, on the E this draw already
        # carries (AbstractParticle.g_weight would rebuild it; see beans/particle.py's header)
        weight = tilt_weight(
            y1.squeeze(-1) ** 2, E1.reshape(-1).clamp(min=self.tiny), self.particles[ip].g_power
        )
        if for_training:
            self._observe_allocation(ip, per_proc, counts, accumulate, y1, weight)
        # kappa is a rate on f, so (unlike step_term) it carries NO g_p weight -- the weight cancels
        # in d(step_term)/d(g). Clamped >=0: negative (growth) directions fall back to explicit-in-f.
        return CollisionStepTerm(
            step_term=weight * c_over_h,
            std=weight * std,
            c_over_h=c_over_h,
            kappa=kappa_over_h.clamp(min=0.0),
        )

    @torch.no_grad()  # detached data; also keeps madspace off the autograd tape
    def get_collision_breakdown(self, y1, nsamples, ip=0, accumulate=1, by_process=False):
        """Per-outer-sample gain/loss/net collision rates normalized by H, with MC std (diagnostic).

        Same machinery and B=Ns requirement as get_collision_step_term, and `nsamples` is likewise the
        TOTAL budget -- but split EVENLY: a breakdown has to come back at comparable precision for
        every process, and this is the path the paper's collision benchmark runs through. gain/loss/net
        are drawn jointly, so net = gain - loss exactly. `by_process` additionally returns
        {process_keys() name: CollisionBreakdown}; the total is the sum over processes either way."""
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
            ("integrand", "integrand_pls", "integrand_mns"),  # net, gain (Gamma_+), loss (Gamma_-)
            lambda raw: raw / denom,
            for_training=False,  # a diagnostic draw never arms the stash, nor the allocator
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


def _lab_azimuths(phis):
    # phis[0] is the residual gauge rotation about the observed leg's +z axis; the others are drawn
    # RELATIVE to it. The shear (phi_0, dphi_k) -> (phi_0, phi_0 + dphi_k) preserves the measure on
    # the torus, so every lab azimuth stays uniform with density 1/(2 pi) -- the draw is unchanged in
    # law, only relabelled so the integrand's dependence sits in the flowed columns.
    return [phis[0], *(phis[0] + phi for phi in phis[1:])]


class CollisionTerm:
    def __init__(self, idxs_in, idxs_out, particles, multiplicity=1.0, f_eval_floor=None):
        self.particles = particles

        assert len(idxs_in) >= 2 and len(idxs_out) >= 2
        self.idxs_in = idxs_in
        self.idxs_out = idxs_out
        # rate multiplicity (identical-particle decomposition, e.g. 2C2+3C3)
        self.multiplicity = multiplicity

        self.tiny = self.particles[0].tiny
        self.eps = self.particles[0].eps
        # momentum floor for the get_f evaluation in get_Lambda (distinct from tiny, the sqrt guard):
        # reads f at its flat physical value instead of the g=y^2*f parametrization's |p|->0 spike.
        # Defaults to eps (no-op); subclasses raise it where a soft final leg can reach |p|=0.
        self.f_eval_floor = self.eps if f_eval_floor is None else f_eval_floor

        # n_out-body final state (n_in>2 needs no mapping: the extra incoming legs are free samples,
        # not phase-space-constrained)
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
        """Build this term's MadNIS sampler once; the hook a term without a scalar training weight
        overrides to refuse (see parked/mixing_march.py)."""
        if self.madnis is None:
            self.madnis = MadnisSampler(self, cfg, device, state=state, seed_index=seed_index)

    def collision_contribution(
        self, nsamples, y1, breakdown=True, for_training=True, with_kappa=False
    ):
        # `nsamples` here is THIS process's rank-local count, not the Bath-level total: the caller has
        # already been through Bath._allocation_counts and _split_nsamples.
        # breakdown=False (the march step term) skips the gain/loss split -- the pls/mns grids are
        # needed solely by get_collision_breakdown (diagnostic/eval). with_kappa exposes the own-leg
        # specific relaxation rate (semi-implicit/Patankar solve): one extra elementwise multiply of
        # already-computed factors. for_training=False must not arm the flow-trainer stash.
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
        # i1 is the observed leg; the remaining incoming legs are free samples (unconstrained) -- only
        # the outgoing side is a phase-space-constrained (n_out-body, madspace) mapping.
        i1, *i_rest = self.idxs_in
        n_out = len(self.idxs_out)

        # draw all random variables: free-leg momenta, free-leg angles, final randoms. The observed leg
        # needs NO angles: it is pinned to +z below, which is legal because the integrand is rotation-
        # invariant (|p| and invariants only) and leg i1 carries no angular density. The payoff is that
        # each free leg's polar angle then IS its relative angle to the observed leg -- the variable the
        # integrand actually depends on, and one the flow can now learn.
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

        # initial state, lab frame. The observed leg defines the +z axis (gauge, see above); the free
        # legs' drawn azimuths are sheared into lab azimuths about it.
        E1 = self.particles[i1].get_energy(y1)
        zero = torch.zeros_like(y1)
        p1 = torch.stack([E1, zero, zero, y1], dim=-1)
        phis_lab = _lab_azimuths([angles[0] for angles in angles_rest])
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
        p_final = p[..., 2:, :] @ trafo_inv.transpose(-1, -2)
        p_lab = torch.cat([torch.stack([p1_bcast, *p_rest], dim=-2), p_final], dim=-2)
        p_lab.masked_fill_(~(det_out >= self.tiny).unsqueeze(-1).unsqueeze(-1), 0.0)

        # determinant: one factor per freely-sampled incoming leg (the i_rest legs; the fixed outer leg
        # i1 is not integrated); the flow factors extend it when madnis is on
        factors = []
        for k, (y_k, E_k, log_prob_k) in enumerate(
            zip(ys_rest, E_rest, log_prob_rest, strict=True)
        ):
            prob_k = log_prob_k.exp() * angles_rest[k][2]
            factor_k = y_k**2 / ((2 * math.pi) ** 3 * 2 * E_k) / prob_k.clamp(min=self.tiny)
            factors.append(factor_k if flow is None else factor_k * flow.factors[k])
        det = det_out * _product(factors)
        return p_lab, det if flow is None else det * flow.det

    def get_Lambda(self, p, with_kappa=False):
        idxs = self.idxs_in + self.idxs_out
        n_in = len(self.idxs_in)

        ys = p[..., 1:].square().sum(dim=-1).clamp(min=self.tiny).sqrt()  # tiny: sqrt guard
        ys = ys.clamp(min=self.f_eval_floor).unbind(dim=-1)  # physical momentum floor for get_f
        fs = [self.particles[idx].get_f(y) for idx, y in zip(idxs, ys, strict=True)]
        blocked = [1 + self.particles[idx].sign * f for idx, f in zip(idxs, fs, strict=True)]
        f_in, f_out = fs[:n_in], fs[n_in:]
        blocked_in, blocked_out = blocked[:n_in], blocked[n_in:]

        # df1/dt = gain - loss for the observed incoming leg 1:
        #   gain = f_out * (1 +- f_in)  = f3 f4 (1+f1)(1+f2)  (reverse process repopulates leg 1)
        #   loss = f_in  * (1 +- f_out) = f1 f2 (1+f3)(1+f4)  (forward process depletes leg 1)
        Lambda_pls = _product(f_out + blocked_in)
        Lambda_mns = _product(f_in + blocked_out)

        kappa_Lambda = None
        if with_kappa:
            # f1 enters the loss linearly and the gain only via its blocking factor (1+sign1*f1), so
            # net is affine in f1 with kappa = -d(net)/df1 = loss/f1 - sign1*gain/(1+sign1*f1). Folded
            # WITHOUT leg-1's own factor (no division -> tail-safe).
            sign1 = self.particles[idxs[0]].sign
            loss_ex1 = _product(f_in[1:] + blocked_out)
            gain_ex1 = _product(f_out + blocked_in[1:])
            kappa_Lambda = loss_ex1 - sign1 * gain_ex1
        return Lambda_pls - Lambda_mns, Lambda_pls, Lambda_mns, kappa_Lambda

    def get_amplitude(self, p):
        raise NotImplementedError
