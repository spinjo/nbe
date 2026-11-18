import math
from dataclasses import dataclass

import torch
from madspace import TPropagatorMapping

from beans.kinematics import (
    UNIFORM_ANGLE_DENSITY,
    get_mass,
    matmul_small,
    sample_spherical_angles,
    spherical_to_cartesian,
    trafo_to_z_axis,
)
from beans.madnis import MadnisFlows
from beans.particle import tilt_weight


def _largest_remainder(shares, total):
    # deterministic: a randomized split would consume the RNG stream inside the solve path
    exact = [s * total for s in shares]
    counts = [int(e) for e in exact]
    order = sorted(range(len(exact)), key=lambda i: exact[i] - counts[i], reverse=True)
    for i in order[: total - sum(counts)]:
        counts[i] += 1
    return counts


def _map_forward(mapping, inputs):
    """(p (..., n_out, 4), det) for the final state in madspace's z-aligned frame. Inputs are
    (*randoms, e_cm, *masses); rows outside the physical phase space have det 0."""
    out = mapping.map_forward(inputs)
    p = torch.stack(out[2:-1], dim=-2)
    e_cm, *masses = inputs[mapping.random_dim() :]
    return p, torch.where(torch.isfinite(out.det) & (e_cm >= sum(masses)), out.det, 0.0)


@dataclass(frozen=True)
class CollisionStepTerm:
    """Per-outer-sample Euler step term g_p*(C/H) in the particle's tilted measure, all (Ns,)."""

    step_term: torch.Tensor
    std: torch.Tensor
    kappa: torch.Tensor | None = None  # -d(C/H)/df at the observed leg, >=0, a rate on f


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
        """H from the species' energy density and the Planck mass mP (mass0: the clock mass), or
        from a clock's hubble(logx), e.g. one with a running g*."""
        assert mP is None or clock is None, "H from mP or from a clock, not both"
        self.particles = particles
        self.mP = mP
        self.mass0 = mass0
        self.clock = clock
        self.process_list = []  # derived classes fill these
        self.process_list_by_particle = {}

        self._shares = {}  # ip -> per-process share of the inner-MC budget, from the last commit
        self._pending_var = {}  # ip -> (P,) per-sample variances from the latest solve-path draw

        self.madnis = MadnisFlows(self, madnis)
        self.tiny = self.particles[0].tiny
        self.eps = self.particles[0].eps

    def get_hubble(self):
        condition = self.particles[0].condition
        if self.clock is not None:
            hubble = self.clock.hubble(self.particles[0].logx)
            return condition.new_full((condition.shape[0], 1, 1), hubble)
        x = condition.new_full((condition.shape[0], 1, 1), math.exp(self.particles[0].logx))
        grav = 1 / (self.mP * x / self.mass0).clamp(min=self.tiny) ** 2
        rho_total = sum(p.get_energy_density().view(-1, 1, 1) for p in self.particles)
        return (8 * math.pi / 3 * grav * rho_total).clamp(min=self.tiny).sqrt()

    def _allocation_counts(self, ip, nsamples, uniform=False):
        """Split species ip's inner-MC budget across its processes by the last committed shares
        (even before the first), so the counts never depend on the draw they decide for."""
        n_procs = len(self.process_list_by_particle[ip])
        if n_procs <= 1:
            return [nsamples] * n_procs
        shares = None if uniform else self._shares.get(ip)
        counts = _largest_remainder(shares or [1.0 / n_procs] * n_procs, nsamples)
        # a variance (correction=1) needs 2 samples: overspend rather than hand madspace a 0
        return [max(2, n) for n in counts]

    @torch.no_grad()
    def commit_allocation(self):
        """Adopt the last committed step's split, N_i ~ sigma_i."""
        for ip, var in self._pending_var.items():
            sigma = [math.sqrt(v) for v in var.tolist()]
            total = sum(sigma)
            if math.isfinite(total) and total > 0:  # else keep the previous split rather than crash
                self._shares[ip] = [s / total for s in sigma]
        self._pending_var = {}

    @staticmethod
    def _chunk_stats(raw):
        n = raw.shape[-1]
        return raw.mean(dim=-1), raw.var(dim=-1, correction=0) * n, n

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
        """Identity key per process, class-qualified as repr is only the leg idxs."""
        keys = [f"{type(p).__name__}:{p!r}" for p in self.process_list]
        assert len(set(keys)) == len(keys), keys
        return keys

    def before_assemble(self, stepper, condition, dlogx, frozen, history, it):
        """At each Picard iterate, after every species is prepared at `condition` and before the
        outer draws. frozen is the stepper's (params, consts) snapshot of the previous solution,
        history its multistep carry; a conditional march redraws `condition` every iterate."""

    @torch.no_grad()  # detached data; also keeps madspace off the autograd tape
    def _draw_species(self, ip, y1, counts, accumulate, keys, for_training, procs=None):
        """Inner-MC draw of the integrand keys over 2*E1*H, for every process of species ip (or
        procs) at its own count. Returns the totals and one entry per process, each as ([mean],
        [std]) per key; the process draws are independent, so their means add and so do their
        variances. Only a for_training draw hands its flow a training stash."""
        procs = self.process_list_by_particle[ip] if procs is None else procs
        self.madnis.build(y1.device)
        E1 = self.particles[ip].get_energy(y1)
        H = self.get_hubble().reshape(-1, 1)

        stats = [None] * len(procs)  # per process: one (mean, M2, count) per key
        for _ in range(accumulate):
            for i, (proc, n_i) in enumerate(zip(procs, counts, strict=True)):
                results = proc.collision_contribution(n_i, y1=y1)
                if for_training and proc.madnis is not None:
                    proc.madnis.finish_stash(results["net"], y1, 2 * E1 * H)
                chunk = [self._chunk_stats(results[k] / (2 * E1) / H) for k in keys]
                stats[i] = (
                    chunk if stats[i] is None else list(map(self._combine_stats, stats[i], chunk))
                )
        reduced = [[self._reduce_mc_stats(*s) for s in chunks] for chunks in stats]
        per_process = [([mean for mean, _ in r], [std for _, std in r]) for r in reduced]
        if len(procs) == 1:  # bit-exact: hand back its own reduction, untouched
            return per_process[0], per_process
        means = [sum(m[k] for m, _ in per_process) for k in range(len(keys))]
        stds = [
            torch.stack([s[k] for _, s in per_process]).square().sum(dim=0).sqrt()
            for k in range(len(keys))
        ]
        return (means, stds), per_process

    @torch.no_grad()
    def get_collision_step_term(self, y1, nsamples, ip=0, accumulate=1):
        """Per-outer-sample step term y^2*(C/H) and its MC std for particle ip, at the fixed outer
        momentum y1, so the particles must be prepared at batch B=Ns. A solve-path draw: it feeds
        the flow-trainer stash and the allocator."""
        y = y1.reshape(-1)  # (Ns,)
        particle = self.particles[ip]
        counts = self._allocation_counts(ip, nsamples)
        ((c_over_h, kappa_over_h), (std, _)), per_process = self._draw_species(
            ip, y.unsqueeze(-1), counts, accumulate, ("net", "kappa"), for_training=True
        )

        # tilt_weight on the energy directly: g_weight would rebuild it
        E1 = particle.get_energy(y)
        weight = tilt_weight(y**2, E1.clamp(min=self.tiny), particle.g_power)
        if len(counts) > 1:
            # undoing the 1/N in the standard error leaves what one more sample of each process buys
            q = particle.outer_log_prob(y).reshape(-1).exp()
            w = weight / q.clamp(min=self.tiny)
            self._pending_var[ip] = torch.stack(
                [
                    (w * s[0]).square().sum() * (n_i * accumulate)
                    for (_, s), n_i in zip(per_process, counts, strict=True)
                ]
            )
        # kappa carries no g_p weight (it cancels in d(step_term)/dg); clamped >=0 for explicit-in-f
        return CollisionStepTerm(
            step_term=weight * c_over_h,
            std=weight * std,
            kappa=kappa_over_h.clamp(min=0.0),
        )

    def number_changing_processes(self, ip):
        """Species ip's processes with ip unequally often in and out."""
        procs = self.process_list_by_particle[ip]
        return [p for p in procs if p.idxs_in.count(ip) != p.idxs_out.count(ip)]

    def number_changing_rates(self, y1, nsamples, ip):
        """(2P, Ns) gain and loss of each number_changing_processes(ip), at its count in the even
        split of nsamples over all of ip's processes."""
        changing = self.number_changing_processes(ip)
        counts = self._allocation_counts(ip, nsamples, uniform=True)
        procs = self.process_list_by_particle[ip]
        counts = [n for p, n in zip(procs, counts, strict=True) if p in changing]
        _, per_process = self._draw_species(
            ip, y1.reshape(-1, 1), counts, 1, ("gain", "loss"), for_training=False, procs=changing
        )
        return torch.stack([m for means, _ in per_process for m in means])

    @torch.no_grad()
    def get_collision_breakdown(self, y1, nsamples, ip=0, accumulate=1):
        """Per-outer-sample gain/loss/net collision rates normalized by H, with MC std, and the
        per-process breakdowns keyed by process_keys() that sum to it. Same B=Ns requirement as
        get_collision_step_term, but nsamples splits evenly so every process comes back at
        comparable precision, and gain/loss/net are drawn jointly so net = gain - loss exactly."""
        counts = self._allocation_counts(ip, nsamples, uniform=True)
        (means, stds), per_process = self._draw_species(
            ip, y1.reshape(-1, 1), counts, accumulate, ("net", "gain", "loss"), for_training=False
        )
        names = dict(zip(self.process_list, self.process_keys(), strict=True))
        procs = self.process_list_by_particle[ip]
        return CollisionBreakdown(*means, *stds), {
            names[p]: CollisionBreakdown(*m, *s)
            for p, (m, s) in zip(procs, per_process, strict=True)
        }


class CollisionTerm:
    """get_amplitude is |M|^2 summed over the internal states of every leg, the observed one's too:
    C = 1/(2 E1 g1) int ..., g1 the observed species' dofs, 2 E1 in Bath._draw_species."""

    def __init__(self, idxs_in, idxs_out, particles, multiplicity=1.0):
        self.particles = particles

        assert len(idxs_in) >= 2 and len(idxs_out) >= 2
        self.idxs_in = idxs_in
        self.idxs_out = idxs_out
        self.multiplicity = multiplicity  # identical-particle decomposition, e.g. 2C2+3C3

        self.tiny = self.particles[0].tiny
        # momentum floor for _leg_momenta: get_f reads f flat instead of the g=y^2*f spike at |p|->0
        self.f_eval_floor = particles[0].eps

        # the n_out-body final-state mapping; [0..n_out-2] is always a valid t-propagator chain
        self.mapping = TPropagatorMapping(
            integration_order=list(range(len(idxs_out) - 1)), invariant_power=0.7
        )
        self.madnis = None  # built lazily by MadnisFlows.build; None is the plain path

    def __repr__(self):
        return "".join(map(str, self.idxs_in)) + "<->" + "".join(map(str, self.idxs_out))

    @property
    def g1(self):
        return self.particles[self.idxs_in[0]].dofs

    def collision_contribution(self, nsamples, y1, occupancies=None):
        """The net, gain, loss and kappa integrands of nsamples inner draws per outer row.
        occupancies {bath idx: y -> f} sets those species' legs in place of their get_f."""
        p, det = self.sample_phase_space(nsamples, y1=y1)
        Lambda, Lambda_gain, Lambda_loss, kappa_Lambda = self.get_Lambda(p, occupancies)
        # |M|^2 only on the phase space: a dropped row's zeroed momenta are 0/0 in any propagator
        amplitude = torch.where(det > 0, self.get_amplitude(p), 0.0)
        prefactor = self.multiplicity * amplitude * det / self.g1
        return {
            "net": prefactor * Lambda,
            "gain": prefactor * Lambda_gain,
            "loss": prefactor * Lambda_loss,
            "kappa": prefactor * kappa_Lambda,
        }

    def sample_phase_space(self, nsamples, y1):
        # y1 is the outer momentum (B, 1) broadcast over inner N; p_lab is (B, N, n_in+n_out, 4).
        # i1 is the observed leg, the other incoming legs are free draws.
        i1, *i_rest = self.idxs_in
        n_out = len(self.idxs_out)

        # leg i1 is pinned to +z below (rotation-invariant), so free polar angles are relative to it
        ys_rest, log_prob_rest = [], []
        for idx in i_rest:
            y_k, log_prob_k = self.particles[idx].sample(nsamples)
            ys_rest.append(y_k)
            log_prob_rest.append(log_prob_k)
        angles_rest = [sample_spherical_angles(y_k.shape, y_k.device, y_k.dtype) for y_k in ys_rest]
        base_shape = ys_rest[0].shape  # (Ns, N); len(idxs_in)>=2 guarantees >=1 free leg
        randoms = torch.rand((*base_shape, 3 * n_out - 4), device=y1.device, dtype=y1.dtype)

        # optional MadNIS flow: swaps the free draws for flowed ones and extends the determinant
        flow = None
        if self.madnis is not None:
            flow = self.madnis.transform(y1, ys_rest, angles_rest, log_prob_rest, randoms)
            ys_rest, angles_rest, randoms = flow.ys, flow.angles, flow.randoms

        # initial state, lab frame. The first free leg's azimuth is the gauge rotation about +z;
        # adding it to the others' relative azimuths keeps each uniform at 1/(2 pi).
        E1 = self.particles[i1].get_energy(y1)
        zero = torch.zeros_like(y1)
        p1 = torch.stack([E1, zero, zero, y1], dim=-1)
        gauge_phi = angles_rest[0][0]
        phis_lab = [gauge_phi, *(gauge_phi + angles[0] for angles in angles_rest[1:])]
        p_rest, E_rest = [], []
        for idx, y_k, phi_k, (_, theta_k) in zip(
            i_rest, ys_rest, phis_lab, angles_rest, strict=True
        ):
            E_k = self.particles[idx].get_energy(y_k)
            p_rest.append(torch.stack([E_k, *spherical_to_cartesian(y_k, phi_k, theta_k)], dim=-1))
            E_rest.append(E_k)
        p_rest_sum = sum(p_rest[1:], p_rest[0])

        # final state, madspace z-aligned frame
        e_cm = get_mass(p1 + p_rest_sum)
        masses = [self.particles[i].mass.unsqueeze(-1).expand(e_cm.shape) for i in self.idxs_out]
        inputs = [x.reshape(-1).detach() for x in (*randoms.unbind(dim=-1), e_cm, *masses)]
        p, det_out = _map_forward(self.mapping, inputs)
        p = p.view(*e_cm.shape, n_out, 4)
        det_out = det_out.view(*e_cm.shape)
        det_out *= (2 * math.pi) ** (4 - 3 * n_out)  # madspace convention

        # boost back to lab frame
        p1_bcast = p1.expand_as(p_rest_sum)
        _, trafo_inv = trafo_to_z_axis(p1_bcast, p_rest_sum)
        p_final = matmul_small(p, trafo_inv.transpose(-1, -2))
        p_lab = torch.cat([torch.stack([p1_bcast, *p_rest], dim=-2), p_final], dim=-2)
        # dropped rows have det 0 and zeroed momenta, which keep get_f finite
        keep = det_out >= self.tiny
        p_lab.masked_fill_(~keep.unsqueeze(-1).unsqueeze(-1), 0.0)
        det_out = det_out.where(keep, 0.0)

        # one determinant factor per freely-sampled incoming leg; the fixed leg i1 is not integrated
        factors = []
        for y_k, E_k, log_prob_k in zip(ys_rest, E_rest, log_prob_rest, strict=True):
            prob_k = log_prob_k.exp() * UNIFORM_ANGLE_DENSITY
            factors.append(y_k**2 / ((2 * math.pi) ** 3 * 2 * E_k) / prob_k.clamp(min=self.tiny))
        if flow is not None:
            factors = [f_k * flow_k for f_k, flow_k in zip(factors, flow.factors, strict=True)]
        det = det_out * math.prod(factors)
        if flow is not None:
            det = det * flow.det
        return p_lab, det

    def _leg_momenta(self, p):
        ys = p[..., 1:].square().sum(dim=-1).clamp(min=self.tiny).sqrt()
        return ys.clamp(min=self.f_eval_floor).unbind(dim=-1)

    def get_Lambda(self, p, occupancies=None):
        idxs = self.idxs_in + self.idxs_out
        n_in = len(self.idxs_in)

        ys = self._leg_momenta(p)
        get_f = {i: self.particles[i].get_f for i in idxs} | (occupancies or {})
        fs = [get_f[idx](y) for idx, y in zip(idxs, ys, strict=True)]
        blocked = [1 + self.particles[idx].sign * f for idx, f in zip(idxs, fs, strict=True)]
        f_in, f_out = fs[:n_in], fs[n_in:]
        blocked_in, blocked_out = blocked[:n_in], blocked[n_in:]

        # df1/dt = gain - loss for the observed leg: gain = f_out*(1+-f_in), loss = f_in*(1+-f_out)
        Lambda_gain = math.prod(f_out + blocked_in)
        Lambda_loss = math.prod(f_in + blocked_out)

        # net is affine in f1: kappa = -d(net)/df1, folded without leg-1's factor so no division
        sign1 = self.particles[idxs[0]].sign
        loss_ex1 = math.prod(f_in[1:] + blocked_out)
        gain_ex1 = math.prod(f_out + blocked_in[1:])
        return Lambda_gain - Lambda_loss, Lambda_gain, Lambda_loss, loss_ex1 - sign1 * gain_ex1

    def get_amplitude(self, p):
        raise NotImplementedError
