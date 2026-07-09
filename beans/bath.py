import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import torch
from madspace import TPropagatorMapping

from beans.kinematics import (
    get_mass,
    sample_spherical_angles,
    spherical_to_cartesian,
    trafo_to_z_axis,
)
from experiments.distributed import all_reduce_sum_, get_world_size
from experiments.logger import LOGGER


@dataclass(frozen=True)
class CollisionStepTerm:
    """Per-outer-sample Euler step term y^2*(C/H). All shape (Ns,)."""

    step_term: torch.Tensor  # y^2 * (C/H)(y_s)
    std: torch.Tensor
    c_over_h: torch.Tensor  # C/H = df/dlogx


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
    def __init__(
        self,
        particles,
        mP,
        mass0,
        use_gpu=True,
        num_streams=1,
    ):
        # derived classes must set self.process_list and self.process_list_by_particle
        self.particles = particles
        self.mP = mP
        self.mass0 = mass0

        self.tiny = self.particles[0].tiny
        self.eps = self.particles[0].eps

        self.pool = (
            CPUThreadPool(num_streams)
            if not use_gpu or not torch.cuda.is_available()
            else CUDAStreamThreadPool(num_streams)
            if num_streams > 1
            else CUDAStreamPool(num_streams)
        )
        LOGGER.info(f"Initialized {self.pool}")

        self.results = None  # per-process collision results cache

    def get_collision_operator(self, rho, *args, **kwargs):
        raise NotImplementedError

    def reset(self):
        for proc in self.process_list:
            proc.reset()
        self.results = None

    def prepare(self, rho):
        for particle in self.particles:
            particle.prepare(rho)

            # force populate to avoid races (the cheap moments consumed downstream, e.g. in get_hubble)
            particle.get_number_density()
            particle.get_energy_density()

    def get_hubble(self):
        rho = self.particles[0].rho
        x = math.exp(self.particles[0]._logx) * rho.new_ones(rho.shape[0]).view(-1, 1, 1)
        mP = (self.mP * x / self.mass0).clamp(min=self.tiny)
        grav = 1 / mP**2
        rho_total = 0.0
        for particle in self.particles:
            rho_total += particle.get_energy_density().view(-1, 1, 1)
        hubble = (8 * math.pi / 3 * grav * rho_total).clamp(min=self.tiny).sqrt()
        return hubble

    def _split_nsamples(self, nsamples):
        # data-parallel inner-MC split: each rank draws ceil(nsamples/world_size) inner samples
        return -(-nsamples // get_world_size())

    def _reduce_mc(self, delta):
        """Per-outer-sample inner-MC mean and standard error of `delta` (Ns, n_local), combined
        across ranks. world_size==1 uses the direct two-pass mean/variance; world_size>1 all-reduces
        the summary stats (s1, s2, count) and forms the pooled mean/variance."""
        n_local = delta.shape[-1]
        n_total = n_local * get_world_size()
        if get_world_size() == 1:
            mean = delta.mean(dim=-1)
            var = delta.var(dim=-1, correction=1)
        else:
            s1 = delta.sum(dim=-1)
            s2 = delta.square().sum(dim=-1)
            stats = all_reduce_sum_(torch.stack([s1, s2]))  # one collective for both moments
            S1, S2 = stats[0], stats[1]
            mean = S1 / n_total
            var = (S2 - S1 * S1 / n_total) / (n_total - 1)
        std = (var.clamp(min=self.tiny) / n_total).sqrt().clamp(min=self.eps)
        return mean, std

    @staticmethod
    def _chunk_stats(raw):
        # one chunk's (mean, M2, count) via torch's own two-pass var -- numerically stable per chunk,
        # not yet combined across chunks.
        n = raw.shape[-1]
        return raw.mean(dim=-1), raw.var(dim=-1, correction=0) * n, n

    @staticmethod
    def _combine_stats(a, b):
        # Chan et al. parallel variance combination: merges two (mean, M2, count) summaries exactly
        # as if computed from the pooled data, without ever materializing that pooled data.
        mean_a, m2_a, n_a = a
        mean_b, m2_b, n_b = b
        n = n_a + n_b
        delta = mean_b - mean_a
        mean = mean_a + delta * n_b / n
        m2 = m2_a + m2_b + delta**2 * n_a * n_b / n
        return mean, m2, n

    def _reduce_mc_stats(self, mean, m2, n_local):
        """Like `_reduce_mc`, but takes an already-combined local (mean, M2, count) summary instead
        of a raw tensor -- lets a caller fold arbitrarily many chunks via `_combine_stats` at O(1)
        memory instead of concatenating every chunk before reducing once."""
        n_total = n_local * get_world_size()
        if get_world_size() == 1:
            var = m2 / (n_local - 1)
        else:
            s1, s2 = mean * n_local, m2 + mean * mean * n_local
            stats = all_reduce_sum_(torch.stack([s1, s2]))
            S1, S2 = stats[0], stats[1]
            mean = S1 / n_total
            var = (S2 - S1 * S1 / n_total) / (n_total - 1)
        std = (var.clamp(min=self.tiny) / n_total).sqrt().clamp(min=self.eps)
        return mean, std

    @torch.no_grad()  # detached data; also keeps madspace off the autograd tape
    def get_collision_step_term(self, y1, nsamples, ip=0, accumulate=1):
        """Per-outer-sample step term y^2*(C/H) and its MC std, for particle `ip`.

        y1 (Ns,)/(Ns,1) is the fixed outer momentum; inner MC over nsamples. REQUIRES particles
        prepared at batch B=Ns. C/H = integrand/(2E)/H from H*df/dlogx = integrand/(2E); fitting
        y^2*f makes the y^2 the entire density conversion. Under multi-GPU the inner MC is split over
        ranks (data parallel); y1 must be identical across ranks (broadcast by the stepper).

        `accumulate` (>=1) draws that many independent inner-MC chunks and reduces the pooled list
        once: equivalent to a single nsamples*accumulate draw (std ~1/sqrt(accumulate)). Cuts the
        collision noise that roughens the stepped n(x) without inflating the outer batch."""
        y1 = y1.reshape(-1, 1)  # (Ns, 1)
        E1 = self.particles[ip].get_energy(y1)
        H = self.get_hubble().reshape(-1, 1)  # global per outer sample
        n_local = self._split_nsamples(nsamples)

        def chunk():  # one independent inner-MC draw -> per-inner-sample C/H estimator (Ns, n_local)
            integrand = 0.0
            for proc in self.process_list_by_particle[ip]:
                proc.collision_contribution(n_local, y1=y1, breakdown=False)
                integrand = integrand + proc.results["integrand"]  # amp * Lambda * det
            return integrand / (2 * E1) / H

        if accumulate == 1:
            c_over_h, std = self._reduce_mc(chunk())
        else:
            # fold chunks via Chan et al.'s stable parallel-variance combination instead of
            # concatenating every raw chunk first -- bounds memory to a single chunk regardless of
            # how large `accumulate` grows (see get_collision_breakdown, same pattern).
            stats = None
            for _ in range(accumulate):
                new_stats = self._chunk_stats(chunk())
                stats = new_stats if stats is None else self._combine_stats(stats, new_stats)
            c_over_h, std = self._reduce_mc_stats(*stats)

        y2 = y1.squeeze(-1) ** 2
        return CollisionStepTerm(step_term=y2 * c_over_h, std=y2 * std, c_over_h=c_over_h)

    @staticmethod
    def _pareto_k(flat: torch.Tensor, tail_frac: float = 0.2):
        """Method-of-moments generalized-Pareto shape k_hat = 0.5*(1 - mean^2/var) of the excesses
        over the top-`tail_frac` |values| threshold (Hosking & Wallis 1987). Cheap tail-health gate:
        <0.5 comfortable, 0.5-0.7 usable, >0.7 heavy-tailed, >=1 infinite variance."""
        k = max(int(flat.numel() * tail_frac), 5)
        tail = flat.abs().topk(min(k, flat.numel())).values.double()
        excess = (tail - tail.min()).clamp(min=0)
        m, v = excess.mean(), excess.var(correction=0)
        if v <= 0:
            return 0.0
        return float(0.5 * (1.0 - m * m / v))

    @torch.no_grad()
    def get_collision_tail_diagnostics(self, y1, nsamples, ip=0):
        """Tail heaviness of one raw inner-MC chunk, pooled across all outer points: max |share| of
        the total |integrand|, excess kurtosis, and the generalized-Pareto k_hat of the top ~20%
        (see _pareto_k). Diagnostic-only, never called from the production step-term path."""
        y1 = y1.reshape(-1, 1)
        n_local = self._split_nsamples(nsamples)
        integrand = 0.0
        for proc in self.process_list_by_particle[ip]:
            proc.collision_contribution(n_local, y1=y1, breakdown=False)
            integrand = integrand + proc.results["integrand"]
        flat = integrand.reshape(-1).abs()
        total = flat.sum().clamp(min=self.tiny)
        mean, std = flat.mean(), flat.std(correction=0).clamp(min=self.tiny)
        return {
            "max_share": float((flat.max() / total).item()),
            "excess_kurtosis": float((((flat - mean) / std) ** 4).mean().item() - 3.0),
            "pareto_k": self._pareto_k(flat),
        }

    @torch.no_grad()  # detached data; also keeps madspace off the autograd tape
    def get_collision_breakdown(self, y1, nsamples, ip=0, accumulate=1):
        """Per-outer-sample gain/loss/net collision rates normalized by H, with MC std (diagnostic).
        Same machinery + B=Ns requirement as get_collision_step_term. `accumulate` (>=1) draws that
        many independent inner-MC chunks of nsamples each (gain/loss/net drawn jointly per chunk, so
        their per-sample identity net=gain-loss is exact) and reduces the pooled list once --
        equivalent to a single nsamples*accumulate draw. Lets a caller reach an arbitrarily large
        effective sample count at a fixed per-chunk memory footprint (e.g. capped at the march's own
        collision.nsamples budget, already known to fit)."""
        y1 = y1.reshape(-1, 1)  # (Ns, 1)
        E1 = self.particles[ip].get_energy(y1)
        H = self.get_hubble().reshape(-1, 1)
        n_local = self._split_nsamples(nsamples)
        denom = 2 * E1 * H

        def chunk():  # one independent inner-MC draw -> per-inner-sample net/gain/loss over H
            integrand = integrand_pls = integrand_mns = 0.0
            for proc in self.process_list_by_particle[ip]:
                proc.collision_contribution(n_local, y1=y1)
                integrand = integrand + proc.results["integrand"]
                integrand_pls = integrand_pls + proc.results["integrand_pls"]  # gain (Gamma_+)
                integrand_mns = integrand_mns + proc.results["integrand_mns"]  # loss (Gamma_-)
            return integrand / denom, integrand_pls / denom, integrand_mns / denom

        if accumulate == 1:
            net_raw, pls_raw, mns_raw = chunk()
            net, net_std = self._reduce_mc(net_raw)  # (Ns,), combined across ranks
            gain, gain_std = self._reduce_mc(pls_raw)
            loss, loss_std = self._reduce_mc(mns_raw)
        else:
            # fold chunks via Chan et al.'s stable parallel-variance combination instead of
            # concatenating every raw chunk first -- bounds memory to a single chunk regardless of
            # how large `accumulate` grows.
            net_stats = pls_stats = mns_stats = None
            for _ in range(accumulate):
                net_raw, pls_raw, mns_raw = chunk()
                new_stats = (
                    self._chunk_stats(net_raw),
                    self._chunk_stats(pls_raw),
                    self._chunk_stats(mns_raw),
                )
                if net_stats is None:
                    net_stats, pls_stats, mns_stats = new_stats
                else:
                    net_stats = self._combine_stats(net_stats, new_stats[0])
                    pls_stats = self._combine_stats(pls_stats, new_stats[1])
                    mns_stats = self._combine_stats(mns_stats, new_stats[2])
            net, net_std = self._reduce_mc_stats(*net_stats)
            gain, gain_std = self._reduce_mc_stats(*pls_stats)
            loss, loss_std = self._reduce_mc_stats(*mns_stats)
        return CollisionBreakdown(
            gain=gain,
            loss=loss,
            net=net,
            gain_std=gain_std,
            loss_std=loss_std,
            net_std=net_std,
            hubble=H.squeeze(-1),
        )


class Task:
    def execute(self, stream: torch.cuda.Stream | None = None, **kwargs):
        if stream is None:
            return self._execute(**kwargs)
        else:
            with torch.cuda.stream(stream):
                self._execute(**kwargs)


class CollisionTerm(Task):
    def __init__(self, idxs_in, idxs_out, particles, invariant_power=0.7, multiplicity=1.0):
        super().__init__()
        self.particles = particles

        assert len(idxs_in) >= 2 and len(idxs_out) >= 2
        self.idxs_in = idxs_in
        self.idxs_out = idxs_out
        self.multiplicity = (
            multiplicity  # rate multiplicity (identical-particle decomposition, e.g. 2C2+3C3)
        )

        self.tiny = self.particles[0].tiny
        self.eps = self.particles[0].eps

        # n_out-body final state (n_in>2 needs no mapping: the extra incoming legs are free samples,
        # not phase-space-constrained); integration_order=[0..n_out-2] is always a valid t-propagator chain
        n_out = len(idxs_out)
        self.mapping = TPropagatorMapping(
            integration_order=list(range(n_out - 1)), invariant_power=invariant_power
        )

        self.results = None

    def reset(self):
        self.results = None

    def __repr__(self):
        string_in = "".join([str(idx) for idx in self.idxs_in])
        string_out = "".join([str(idx) for idx in self.idxs_out])
        return f"{string_in}<->{string_out}"

    def set_kwargs(self, **kwargs):
        self.kwargs = kwargs

    def _execute(self):
        y1 = self.kwargs.get("y1", None)
        nsamples = self.kwargs["nsamples"]
        return self.collision_contribution(nsamples, y1=y1)

    def collision_contribution(self, nsamples, y1=None, breakdown=True):
        # breakdown=False (the march step term) skips the gain/loss split -- only `integrand` is read
        # there; the pls/mns grids are needed solely by get_collision_breakdown (diagnostic/eval).
        p, det = self.sample_phase_space(nsamples, y1=y1)

        Lambda, Lambda_pls, Lambda_mns = self.get_Lambda(p)
        amplitude, _ = self.get_amplitude(p)
        self.results = {"integrand": self.multiplicity * amplitude * Lambda * det}
        if breakdown:
            self.results["integrand_pls"] = self.multiplicity * amplitude * Lambda_pls * det
            self.results["integrand_mns"] = self.multiplicity * amplitude * Lambda_mns * det

    def sample_phase_space(self, nsamples, y1=None):
        # y1 given: single outer momentum (B, 1) broadcast over inner N; y1 None: all incoming sampled
        # (B, N). Either way p_lab is (B, N, n_in+n_out, 4). i1 is the outer/observed leg; the remaining
        # n_in-1 incoming legs are free samples (unconstrained, like i1) -- only the outgoing side is a
        # phase-space-constrained (n_out-body, madspace) mapping.
        i1, *i_rest = self.idxs_in
        idxs_out = self.idxs_out
        n_out = len(idxs_out)

        if y1 is None:
            y1, log_prob_y1 = self.particles[i1].sample(nsamples=nsamples)
            sampled_y1 = True
        else:
            sampled_y1 = False

        ys_rest, log_prob_rest = [], []
        for idx in i_rest:
            y_k, log_prob_k = self.particles[idx].sample(nsamples=nsamples)
            ys_rest.append(y_k)
            log_prob_rest.append(log_prob_k)

        # initial state, lab frame
        phi1, theta1, prob_angles1 = sample_spherical_angles(y1.shape, y1.device, y1.dtype)
        E1 = self.particles[i1].get_energy(y1)
        p1 = torch.stack([E1, *spherical_to_cartesian(y1, phi1, theta1)], dim=-1)

        p_rest, prob_angles_rest, E_rest = [], [], []
        for idx, y_k in zip(i_rest, ys_rest, strict=True):
            phi_k, theta_k, prob_angles_k = sample_spherical_angles(
                y_k.shape, y_k.device, y_k.dtype
            )
            E_k = self.particles[idx].get_energy(y_k)
            p_k = torch.stack([E_k, *spherical_to_cartesian(y_k, phi_k, theta_k)], dim=-1)
            p_rest.append(p_k)
            prob_angles_rest.append(prob_angles_k)
            E_rest.append(E_k)

        p_rest_sum = p_rest[0]
        for p_k in p_rest[1:]:
            p_rest_sum = p_rest_sum + p_k

        # final state, madspace z-aligned frame
        e_cm = get_mass(p1 + p_rest_sum)
        masses = [
            self.particles[i].mass.view(-1, *([1] * (e_cm.ndim - 1))).expand(*e_cm.shape)
            for i in idxs_out
        ]
        n_random = 3 * n_out - 4
        randoms = torch.rand((*e_cm.shape, n_random), device=y1.device).unbind(dim=-1)
        inputs = [*randoms, e_cm, *masses]
        inputs = [x.reshape(-1).detach() for x in inputs]
        p, det_out = self._madspace_map(inputs, y1.device)
        p = p.view(*e_cm.shape, n_out + 2, 4)
        det_out = det_out.view(*e_cm.shape)
        det_out *= (2 * math.pi) ** (4 - 3 * n_out)  # madspace convention

        # boost back to lab frame
        p1_bcast = p1.expand_as(p_rest_sum) if not sampled_y1 else p1
        _, trafo_inv = trafo_to_z_axis(p1_bcast, p_rest_sum)
        p_final = p[..., 2:, :] @ trafo_inv.transpose(-1, -2)
        p_initial = torch.stack([p1_bcast, *p_rest], dim=-2)
        p_lab = torch.cat([p_initial, p_final], dim=-2)
        valid = (det_out >= self.tiny).unsqueeze(-1).unsqueeze(-1)
        p_lab.masked_fill_(~valid, 0.0)

        # determinant: one factor per freely-sampled incoming leg (i1 only when sampled_y1)
        factor_in = None
        for y_k, E_k, log_prob_k, prob_angles_k in zip(
            ys_rest, E_rest, log_prob_rest, prob_angles_rest, strict=True
        ):
            diff_k = y_k**2 / ((2 * math.pi) ** 3 * 2 * E_k)
            prob_k = log_prob_k.exp() * prob_angles_k
            factor_k = diff_k / prob_k.clamp(min=self.tiny)
            factor_in = factor_k if factor_in is None else factor_in * factor_k
        if sampled_y1:
            diff_in1 = y1**2 / ((2 * math.pi) ** 3 * 2 * E1)
            prob_in1 = log_prob_y1.exp() * prob_angles1
            factor_in1 = diff_in1 / prob_in1.clamp(min=self.tiny)
            factor_in = factor_in1 if factor_in is None else factor_in1 * factor_in
        det = det_out * factor_in
        return p_lab, det

    def get_Lambda(self, p):
        idxs = self.idxs_in + self.idxs_out
        n_in = len(self.idxs_in)

        ys = p[..., 1:].square().sum(dim=-1).clamp(min=self.tiny).sqrt()
        ys = ys.clamp(min=self.eps).unbind(dim=-1)
        fs = [self.particles[idx].get_f(y) for idx, y in zip(idxs, ys, strict=True)]
        f_in, f_out = fs[:n_in], fs[n_in:]

        def fold(factors):
            out = factors[0]
            for factor in factors[1:]:
                out = out * factor
            return out

        blocked_out = [
            1 + self.particles[idxs[n_in + j]].sign * f_out[j] for j in range(len(f_out))
        ]
        blocked_in = [1 + self.particles[idxs[j]].sign * f_in[j] for j in range(len(f_in))]
        # df1/dt = gain - loss for the observed incoming leg 1:
        #   gain = f_out * (1 +- f_in)  = f3 f4 (1+f1)(1+f2)  (reverse process repopulates leg 1)
        #   loss = f_in  * (1 +- f_out) = f1 f2 (1+f3)(1+f4)  (forward process depletes leg 1)
        Lambda_pls = fold(f_out + blocked_in)  # gain
        Lambda_mns = fold(f_in + blocked_out)  # loss

        Lambda = Lambda_pls - Lambda_mns  # = gain - loss = +df/dt
        return Lambda, Lambda_pls, Lambda_mns

    def get_amplitude(self, p):
        raise NotImplementedError

    def _madspace_map(self, inputs, device):
        on_cuda = device.type == "cuda"

        if on_cuda:
            current = torch.cuda.current_stream(device)
            current.synchronize()
        p_list, det_madspace = self.mapping.map_forward(inputs)

        p = torch.stack(p_list, dim=-2)

        # extreme e_cm yields unphysical nonzero values; zero them
        det = torch.where(
            torch.isfinite(det_madspace), det_madspace, torch.zeros_like(det_madspace)
        )

        if on_cuda:
            current.synchronize()
        return p, det


class CPUThreadPool:
    # not reproducible for num_workers>1
    def __init__(self, num_workers: int):
        self.num_workers = num_workers
        self.threads_per_worker = max(1, torch.get_num_threads() // num_workers)
        self.executor = ThreadPoolExecutor(max_workers=num_workers, initializer=self._init_worker)

    def __repr__(self):
        return f"CPUThreadPool(num_workers={self.executor._max_workers}, threads_per_worker={self.threads_per_worker})"

    def _init_worker(self):
        torch.set_num_threads(self.threads_per_worker)

    def execute(self, processes: list):
        futures = [self.executor.submit(proc.execute) for proc in processes]
        for f in futures:
            f.result()


class CUDAStreamPool:
    def __init__(self, num_streams: int, device: torch.device = None):
        self.device = device or torch.device("cuda")
        self.streams = [torch.cuda.Stream(device=self.device) for _ in range(num_streams)]

    def __repr__(self):
        return f"CUDAStreamPool(num_streams={len(self.streams)}, device={self.device})"

    def execute(self, processes: list):
        caller = torch.cuda.current_stream(self.device)
        used = []
        for i, proc in enumerate(processes):
            stream = self.streams[i % len(self.streams)]
            if stream not in used:
                stream.wait_stream(caller)
                used.append(stream)
            proc.execute(stream=stream)
        for stream in used:
            caller.wait_stream(stream)


class CUDAStreamThreadPool:
    # not reproducible for num_workers>1
    def __init__(self, num_workers: int, device: torch.device = None):
        self.device = device or torch.device("cuda")
        self.streams = [torch.cuda.Stream(device=self.device) for _ in range(num_workers)]
        self.executor = ThreadPoolExecutor(max_workers=num_workers)

    def __repr__(self):
        return f"CUDAStreamThreadPool(num_streams={len(self.streams)}, device={self.device})"

    def execute(self, processes: list):
        caller = torch.cuda.current_stream(self.device)
        for stream in self.streams:
            stream.wait_stream(caller)
        futures = [
            self.executor.submit(proc.execute, stream=self.streams[i % len(self.streams)])
            for i, proc in enumerate(processes)
        ]
        for f in futures:
            f.result()
        for stream in self.streams:
            caller.wait_stream(stream)
