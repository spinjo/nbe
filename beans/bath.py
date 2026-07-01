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

            # force populate to avoid races
            particle.get_number_density()
            particle.get_energy_density()
            particle.get_Fdeg()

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
        across ranks. world_size==1 takes the original two-pass path (byte-identical); world_size>1
        all-reduces the summary stats (s1, s2, count) and forms the pooled mean/variance."""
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

    def _reduce_mc_pooled(self, s1, s2, n_local):
        """Per-outer-sample mean and standard error from pre-accumulated inner-MC sums s1=Σx, s2=Σx^2
        over `n_local` samples per rank. Used by the chunked `accumulate` path: a single all-reduce of
        the running sums combines both ranks and chunks (pooled one-pass form; the accumulate==1 path
        keeps the byte-identical two-pass `_reduce_mc`)."""
        n_total = n_local * get_world_size()
        if get_world_size() > 1:
            stats = all_reduce_sum_(torch.stack([s1, s2]))
            s1, s2 = stats[0], stats[1]
        mean = s1 / n_total
        var = (s2 - s1 * s1 / n_total) / (n_total - 1)
        std = (var.clamp(min=self.tiny) / n_total).sqrt().clamp(min=self.eps)
        return mean, std

    @torch.no_grad()  # detached data; also keeps madspace off the autograd tape
    def get_collision_step_term(self, y1, nsamples, ip=0, accumulate=1):
        """Per-outer-sample step term y^2*(C/H) and its MC std, for particle `ip`.

        y1 (Ns,)/(Ns,1) is the fixed outer momentum; inner MC over nsamples. REQUIRES particles
        prepared at batch B=Ns. C/H = integrand/(2E)/H from H*df/dlogx = integrand/(2E); fitting
        y^2*f makes the y^2 the entire density conversion. Under multi-GPU the inner MC is split over
        ranks (data parallel); y1 must be identical across ranks (broadcast by the stepper).

        `accumulate` (>=1) averages that many independent inner-MC chunks (a fresh phase-space draw
        each) into one estimator: effective nsamples*accumulate samples, std down by ~sqrt(accumulate),
        at ONE chunk's peak memory (Ns x n_local). Use it to cut the collision noise that roughens the
        stepped n(x) without inflating the outer batch or the per-call memory."""
        y1 = y1.reshape(-1, 1)  # (Ns, 1)
        E1 = self.particles[ip].get_energy(y1)
        H = self.get_hubble().reshape(-1, 1)  # global per outer sample
        n_local = self._split_nsamples(nsamples)

        def chunk():  # one independent inner-MC draw -> per-inner-sample C/H estimator (Ns, n_local)
            integrand = 0.0
            for proc in self.process_list_by_particle[ip]:
                proc.collision_contribution(n_local, y1=y1)
                integrand = integrand + proc.results["integrand"]  # amp * Lambda * det
            return integrand / (2 * E1) / H

        if accumulate == 1:
            c_over_h, std = self._reduce_mc(chunk())  # byte-identical single-chunk path
        else:
            s1 = s2 = (
                0.0  # pool the running sums over chunks (bounded memory), reduce once at the end
            )
            for _ in range(accumulate):
                d = chunk()
                s1 = s1 + d.sum(dim=-1)
                s2 = s2 + d.square().sum(dim=-1)
            c_over_h, std = self._reduce_mc_pooled(s1, s2, n_local * accumulate)

        y2 = y1.squeeze(-1) ** 2
        return CollisionStepTerm(step_term=y2 * c_over_h, std=y2 * std, c_over_h=c_over_h)

    @torch.no_grad()  # detached data; also keeps madspace off the autograd tape
    def get_collision_breakdown(self, y1, nsamples, ip=0):
        """Per-outer-sample gain/loss/net collision rates normalized by H, with MC std (diagnostic).
        Same machinery + B=Ns requirement as get_collision_step_term."""
        y1 = y1.reshape(-1, 1)  # (Ns, 1)
        E1 = self.particles[ip].get_energy(y1)
        H = self.get_hubble().reshape(-1, 1)
        n_local = self._split_nsamples(nsamples)
        integrand = integrand_pls = integrand_mns = 0.0
        for proc in self.process_list_by_particle[ip]:
            proc.collision_contribution(n_local, y1=y1)
            integrand = integrand + proc.results["integrand"]
            integrand_pls = integrand_pls + proc.results["integrand_pls"]  # gain (Gamma_+)
            integrand_mns = integrand_mns + proc.results["integrand_mns"]  # loss (Gamma_-)

        def mean_std(integ):
            return self._reduce_mc(integ / (2 * E1) / H)  # (Ns,), combined across ranks

        net, net_std = mean_std(integrand)
        gain, gain_std = mean_std(integrand_pls)
        loss, loss_std = mean_std(integrand_mns)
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
    def __init__(self, idxs_in, idxs_out, particles):
        super().__init__()
        self.particles = particles

        assert len(idxs_in) == 2 and len(idxs_out) == 2
        self.idxs_in = idxs_in
        self.idxs_out = idxs_out

        self.tiny = self.particles[0].tiny
        self.eps = self.particles[0].eps

        self.mapping = TPropagatorMapping(integration_order=[0], invariant_power=0.7)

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

    def collision_contribution(self, nsamples, y1=None):
        p, det = self.sample_phase_space(nsamples, y1=y1)
        y2 = p[..., 1, 1:].square().sum(dim=-1).clamp(min=self.tiny).sqrt()
        logprob_ys = self.particles[self.idxs_in[1]].get_log_prob(y2)
        if y1 is None:
            y1 = p[..., 0, 1:].square().sum(dim=-1).clamp(min=self.tiny).sqrt()
            logprob_ys += self.particles[self.idxs_in[0]].get_log_prob(y1)

        Lambda, Lambda_pls, Lambda_mns = self.get_Lambda(p)
        amplitude, logprob_amp = self.get_amplitude(p)
        integrand = amplitude * Lambda * det
        integrand_pls = amplitude * Lambda_pls * det
        integrand_mns = amplitude * Lambda_mns * det

        pt1, pt2, pt3, pt4 = [self.particles[i] for i in self.idxs_in + self.idxs_out]
        norm_pls = (
            pt1.get_number_density() * pt2.get_number_density() * pt3.get_Fdeg() * pt4.get_Fdeg()
        )
        norm_mns = (
            pt3.get_number_density() * pt4.get_number_density() * pt1.get_Fdeg() * pt2.get_Fdeg()
        )
        normalization = norm_pls * norm_mns / (norm_pls + norm_mns).clamp(min=self.eps)

        self.results = {
            "integrand": integrand,
            "integrand_pls": integrand_pls,
            "integrand_mns": integrand_mns,
            "normalization": normalization,
            "logprob": logprob_ys + logprob_amp,
        }

    def sample_phase_space(self, nsamples, y1=None):
        # y1 given: single outer momentum (B, 1) broadcast over inner N; y1 None: both sampled (B, N).
        # Either way p_lab is (B, N, 4, 4).
        i1, i2 = self.idxs_in
        i3, i4 = self.idxs_out

        if y1 is None:
            y1, log_prob_y1 = self.particles[i1].sample(nsamples=nsamples)
            sampled_y1 = True
        else:
            sampled_y1 = False

        y2, log_prob_y2 = self.particles[i2].sample(nsamples=nsamples)

        # initial state, lab frame
        phi1, theta1, prob_angles1 = sample_spherical_angles(y1.shape, y1.device, y1.dtype)
        phi2, theta2, prob_angles2 = sample_spherical_angles(y2.shape, y2.device, y2.dtype)
        E1 = self.particles[i1].get_energy(y1)
        E2 = self.particles[i2].get_energy(y2)
        p1 = torch.stack([E1, *spherical_to_cartesian(y1, phi1, theta1)], dim=-1)
        p2 = torch.stack([E2, *spherical_to_cartesian(y2, phi2, theta2)], dim=-1)

        # final state, madspace z-aligned frame
        e_cm = get_mass(p1 + p2)
        masses = [
            self.particles[i].mass.view(-1, *([1] * (e_cm.ndim - 1))).expand(*e_cm.shape)
            for i in [i3, i4]
        ]
        r1, r2 = torch.rand((*e_cm.shape, 2), device=y1.device).unbind(dim=-1)
        inputs = [r1, r2, e_cm, *masses]
        inputs = [x.reshape(-1).detach() for x in inputs]
        p, det_out = self._madspace_map(inputs, y1.device)
        p = p.view(*e_cm.shape, 4, 4)
        det_out = det_out.view(*e_cm.shape)
        det_out *= (2 * math.pi) ** -2  # madspace convention

        # boost back to lab frame
        p1_bcast = p1.expand_as(p2) if not sampled_y1 else p1
        _, trafo_inv = trafo_to_z_axis(p1_bcast, p2)
        p_final = p[..., 2:, :] @ trafo_inv.transpose(-1, -2)
        p_initial = torch.stack([p1_bcast, p2], dim=-2)
        p_lab = torch.cat([p_initial, p_final], dim=-2)
        valid = (det_out >= self.tiny).unsqueeze(-1).unsqueeze(-1)
        p_lab = torch.where(valid, p_lab, 0.0)

        # determinant
        diff_in2 = y2**2 / ((2 * math.pi) ** 3 * 2 * E2)
        prob_in2 = log_prob_y2.exp() * prob_angles2
        factor_in2 = diff_in2 / prob_in2.clamp(min=self.tiny)
        if sampled_y1:
            diff_in1 = y1**2 / ((2 * math.pi) ** 3 * 2 * E1)
            prob_in1 = log_prob_y1.exp() * prob_angles1
            factor_in1 = diff_in1 / prob_in1.clamp(min=self.tiny)
            factor_in = factor_in1 * factor_in2
        else:
            factor_in = factor_in2
        det = det_out * factor_in
        return p_lab, det

    def get_Lambda(self, p):
        i1, i2 = self.idxs_in
        i3, i4 = self.idxs_out
        idxs = self.idxs_in + self.idxs_out

        ys = p[..., 1:].square().sum(dim=-1).clamp(min=self.tiny).sqrt()
        ys = ys.clamp(min=self.eps).unbind(dim=-1)
        fs = [self.particles[idxs[i]].get_f(y) for i, y in enumerate(ys)]
        f1, f2, f3, f4 = fs

        Lambda_pls = (
            f1 * f2 * (1 + self.particles[i3].sign * f3) * (1 + self.particles[i4].sign * f4)
        )
        Lambda_mns = (
            f3 * f4 * (1 + self.particles[i1].sign * f1) * (1 + self.particles[i2].sign * f2)
        )

        Lambda = Lambda_pls - Lambda_mns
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
        det = det_madspace.clone()

        # extreme e_cm yields unphysical nonzero values; zero them
        det = torch.where(torch.isfinite(det), det, torch.zeros_like(det))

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
