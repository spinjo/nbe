import contextlib
import itertools
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import torch
from madspace import Flow, TPropagatorMapping, default_context, default_cuda_context
from madspace.torch import FunctionModule

from beans.kinematics import (
    get_mass,
    sample_spherical_angles,
    spherical_to_cartesian,
    trafo_to_z_axis,
)
from beans.natgrad import FlowTrainer
from experiments.distributed import all_reduce_sum_, get_world_size
from experiments.logger import LOGGER

# unique per-flow prefix (two Flows sharing a prefix in one Context is a ValueError)
_madnis_flow_counter = itertools.count()


def _madnis_context(device: torch.device):
    return default_cuda_context() if device.type == "cuda" else default_context()


@dataclass(frozen=True)
class CollisionStepTerm:
    """Per-outer-sample Euler step term y^2*(C/H). All shape (Ns,)."""

    step_term: torch.Tensor  # y^2 * (C/H)(y_s)
    std: torch.Tensor
    c_over_h: torch.Tensor  # C/H = df/dlogx
    kappa: torch.Tensor = (
        None  # (Gamma_-/H) d/df-style specific relaxation rate = -d(C/H)/df at the observed leg,
        # >=0; the diagonal Jacobian for the semi-implicit (Patankar) solve. Unweighted (a rate on f).
    )

    @staticmethod
    def cat(terms):
        """Concatenate per-outer-sample step terms from independent outer batches into one
        (pool*Ns,) term; a single chunk returns unchanged. kappa stays None if any chunk's is None."""
        if len(terms) == 1:
            return terms[0]
        kappa = None if terms[0].kappa is None else torch.cat([t.kappa for t in terms])
        return CollisionStepTerm(
            step_term=torch.cat([t.step_term for t in terms]),
            std=torch.cat([t.std for t in terms]),
            c_over_h=torch.cat([t.c_over_h for t in terms]),
            kappa=kappa,
        )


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
        madnis=None,
    ):
        # derived classes must set self.process_list and self.process_list_by_particle
        self.particles = particles
        self.mP = mP
        self.mass0 = mass0

        # optional MadNIS importance-sampling flow; off unless enabled
        self.madnis_cfg = madnis if (madnis and madnis.enabled) else None
        if self.madnis_cfg is not None:
            loss = self.madnis_cfg.loss
            assert loss in ("variance", "kl"), (
                f"collision.madnis.loss must be variance|kl, got {loss}"
            )
            assert get_world_size() == 1, (
                "MadNIS flow needs synced params across ranks (not yet); run single-process"
            )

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

    def _ensure_madnis(self, device):
        # build each flow once, serially outside the stream/thread pool (shared Context is not
        # race-safe). No-op when madnis is off.
        if self.madnis_cfg is None:
            return
        for proc in self.process_list:
            proc._init_madnis(device, self.madnis_cfg)

    def madnis_training_step(self):
        """One online update per CollisionTerm with an active flow trainer, consuming the stash left
        by its last collision_contribution call. Needs grad, so not @no_grad."""
        diagnostics = {}
        for proc in self.process_list:
            if proc._flow_trainer is not None and proc._train_stash is not None:
                diagnostics[repr(proc)] = proc._flow_trainer.step(proc._train_stash)
                proc._train_stash = None
        return diagnostics

    @torch.no_grad()  # detached data; also keeps madspace off the autograd tape
    def get_collision_step_term(self, y1, nsamples, ip=0, accumulate=1):
        """Per-outer-sample step term y^2*(C/H) and its MC std, for particle `ip`.

        y1 (Ns,)/(Ns,1) is the fixed outer momentum; inner MC over nsamples. Requires particles
        prepared at batch B=Ns. Multi-GPU splits the inner MC across ranks; y1 must match across ranks.

        `accumulate` (>=1) draws that many independent inner-MC chunks and pools them once,
        equivalent to a single nsamples*accumulate draw (std ~1/sqrt(accumulate))."""
        y1 = y1.reshape(-1, 1)  # (Ns, 1)
        self._ensure_madnis(y1.device)
        E1 = self.particles[ip].get_energy(y1)
        H = self.get_hubble().reshape(-1, 1)  # global per outer sample
        n_local = self._split_nsamples(nsamples)

        def chunk():  # one inner-MC draw -> per-inner-sample (net, kappa) C/H estimators (Ns, n_local)
            integrand = 0.0
            kappa = 0.0
            for proc in self.process_list_by_particle[ip]:
                proc.collision_contribution(n_local, y1=y1, breakdown=False, with_kappa=True)
                integrand = integrand + proc.results["integrand"]  # amp * Lambda * det (net)
                kappa = (
                    kappa + proc.results["integrand_kappa"]
                )  # amp * (-d net/df1) * det (>=0 at equilib)
            return integrand / (2 * E1) / H, kappa / (2 * E1) / H

        if accumulate == 1:
            net_ch, kappa_ch = chunk()
            c_over_h, std = self._reduce_mc(net_ch)
            kappa_over_h = kappa_ch.mean(
                dim=-1
            )  # relaxation rate: affects iteration only, mean is enough
        else:
            # fold chunks via Chan et al.'s parallel-variance combination -- bounds memory to one
            # chunk regardless of `accumulate` (see get_collision_breakdown, same pattern).
            stats, kappas = None, []
            for _ in range(accumulate):
                net_ch, kappa_ch = chunk()
                new_stats = self._chunk_stats(net_ch)
                stats = new_stats if stats is None else self._combine_stats(stats, new_stats)
                kappas.append(kappa_ch.mean(dim=-1))
            c_over_h, std = self._reduce_mc_stats(*stats)
            kappa_over_h = torch.stack(kappas).mean(dim=0)

        y2 = y1.squeeze(-1) ** 2
        # g_p-weight y^2*E1^(p-1): p=1 (default) is the byte-identical y^2-only fast path; p=0/2 fold
        # in the particle's own e_power (see AbstractParticle.g_weight).
        e_power = self.particles[ip].e_power
        if e_power == 1:
            weight = y2
        else:
            E1_flat = E1.reshape(-1).clamp(min=self.tiny)
            weight = y2 / E1_flat if e_power == 0 else y2 * E1_flat
        # kappa is a rate on f, so (unlike step_term) it carries NO g_p weight -- the weight cancels
        # in d(step_term)/d(g). Clamped >=0: negative (growth) directions fall back to explicit-in-f.
        return CollisionStepTerm(
            step_term=weight * c_over_h,
            std=weight * std,
            c_over_h=c_over_h,
            kappa=kappa_over_h.clamp(min=0.0),
        )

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
        self._ensure_madnis(y1.device)
        n_local = self._split_nsamples(nsamples)
        integrand = 0.0
        for proc in self.process_list_by_particle[ip]:
            proc.collision_contribution(n_local, y1=y1, breakdown=False, for_training=False)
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
    def get_collision_breakdown(self, y1, nsamples, ip=0, accumulate=1, by_process=False):
        """Per-outer-sample gain/loss/net collision rates normalized by H, with MC std (diagnostic).
        Same machinery + B=Ns requirement as get_collision_step_term. `accumulate` (>=1) pools that
        many independent inner-MC chunks (gain/loss/net drawn jointly, so net=gain-loss exactly),
        equivalent to one nsamples*accumulate draw at fixed per-chunk memory.

        `by_process` returns (total, {repr(proc): CollisionBreakdown}) instead; total is identical
        to by_process=False."""
        y1 = y1.reshape(-1, 1)  # (Ns, 1)
        self._ensure_madnis(y1.device)
        E1 = self.particles[ip].get_energy(y1)
        H = self.get_hubble().reshape(-1, 1)
        n_local = self._split_nsamples(nsamples)
        denom = 2 * E1 * H
        procs = self.process_list_by_particle[ip]

        def chunk():  # one independent inner-MC draw -> per-inner-sample (net, gain, loss) over H,
            # for the total and (when by_process) for each process from the same draw
            integrand = integrand_pls = integrand_mns = 0.0
            per_proc = []
            for proc in procs:
                proc.collision_contribution(n_local, y1=y1, for_training=False)
                r = proc.results
                integrand = integrand + r["integrand"]
                integrand_pls = integrand_pls + r["integrand_pls"]  # gain (Gamma_+)
                integrand_mns = integrand_mns + r["integrand_mns"]  # loss (Gamma_-)
                if by_process:
                    per_proc.append(
                        (
                            r["integrand"] / denom,
                            r["integrand_pls"] / denom,
                            r["integrand_mns"] / denom,
                        )
                    )
            return (integrand / denom, integrand_pls / denom, integrand_mns / denom), per_proc

        if accumulate == 1:
            total_raw, per_raw = chunk()
            reduced_total = [self._reduce_mc(t) for t in total_raw]  # (net, gain, loss) w/ stds
            reduced_per = [[self._reduce_mc(t) for t in triple] for triple in per_raw]
        else:
            # fold chunks via Chan et al.'s parallel-variance combination -- bounds memory to one
            # chunk regardless of `accumulate`.
            total_stats = per_stats = None
            for _ in range(accumulate):
                total_raw, per_raw = chunk()
                new_total = tuple(self._chunk_stats(t) for t in total_raw)
                new_per = [tuple(self._chunk_stats(t) for t in triple) for triple in per_raw]
                if total_stats is None:
                    total_stats, per_stats = new_total, new_per
                else:
                    total_stats = tuple(
                        self._combine_stats(a, b)
                        for a, b in zip(total_stats, new_total, strict=True)
                    )
                    per_stats = [
                        tuple(self._combine_stats(a, b) for a, b in zip(olds, news, strict=True))
                        for olds, news in zip(per_stats, new_per, strict=True)
                    ]
            reduced_total = [self._reduce_mc_stats(*s) for s in total_stats]
            reduced_per = [[self._reduce_mc_stats(*s) for s in triple] for triple in per_stats]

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

        total = to_breakdown(reduced_total)
        if not by_process:
            return total
        per = {}
        for proc, r in zip(procs, reduced_per, strict=True):
            key = repr(proc)
            if key in per:  # two processes with identical index patterns: disambiguate
                key = f"{key}#{len(per)}"
            per[key] = to_breakdown(r)
        return total, per


class Task:
    def execute(self, stream: torch.cuda.Stream | None = None, **kwargs):
        if stream is None:
            return self._execute(**kwargs)
        else:
            with torch.cuda.stream(stream):
                self._execute(**kwargs)


class CollisionTerm(Task):
    def __init__(
        self,
        idxs_in,
        idxs_out,
        particles,
        invariant_power=0.7,
        multiplicity=1.0,
        f_eval_floor=None,
    ):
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
        # momentum floor for the get_f evaluation in get_Lambda (distinct from tiny, the sqrt guard):
        # reads f at its flat physical value instead of the g=y^2*f parametrization's |p|->0 spike.
        # Defaults to eps (no-op); subclasses raise it where a soft final leg can reach |p|=0.
        self.f_eval_floor = self.eps if f_eval_floor is None else f_eval_floor

        # n_out-body final state (n_in>2 needs no mapping: the extra incoming legs are free samples,
        # not phase-space-constrained); integration_order=[0..n_out-2] is always a valid t-propagator chain
        n_out = len(idxs_out)
        self.mapping = TPropagatorMapping(
            integration_order=list(range(n_out - 1)), invariant_power=invariant_power
        )

        # MadNIS flow dims: 3 per free incoming leg (u_y, u_phi, u_costheta) + (3*n_out-4) final randoms.
        # Observed leg i1 angles are excluded (pure gauge). Flow built lazily in _init_madnis.
        self._madnis_D = 3 * (len(idxs_in) - 1) + 3 * n_out - 4
        self._flow_fwd = None
        self._flow_inv = None
        self._cache_sample = False
        self._madnis_cache = None
        self._flow_trainer = None
        self._train_stash = None

        self.results = None

    def reset(self):
        self.results = None

    def __repr__(self):
        string_in = "".join([str(idx) for idx in self.idxs_in])
        string_out = "".join([str(idx) for idx in self.idxs_out])
        return f"{string_in}<->{string_out}"

    def _init_madnis(self, device, cfg):
        # build this term's flow once (idempotent); see Bath._ensure_madnis for the serial-init constraint.
        if self._flow_fwd is not None:
            return
        ctx = _madnis_context(device)
        flow_index = next(_madnis_flow_counter)
        flow = Flow(
            input_dim=self._madnis_D,
            condition_dim=0,  # unconditioned
            prefix=f"flow{flow_index}_",
            bin_count=cfg.bin_count,
            subnet_hidden_dim=cfg.subnet_hidden_dim,
            subnet_layers=cfg.subnet_layers,
            invert_spline=False,  # forward (sampling) is the cheap direction; inverse only in training
        )
        flow.initialize_globals(ctx)
        self._flow_fwd = FunctionModule(flow.forward_function(), context=ctx)
        self._flow_inv = FunctionModule(flow.inverse_function(), context=ctx)
        # dedicated generator: training subsample draw stays off the global RNG stream
        self._rng = torch.Generator(device=device)
        # per-chunk (v, log q) stash for the training/score hook -- O(Ns*N*D) memory, so opt-in
        self._cache_sample = cfg.cache_sample
        n_params = sum(p.numel() for p in self._flow_fwd.parameters())
        LOGGER.info(f"MadNIS flow for {self!r}: D={self._madnis_D}, params={n_params}")

        training_cfg = cfg.training
        if training_cfg.mode:
            self._flow_trainer = FlowTrainer(self, cfg.loss, training_cfg)

        init_seed = training_cfg.init_seed
        if init_seed is not None:
            # seeded reinit of the (madspace-unseeded) hidden-layer weights for reproducibility;
            # zero-init output layers (std==0) keep identity-at-init.
            self._rng.manual_seed(init_seed + flow_index)
            with torch.no_grad():
                for t in self._flow_fwd.global_params.values():
                    std = t.std(unbiased=False) if t.numel() > 1 else t.abs().max()
                    t.copy_(
                        torch.randn(t.shape, generator=self._rng, dtype=t.dtype, device=t.device)
                        * std
                    )

    def _flow_apply(self, fn, x):
        # (M, D) -> (y (M, D), det (M,)); madspace runs outside torch's stream discipline, so sync
        # around the call on CUDA (mirrors _madspace_map).
        on_cuda = x.device.type == "cuda"
        if on_cuda:
            current = torch.cuda.current_stream(x.device)
            current.synchronize()
        y, det = fn(x)
        if on_cuda:
            current.synchronize()
        return y, det

    def set_kwargs(self, **kwargs):
        self.kwargs = kwargs

    def _execute(self):
        y1 = self.kwargs["y1"]
        nsamples = self.kwargs["nsamples"]
        return self.collision_contribution(nsamples, y1=y1)

    def collision_contribution(
        self, nsamples, y1, breakdown=True, for_training=True, with_kappa=False
    ):
        # breakdown=False (the march step term) skips the gain/loss split -- only `integrand` is read
        # there; the pls/mns grids are needed solely by get_collision_breakdown (diagnostic/eval).
        # with_kappa exposes the own-leg specific relaxation rate (semi-implicit/Patankar solve): one
        # extra elementwise multiply of already-computed factors, no extra sampling/amplitude work.
        # for_training=False (diagnostic callers) must not arm the flow-trainer stash.
        p, det = self.sample_phase_space(nsamples, y1=y1, for_training=for_training)

        Lambda, Lambda_pls, Lambda_mns, kappa_Lambda = self.get_Lambda(p, with_kappa=with_kappa)
        amplitude, _ = self.get_amplitude(p)
        self.results = {"integrand": self.multiplicity * amplitude * Lambda * det}
        if breakdown:
            self.results["integrand_pls"] = self.multiplicity * amplitude * Lambda_pls * det
            self.results["integrand_mns"] = self.multiplicity * amplitude * Lambda_mns * det
        if with_kappa:
            self.results["integrand_kappa"] = self.multiplicity * amplitude * kappa_Lambda * det

        if for_training and self._train_stash is not None:
            v_sub, log_q_sub, idx, base_shape = self._train_stash
            integrand = self.results["integrand"]  # (Ns, N)
            row_norm = (
                integrand.abs().mean(dim=-1, keepdim=True).expand(base_shape).reshape(-1)[idx]
            )
            # skip noise-floor rows (row mean ~0) so one huge sample can't blow up hat_w
            degenerate = row_norm <= self.tiny
            hat_w = torch.where(
                degenerate,
                torch.zeros_like(row_norm),
                integrand.reshape(-1)[idx] / row_norm.clamp(min=self.tiny),
            )
            self._train_stash = (v_sub, log_q_sub, hat_w)

    def sample_phase_space(self, nsamples, y1, for_training=True):
        # y1 is the outer momentum (B, 1) broadcast over inner N; p_lab is (B, N, n_in+n_out, 4).
        # i1 is the observed leg; the remaining incoming legs are free samples (unconstrained) --
        # only the outgoing side is a phase-space-constrained (n_out-body, madspace) mapping.
        i1, *i_rest = self.idxs_in
        idxs_out = self.idxs_out
        n_out = len(idxs_out)
        n_random = 3 * n_out - 4

        # draw all random variables: free-leg momenta, observed-leg + free-leg angles, final randoms
        ys_rest, log_prob_rest = [], []
        for idx in i_rest:
            y_k, log_prob_k = self.particles[idx].sample(nsamples=nsamples)
            ys_rest.append(y_k)
            log_prob_rest.append(log_prob_k)

        phi1, theta1, _ = sample_spherical_angles(y1.shape, y1.device, y1.dtype)

        angles_rest = [sample_spherical_angles(y_k.shape, y_k.device, y_k.dtype) for y_k in ys_rest]
        base_shape = ys_rest[0].shape  # (Ns, N); len(idxs_in)>=2 guarantees >=1 free leg
        randoms = torch.rand((*base_shape, n_random), device=y1.device)

        # optional MadNIS flow: map the draws to the unit cube (per free leg [u_y, u_phi, u_costheta],
        # then the final randoms), push jointly through the flow, and map back. The importance weight
        # gains exp(ld_to+ld_from) per leg and det_flow overall; an identity flow is the plain path.
        flow_factor_rest = det_flow = None
        if self._flow_fwd is not None:
            u_cols, ld_to_rest = [], []
            for idx, y_k, (phi_k, theta_k, _) in zip(i_rest, ys_rest, angles_rest, strict=True):
                u_yk, ld_to_k = self.particles[idx].map_to_unit(y_k)
                ld_to_rest.append(ld_to_k)
                u_cols += [u_yk, phi_k / (2 * math.pi), (theta_k.cos() + 1) / 2]
            u = torch.cat([torch.stack(u_cols, dim=-1), randoms], dim=-1)  # (Ns, N, D)
            v_flat, det_flow_flat = self._flow_apply(self._flow_fwd, u.reshape(-1, self._madnis_D))
            v = v_flat.view(u.shape)
            det_flow = det_flow_flat.view(base_shape)

            ys_rest, angles_rest, flow_factor_rest = [], [], []
            for j, idx in enumerate(i_rest):
                y_kp, ld_from_k = self.particles[idx].map_from_unit(v[..., 3 * j])
                phi_k = 2 * math.pi * v[..., 3 * j + 1]
                theta_k = torch.arccos((2 * v[..., 3 * j + 2] - 1).clamp(-1.0, 1.0))
                ys_rest.append(y_kp)
                angles_rest.append((phi_k, theta_k, 1 / (4 * math.pi)))  # angle prob stays uniform
                flow_factor_rest.append((ld_to_rest[j] + ld_from_k).exp())
            randoms = v[..., -n_random:]

            if self._cache_sample or self._flow_trainer is not None:
                # log q(v): base cube density (log_prob - ld_to per y-dim; uniform elsewhere) minus log det_flow
                log_q_sample = -det_flow.log()
                for log_prob_k, ld_to_k in zip(log_prob_rest, ld_to_rest, strict=True):
                    log_q_sample = log_q_sample + (log_prob_k - ld_to_k)
                if self._cache_sample:
                    self._madnis_cache = {"v": v, "log_q_sample": log_q_sample}
                if self._flow_trainer is not None and for_training:
                    # row-normalization needs the integrand (known only in collision_contribution):
                    # stash the flat index + (Ns, N) shape here, finish there.
                    n_flat = v.shape[0] * v.shape[1]
                    n_train = min(self._flow_trainer.train_samples, n_flat)
                    # with-replacement, off the global RNG stream
                    idx = torch.randint(0, n_flat, (n_train,), generator=self._rng, device=v.device)
                    v_sub = v.reshape(-1, self._madnis_D)[idx]
                    log_q_sub = log_q_sample.reshape(-1)[idx]
                    self._train_stash = (v_sub, log_q_sub, idx, base_shape)

        # initial state, lab frame
        E1 = self.particles[i1].get_energy(y1)
        p1 = torch.stack([E1, *spherical_to_cartesian(y1, phi1, theta1)], dim=-1)

        p_rest, E_rest = [], []
        for idx, y_k, (phi_k, theta_k, _) in zip(i_rest, ys_rest, angles_rest, strict=True):
            E_k = self.particles[idx].get_energy(y_k)
            p_rest.append(torch.stack([E_k, *spherical_to_cartesian(y_k, phi_k, theta_k)], dim=-1))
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
        inputs = [*randoms.unbind(dim=-1), e_cm, *masses]
        inputs = [x.reshape(-1).detach() for x in inputs]
        p, det_out = self._madspace_map(inputs, y1.device)
        p = p.view(*e_cm.shape, n_out + 2, 4)
        det_out = det_out.view(*e_cm.shape)
        det_out *= (2 * math.pi) ** (4 - 3 * n_out)  # madspace convention

        # boost back to lab frame
        p1_bcast = p1.expand_as(p_rest_sum)
        _, trafo_inv = trafo_to_z_axis(p1_bcast, p_rest_sum)
        p_final = p[..., 2:, :] @ trafo_inv.transpose(-1, -2)
        p_initial = torch.stack([p1_bcast, *p_rest], dim=-2)
        p_lab = torch.cat([p_initial, p_final], dim=-2)
        valid = (det_out >= self.tiny).unsqueeze(-1).unsqueeze(-1)
        p_lab.masked_fill_(~valid, 0.0)

        # determinant: one factor per freely-sampled incoming leg (the i_rest legs; the fixed outer
        # leg i1 is not integrated); the flow factors extend it when madnis is on
        factor_in = None
        for k, (y_k, E_k, log_prob_k) in enumerate(
            zip(ys_rest, E_rest, log_prob_rest, strict=True)
        ):
            diff_k = y_k**2 / ((2 * math.pi) ** 3 * 2 * E_k)
            prob_k = log_prob_k.exp() * angles_rest[k][2]
            factor_k = diff_k / prob_k.clamp(min=self.tiny)
            if flow_factor_rest is not None:
                factor_k = factor_k * flow_factor_rest[k]
            factor_in = factor_k if factor_in is None else factor_in * factor_k
        det = det_out * factor_in
        if det_flow is not None:
            det = det * det_flow
        return p_lab, det

    @contextlib.contextmanager
    def narrowed_i_rest_particles(self):
        """Temporarily re-prepare each i_rest particle at a single-row slice of its rho. Every outer
        batch row is the same control point, so narrowing to size 1 lets prepared state broadcast
        against the trainer's flat (n_train, D) subsample. Training path only."""
        idxs = sorted(set(self.idxs_in[1:]))
        saved = [(i, self.particles[i].rho) for i in idxs]
        for i, rho in saved:
            assert (rho == rho[:1]).all(), (
                f"particle {i}: batch rows are not the same control point"
            )
        for i, rho in saved:
            self.particles[i].prepare(rho[:1])
        try:
            yield
        finally:
            for i, rho in saved:
                self.particles[i].prepare(rho)

    def get_madnis_score(self, v):
        # log q(v) under the current flow + current particle proposals, for the later MadNIS loss
        # (arXiv:2212.06172). v: (Ns, N, D) post-flow unit-cube points (particles prepared at Ns).
        # For fresh v from sample_phase_space this equals _madnis_cache["log_q_sample"].
        i1, *i_rest = self.idxs_in
        u_flat, det_inv_flat = self._flow_apply(self._flow_inv, v.reshape(-1, self._madnis_D))
        u = u_flat.view(v.shape)
        log_q = det_inv_flat.view(v.shape[:-1]).log()  # |du/dv| = 1/det_fwd
        for j, idx in enumerate(i_rest):
            y_base, ld_from_k = self.particles[idx].map_from_unit(u[..., 3 * j])
            log_q = log_q + self.particles[idx].get_log_prob(y_base) + ld_from_k
        return log_q  # angle & final dims are uniform-base -> contribute 0

    def get_Lambda(self, p, with_kappa=False):
        idxs = self.idxs_in + self.idxs_out
        n_in = len(self.idxs_in)

        ys = p[..., 1:].square().sum(dim=-1).clamp(min=self.tiny).sqrt()  # tiny: sqrt guard
        ys = ys.clamp(min=self.f_eval_floor).unbind(dim=-1)  # physical momentum floor for get_f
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
        kappa_Lambda = None
        if with_kappa:
            # f1 enters the loss linearly and the gain only via its blocking factor (1+sign1*f1), so
            # net is affine in f1 with kappa = -d(net)/df1 = loss/f1 - sign1*gain/(1+sign1*f1).
            # Folded WITHOUT leg-1's own factor (no division -> tail-safe).
            sign1 = self.particles[idxs[0]].sign
            Lambda_mns_ex1 = fold(f_in[1:] + blocked_out)  # loss without own f1
            Lambda_pls_ex1 = fold(f_out + blocked_in[1:])  # gain without own blocking (1+sign1*f1)
            kappa_Lambda = Lambda_mns_ex1 - sign1 * Lambda_pls_ex1
        return Lambda, Lambda_pls, Lambda_mns, kappa_Lambda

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
