import contextlib
import itertools
import math
from dataclasses import dataclass

import torch
from madspace import (
    Flow,
    TPropagatorMapping,
    default_context,
    default_cuda_context,
    set_thread_count,
)
from madspace.torch import FunctionModule

from beans.distributed import all_reduce_sum_, get_world_size
from beans.kinematics import (
    get_mass,
    sample_spherical_angles,
    spherical_to_cartesian,
    trafo_to_z_axis,
)
from beans.logger import LOGGER
from beans.natgrad import FlowTrainer
from beans.natgrad.flow_condition import FlowCondition, automatic_names
from beans.natgrad.flow_trainer import ArmedStash, TrainStash
from beans.particle import tilt_weight

# unique per-flow prefix (two Flows sharing a prefix in one Context is a ValueError)
_madnis_flow_counter = itertools.count()

# t-propagator invariant sampling exponent; one value for every process in the repo
_INVARIANT_POWER = 0.7

# target floor per process, whatever its sigma share says: enough for a usable madnis training pool.
# A budget too small for it falls back to an even share, and never below the 2 samples the MC
# variance (correction=1) needs -- rounding the total up if it has to.
_MIN_PROC_SAMPLES = 8


def _largest_remainder(shares, total):
    """Integerize `shares` (summing to 1) into counts summing exactly to `total`.

    Deterministic, unlike stratified.systematic_counts: that draws a uniform, which would jitter the
    split on every step and consume from the global RNG stream inside the solve path."""
    exact = [s * total for s in shares]
    counts = [int(e) for e in exact]
    order = sorted(range(len(exact)), key=lambda i: counts[i] - exact[i])
    for i in order[: total - sum(counts)]:
        counts[i] += 1
    return counts


def _madnis_context(device: torch.device):
    if device.type == "cuda":
        return default_cuda_context()
    # madspace 0.1.2's multi-threaded CPU backward drops gradient contributions at fan-out locals
    # (fixed upstream, unreleased): the flow loss trains on ~130%-wrong gradients at D>=3 unless the
    # runtime is serial. Drop this once a fixed release is installed.
    set_thread_count(1)
    return default_context()


def _madnis_param_key(name):
    # drop the build-order-dependent "flowN_:" prefix so saved flow params reload under any index
    return name.split(":", 1)[1]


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
    def __init__(
        self,
        particles,
        mP,
        mass0,
        madnis=None,
        allocation=None,
    ):
        self.particles = particles
        self.mP = mP
        self.mass0 = mass0
        # derived classes fill these; declared here so every Bath has them
        self.process_list = []
        self.process_list_by_particle = {}

        # how a species' TOTAL inner-MC budget is split across its processes (see _allocation_counts)
        self.alloc_cfg = allocation
        if allocation is not None:
            if allocation.mode not in ("variance", "uniform"):
                raise ValueError(
                    f"collision.allocation.mode must be variance|uniform, got {allocation.mode!r}"
                )
            if not 0.0 <= allocation.floor <= 1.0:
                raise ValueError(
                    f"collision.allocation.floor is a share, expected in [0, 1], got "
                    f"{allocation.floor!r}"
                )
        self._alloc_var = {}  # ip -> committed per-sample variance EMA, one per process
        self._alloc_pending = {}  # ip -> (P,) device tensor, the latest solve-path measurement
        self._alloc_counts = {}  # ip -> the counts last drawn (telemetry only)

        # optional MadNIS importance-sampling flow; off unless enabled
        self.madnis_cfg = madnis if (madnis and madnis.enabled) else None
        self._madnis_state = {}  # warm-start flow params, applied at lazy build time
        if self.madnis_cfg is not None:
            loss = self.madnis_cfg.loss
            if loss not in ("variance", "kl"):
                raise ValueError(f"collision.madnis.loss must be variance|kl, got {loss!r}")
            if get_world_size() != 1:
                raise ValueError(
                    "MadNIS flow needs synced params across ranks (not yet); run single-process"
                )

        self.tiny = self.particles[0].tiny
        self.eps = self.particles[0].eps

    def reset(self):
        for proc in self.process_list:
            proc.reset()

    def prepare(self, condition):
        for particle in self.particles:
            particle.prepare(condition)

            # populate the cheap moments here, once, since every process below reads them
            particle.get_number_density()
            particle.get_energy_density()

    def get_hubble(self):
        condition = self.particles[0].condition
        x = math.exp(self.particles[0].logx) * condition.new_ones(condition.shape[0]).view(-1, 1, 1)
        mP = (self.mP * x / self.mass0).clamp(min=self.tiny)
        grav = 1 / mP**2
        rho_total = 0.0
        for particle in self.particles:
            # a signed off-diagonal of a coupled matrix state carries no energy of its own -- the
            # bath's rho is the TRACE, so it opts out via in_energy_budget
            if not particle.in_energy_budget:
                continue
            rho_total += particle.get_energy_density().view(-1, 1, 1)
        hubble = (8 * math.pi / 3 * grav * rho_total).clamp(min=self.tiny).sqrt()
        return hubble

    def _split_nsamples(self, nsamples):
        # data-parallel inner-MC split: each rank draws ceil(nsamples/world_size) inner samples
        return -(-nsamples // get_world_size())

    def _allocation_counts(self, ip, nsamples, uniform=False):
        """Split `nsamples` -- the TOTAL inner-MC budget for one outer point of species `ip` --
        across that species' processes. Optimal at N_i ~ sigma_i (MadNIS Reloaded eq. 25).

        A pure function of the COMMITTED sigma EMA, which is what freezes the split inside a step:
        every Picard iterate and every retry of a step draws the same counts, so the exit criteria
        and the retry classification see a stationary estimator and N_i never depends on the draw it
        is deciding for. `uniform=True` forces the even split (diagnostics, where every process must
        come back at comparable precision).

        The counts sum to `nsamples`, except when it is too small to leave every process the 2
        samples a variance needs -- then they are rounded up and the draw overspends slightly."""
        procs = self.process_list_by_particle[ip]
        if len(procs) <= 1:  # nothing to allocate; the single process takes the whole budget
            return [nsamples] * len(procs)
        var = self._alloc_var.get(ip)
        if uniform or self.alloc_cfg is None or self.alloc_cfg.mode == "uniform" or var is None:
            shares = [1.0 / len(procs)] * len(procs)
        else:
            # ~ sigma, NOT ~ variance; `floor` keeps every process alive and sampling (its own sigma
            # estimate has to keep updating even while it is cheap)
            sigma = [math.sqrt(max(v, 0.0)) for v in var]
            total = sum(sigma)
            r = self.alloc_cfg.floor
            shares = (
                [r / len(procs) + (1.0 - r) * s / total for s in sigma]
                if total > 0
                else [1.0 / len(procs)] * len(procs)
            )
        counts = _largest_remainder(shares, nsamples)
        floor_n = max(2, min(_MIN_PROC_SAMPLES, nsamples // len(procs)))
        for i, n in enumerate(counts):
            deficit = floor_n - n
            if deficit <= 0:
                continue
            # pay the top-up out of the largest processes in turn, none of them past the floor
            # itself. If that runs out, the budget simply cannot seat everyone: ROUND UP rather than
            # refuse, so the variance stays defined and a small smoke run still runs.
            counts[i] = floor_n
            while deficit > 0:
                j = max(range(len(counts)), key=counts.__getitem__)
                take = min(deficit, counts[j] - floor_n)
                if take <= 0:
                    break
                counts[j] -= take
                deficit -= take
        return counts

    @torch.no_grad()
    def _observe_allocation(self, ip, per_process, counts, accumulate, y1, weight):
        """Stash this draw's per-process per-SAMPLE variance for the next commit to fold in.

        Weighted like `sigma_rel` (beans/ode/stepper.py): the deliverable is the 1/q-weighted sum
        over outer rows, whose variance is sum_rows (w*sem)^2. Multiplying by the count undoes the
        1/N in the standard error, leaving what one more sample of that process actually buys.
        Stays on device -- the host fetch happens once per committed step, in commit_allocation."""
        self._alloc_counts[ip] = counts
        if self.alloc_cfg is None or self.alloc_cfg.mode == "uniform" or len(counts) <= 1:
            return
        q = self.particles[ip].outer_log_prob(y1.reshape(-1)).reshape(-1).exp()
        w = weight / q.clamp(min=self.tiny)
        # sem^2 = v_i / (n_i * accumulate), pooled over ranks -- n_i is already the GLOBAL count, so
        # world_size does not enter again. The result is a per-SAMPLE variance, hence independent of
        # the counts this draw happened to use: that is what lets the EMA survive a changing split.
        self._alloc_pending[ip] = torch.stack(
            [
                (w * reduced[0][1]).square().sum() * (n_i * accumulate)
                for reduced, n_i in zip(per_process, counts, strict=True)
            ]
        )

    @torch.no_grad()
    def commit_allocation(self):
        """Fold the last COMMITTED step's per-process variances into the EMA the split reads.

        Called once per committed step (experiments/utils.py); a rolled-back attempt simply leaves
        its measurement to be overwritten by the next draw. This is the only host fetch of the
        allocation state, so the solve path never syncs for it."""
        if not self._alloc_pending:
            return
        a = 1.0 - 0.5 ** (1.0 / max(float(self.alloc_cfg.halflife), 1e-6))
        for ip, pending in self._alloc_pending.items():
            # a non-finite measurement (a blown-up step) must not poison the EMA: it would crash the
            # NEXT step's integerization, far from where the trouble actually is. Keep the old value.
            new = [v if math.isfinite(v) else None for v in pending.tolist()]
            old = self._alloc_var.get(ip)
            if old is None:
                self._alloc_var[ip] = [0.0 if v is None else v for v in new]
            else:
                self._alloc_var[ip] = [
                    o if n is None else o + a * (n - o) for o, n in zip(old, new, strict=True)
                ]
        self._alloc_pending = {}

    def _keys_by_process(self):
        return dict(zip(self.process_list, self.process_keys(), strict=True))

    def allocation_state_dict(self):
        """Committed per-process sigma EMA keyed by `process_keys`, so a warm start resumes the
        split instead of re-learning it from a uniform first step."""
        keys = self._keys_by_process()
        return {
            keys[proc]: v
            for ip, var in self._alloc_var.items()
            for proc, v in zip(self.process_list_by_particle[ip], var, strict=True)
        }

    def load_allocation_state(self, state):
        """Restore an allocation_state_dict. A species whose process set drifted since the save
        keeps no partial state -- it restarts from the uniform split."""
        state = dict(state or {})
        if not state:
            return
        keys = self._keys_by_process()
        matched = set()
        for ip, procs in self.process_list_by_particle.items():
            var = [state.get(keys[proc]) for proc in procs]
            if len(procs) > 1 and all(v is not None for v in var):
                self._alloc_var[ip] = var
                matched.update(keys[proc] for proc in procs)
        unused = sorted(set(state) - matched)
        if unused:
            LOGGER.warning(
                f"collision allocation state for {unused} matched no process (config drift since "
                "the save?) -- those species restart from the uniform split"
            )

    def allocation_report(self):
        """{process key: (inner-MC count, per-sample sigma)} of the last solve draw, for the step
        telemetry. The sigma carries the deliverable's own units (rows weighted by tilt/q, as in
        `sigma_rel`), so read it across processes, not as an absolute."""
        ips = [ip for ip, counts in self._alloc_counts.items() if len(counts) > 1]
        if not ips:  # single-process species allocate nothing; no curve worth a column
            return {}
        keys = self._keys_by_process()
        report = {}
        for ip in ips:
            var = self._alloc_var.get(ip)
            for i, proc in enumerate(self.process_list_by_particle[ip]):
                sigma = None if var is None else math.sqrt(max(var[i], 0.0))
                report[keys[proc]] = (self._alloc_counts[ip][i], sigma)
        return report

    def _reduce_mc(self, delta):
        """Per-outer-sample inner-MC mean and standard error of `delta` (Ns, n_local), combined
        across ranks. Single-rank keeps torch's own two-pass variance; multi-rank hands the local
        (mean, M2, count) summary to the shared reducer."""
        if get_world_size() == 1:
            n = delta.shape[-1]
            var = delta.var(dim=-1, correction=1)
            std = (var.clamp(min=self.tiny) / n).sqrt().clamp(min=self.eps)
            return delta.mean(dim=-1), std
        return self._reduce_mc_stats(*self._chunk_stats(delta))

    def _reduce_kappa(self, kappa_local):
        """Cross-rank mean of a rank-local kappa mean. Every rank draws a different inner-MC subset
        (see _split_nsamples) and all ranks hold the same local count, so a plain sum/world_size is
        the pooled mean. Only the mean is reduced: kappa's variance never leaves this call."""
        if get_world_size() == 1:
            return kappa_local
        return all_reduce_sum_(kappa_local.clone()) / get_world_size()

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
        """Per-outer-sample mean and standard error from an already-combined local (mean, M2, count)
        summary -- lets a caller fold arbitrarily many chunks via `_combine_stats` at O(1) memory
        instead of concatenating every chunk before reducing once.

        Multi-rank uses the same Chan et al. combination as `_combine_stats`, in two collectives: the
        global mean first, then Sum_r (M2_r + n_r*(mean_r - mean)^2). The one-pass (S2 - S1^2/n) form
        cancels catastrophically on this estimator (large mean, small spread) and can go negative."""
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
        MixingNuSelf and MixingNuPair on the same indices), which would cross-load flow parameters
        and merge diagnostics. Qualifying by class separates those; a still-duplicate key falls back
        to its position, so construction order is only load-bearing for true duplicates."""
        keys, seen = [], set()
        for i, p in enumerate(self.process_list):
            k = f"{type(p).__name__}:{p!r}"
            if k in seen:
                k = f"{k}#{i}"
            seen.add(k)
            keys.append(k)
        return keys

    def _ensure_madnis(self, device):
        # build each flow once (two Flows may not share a Context prefix). No-op when madnis is off.
        if self.madnis_cfg is None:
            return
        for i, (key, proc) in enumerate(zip(self.process_keys(), self.process_list, strict=True)):
            proc._init_madnis(
                device, self.madnis_cfg, state=self._madnis_state.get(key), seed_index=i
            )
        if self._madnis_state and all(p._flow_fwd is not None for p in self.process_list):
            # every flow is built: state keys no process consumed mean the process set / bath
            # layout drifted since the save -- those flows silently started FRESH, so say so
            unused = sorted(set(self._madnis_state) - set(self.process_keys()))
            if unused:
                LOGGER.warning(
                    f"madnis warm-start state for {unused} matched no process (config drift since "
                    "the save?) -- the unmatched flows started fresh"
                )
            self._madnis_state = {}  # applied (or reported); never re-checked

    def madnis_trainers(self, device):
        """Active FlowTrainers, building the flows if this is the first touch. The pretrain phase
        needs them BEFORE its first collision call (train_fraction override)."""
        self._ensure_madnis(device)
        if self.madnis_cfg is None:
            return []
        return [p._flow_trainer for p in self.process_list if p._flow_trainer is not None]

    def madnis_state_dict(self):
        """Flow parameters per process, for _save_state. `_flow_inv` shares storage with `_flow_fwd`,
        so one copy serves both. Keyed by `process_keys`. The per-flow `flowN_:` prefix is stripped:
        N is a per-bath build index, so it need not match on reload."""
        return {
            key: {
                _madnis_param_key(k): v.detach().clone()
                for k, v in p._flow_fwd.global_params.items()
            }
            for key, p in zip(self.process_keys(), self.process_list, strict=True)
            if p._flow_fwd is not None
        }

    def load_madnis_state(self, state):
        """Stash a madnis_state_dict for the lazy flow build to apply (warm start). Applied in
        _init_madnis, which then skips the seeded reinit."""
        self._madnis_state = dict(state or {})

    def madnis_training_step(self, during_march=False):
        """One online update per CollisionTerm with an active flow trainer, consuming the stash left
        by its last collision_contribution call. Needs grad, so not @no_grad.
        `during_march` marks the stepper's in-march call: terms with training.march_updates=false
        drop their stash there (flow frozen after pretrain, sampling only)."""
        diagnostics = {}
        for key, proc in zip(self.process_keys(), self.process_list, strict=True):
            if proc._flow_trainer is not None and proc._train_stash is not None:
                if isinstance(proc._train_stash, ArmedStash):
                    raise RuntimeError(
                        f"{key}: collision_contribution left an armed stash -- its override must "
                        "call _finish_train_stash(integrand) before returning"
                    )
                if during_march and not proc._madnis_march_updates:
                    proc._train_stash = None
                    continue
                diagnostics[key] = proc._flow_trainer.step(proc._train_stash)
                proc._train_stash = None
        return diagnostics

    @torch.no_grad()
    def set_committed_step_term(self, ip, y, step_term):
        """The scheme's COMMITTED end-of-step term s_eff for particle `ip`, at the outer y the live
        term was drawn at. Baths coupling species through a flux integrate this. Default: no-op."""

    @contextlib.contextmanager
    def diagnostic_eval(self):
        """Marks collision evaluations made for telemetry only, off the solve path (e.g. a shadow
        redraw). Any per-iterate state a derived bath caches inside get_collision_step_term must not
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
        (With one process this is exactly the old single-reduce result, bit for bit.)

        `scale`/`kappa_scale` divide a raw integrand grid by the step term's own 2*E1*H; they are
        callables so each caller keeps its own operation order. `accumulate` (>=1) pools that many
        independent chunks per process via Chan et al., at one chunk's peak memory.

        Returns (totals, per_process, kappa, counts): totals[k] and per_process[i][k] are
        (mean, standard error) over `keys`; kappa is the summed per-process mean."""
        procs = self.process_list_by_particle[ip]
        counts = self._allocation_counts(ip, nsamples, uniform=uniform)
        kappa_scale = scale if kappa_scale is None else kappa_scale
        per_reduced = [None] * len(procs)
        per_stats = [None] * len(procs)
        kappa_chunks = []
        for _ in range(accumulate):
            kappa_chunk = None
            for i, (proc, n_i) in enumerate(zip(procs, counts, strict=True)):
                proc.collision_contribution(
                    self._split_nsamples(n_i),
                    y1=y1,
                    breakdown=len(keys) > 1,
                    with_kappa=with_kappa,
                    for_training=for_training,
                )
                raw = [scale(proc.results[k]) for k in keys]
                if accumulate == 1:
                    per_reduced[i] = [self._reduce_mc(r) for r in raw]
                else:
                    new = tuple(self._chunk_stats(r) for r in raw)
                    per_stats[i] = (
                        new
                        if per_stats[i] is None
                        else tuple(
                            self._combine_stats(a, b)
                            for a, b in zip(per_stats[i], new, strict=True)
                        )
                    )
                if with_kappa:
                    k_i = kappa_scale(proc.results["integrand_kappa"]).mean(dim=-1)
                    kappa_chunk = k_i if kappa_chunk is None else kappa_chunk + k_i
            kappa_chunks.append(kappa_chunk)
        if accumulate > 1:
            per_reduced = [[self._reduce_mc_stats(*s) for s in stats] for stats in per_stats]

        def combine(k):  # independent draws: the means add and so do the variances
            means = [reduced[k][0] for reduced in per_reduced]
            sems = [reduced[k][1] for reduced in per_reduced]
            if len(sems) == 1:  # one process: hand back its own reduction, untouched
                return means[0], sems[0]
            return sum(means), torch.stack(sems).square().sum(dim=0).sqrt()

        totals = [combine(k) for k in range(len(keys))]
        kappa = None
        if with_kappa:
            pooled = kappa_chunks[0] if accumulate == 1 else torch.stack(kappa_chunks).mean(dim=0)
            kappa = self._reduce_kappa(pooled)
        return totals, per_reduced, kappa, counts

    @torch.no_grad()  # detached data; also keeps madspace off the autograd tape
    def get_collision_step_term(self, y1, nsamples, ip=0, accumulate=1, for_training=True):
        """Per-outer-sample step term y^2*(C/H) and its MC std, for particle `ip`.

        y1 (Ns,)/(Ns,1) is the fixed outer momentum; inner MC over nsamples, which is the TOTAL
        budget for this outer point -- `_allocation_counts` splits it across the species' processes.
        Requires particles prepared at batch B=Ns. Multi-GPU splits each process's share across
        ranks; y1 must match across ranks.

        `accumulate` (>=1) draws that many independent inner-MC chunks and pools them once,
        equivalent to a single nsamples*accumulate draw (std ~1/sqrt(accumulate)).

        `for_training=False` (diagnostic callers, e.g. the shadow redraw) must not arm the
        flow-trainer stash: madnis would otherwise train on an off-solution draw. It also keeps the
        draw out of the allocator, which must only ever see the solve path."""
        y1 = y1.reshape(-1, 1)  # (Ns, 1)
        self._ensure_madnis(y1.device)
        E1 = self.particles[ip].get_energy(y1)
        H = self.get_hubble().reshape(-1, 1)  # global per outer sample
        for proc in self.process_list_by_particle[ip]:
            # the step term divides by 2*E1*H below; the training row weight must carry the SAME
            # factor (deliverable weighting) -- hand it down so the two can never diverge
            proc._train_denom = 2 * E1 * H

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

        y2 = y1.squeeze(-1) ** 2
        # the tilt weight y^2*E1^(p-1) at the particle's own g_power, on the E this draw already
        # carries (AbstractParticle.g_weight would rebuild it; see beans/particle.py's header)
        weight = tilt_weight(y2, E1.reshape(-1).clamp(min=self.tiny), self.particles[ip].g_power)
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
        Same machinery + B=Ns requirement as get_collision_step_term, and `nsamples` is likewise the
        TOTAL budget -- but split EVENLY: a breakdown has to come back at comparable precision for
        every process, and this is the path the paper's collision benchmark runs through.
        `accumulate` (>=1) pools that many independent inner-MC chunks (gain/loss/net drawn jointly,
        so net=gain-loss exactly), equivalent to one nsamples*accumulate draw at fixed memory.

        `by_process` returns (total, {process_keys() name: CollisionBreakdown}) instead; total is
        the sum over processes either way."""
        y1 = y1.reshape(-1, 1)  # (Ns, 1)
        self._ensure_madnis(y1.device)
        E1 = self.particles[ip].get_energy(y1)
        H = self.get_hubble().reshape(-1, 1)
        denom = 2 * E1 * H
        procs = self.process_list_by_particle[ip]

        totals, reduced_per, _, _ = self._draw_species(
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
        per = {keys[proc]: to_breakdown(r) for proc, r in zip(procs, reduced_per, strict=True)}
        return total, per


@dataclass(frozen=True)
class _FlowLayout:
    """Which MadNIS flow column carries which integration variable.

    The observed leg is pinned to +z, so the integrand -- a function of |p| and invariants only --
    still has a residual U(1) about that axis. The FIRST free leg's azimuth is that gauge angle: it is
    drawn but never flowed, and the later legs' azimuths ride as differences against it. What is left
    is exactly the variables the integrand depends on: each free leg's momentum, its polar angle
    (= the relative angle to the observed leg) and its relative azimuth, then the final randoms.
    """

    y: tuple  # per free leg: column of its momentum
    costheta: tuple  # per free leg: column of its polar angle
    dphi: tuple  # per free leg: column of its relative azimuth; None for the gauge leg
    randoms: slice  # trailing final-state randoms
    dim: int

    @classmethod
    def build(cls, n_free, n_random):
        y, costheta, dphi, col = [], [], [], 0
        for j in range(n_free):
            y.append(col)
            costheta.append(col + 1)
            dphi.append(None if j == 0 else col + 2)
            col += 2 if j == 0 else 3
        return cls(
            tuple(y), tuple(costheta), tuple(dphi), slice(col, col + n_random), col + n_random
        )


_MADSPACE_MAX_ROWS = 131072  # per-call row cap: bounds the madspace pool's footprint per call


def _madspace_call(n_rows, device):
    """Row slices for one logical madspace call, carrying the ownership/sync discipline every
    madspace call site MUST follow (scan26 postmortem). madspace's outputs are views into its
    internal memory pool, and the NEXT madspace call resets/reuses that pool -- so the caller must
    queue a torch-side clone() of every output inside the loop body, before advancing. This
    generator then (a) host-syncs torch's current stream before the first chunk so the inputs
    exist, and (b) device-syncs after every chunk so the clones have materialized before the next
    call recycles the memory they read (torch's current-stream sync alone does not cover madspace's
    own streams). Returning un-cloned madspace tensors is how scan26 died: the consumers raced the
    following call's pool reuse (cudaErrorIllegalAddress at the next sync).

    The per-chunk sync guards a SECOND hazard its placement makes easy to miss: releasing the last
    python reference to a madspace output frees that storage host-side immediately, with no
    ordering against a clone torch has merely ENQUEUED. So it must stay BETWEEN the caller's
    clone() and the rebinding of the output names on the next iteration -- moving it, or eliding it
    because the loop usually has one chunk, is enough to bring the crash back."""
    on_cuda = device.type == "cuda"
    if on_cuda:
        torch.cuda.current_stream(device).synchronize()
    for lo in range(0, n_rows, _MADSPACE_MAX_ROWS):
        yield slice(lo, min(lo + _MADSPACE_MAX_ROWS, n_rows))
        if on_cuda:
            torch.cuda.synchronize(device)


def _lab_azimuths(phis):
    # phis[0] is the residual gauge rotation about the observed leg's +z axis; the others are drawn
    # RELATIVE to it. The shear (phi_0, dphi_k) -> (phi_0, phi_0 + dphi_k) preserves the measure on
    # the torus, so every lab azimuth stays uniform with density 1/(2 pi) -- the draw is unchanged in
    # law, only relabelled so the integrand's dependence sits in the flowed columns.
    return [phis[0], *(phis[0] + phi for phi in phis[1:])]


class CollisionTerm:
    def __init__(
        self,
        idxs_in,
        idxs_out,
        particles,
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
            integration_order=list(range(n_out - 1)), invariant_power=_INVARIANT_POWER
        )

        # MadNIS flow dims: 3 per free incoming leg (u_y, u_costheta, u_dphi) + (3*n_out-4) final
        # randoms, MINUS the one gauge azimuth (see _FlowLayout; the observed leg's own angles are
        # gauge too and were never in the flow). Flow built lazily in _init_madnis.
        self._flow_layout = _FlowLayout.build(len(idxs_in) - 1, 3 * n_out - 4)
        self._madnis_D = self._flow_layout.dim
        self._flow_fwd = None
        self._flow_inv = None
        self._flow_cond = None
        self._flow_trainer = None
        self._train_stash = None
        # (Ns,1) 2*E1*H handed down by the step term (see the arm site). Set on the first step-term
        # call and never cleared, so a later breakdown-only call reuses the last step's factor.
        self._train_denom = None

        self.results = None

    def reset(self):
        self.results = None

    def __repr__(self):
        string_in = "".join([str(idx) for idx in self.idxs_in])
        string_out = "".join([str(idx) for idx in self.idxs_out])
        return f"{string_in}<->{string_out}"

    def _init_madnis(self, device, cfg, state=None, seed_index=0):
        # build this term's flow once (idempotent); see Bath._ensure_madnis for the serial-init constraint.
        # `state` (warm start, from Bath.load_madnis_state) replaces the fresh parameters.
        # `seed_index` is this term's position in its bath: the RNG seed must be reproducible from
        # init_seed alone, so it cannot ride the process-global flow counter below (which only
        # exists to keep madspace prefixes unique within a Context).
        self._madnis_march_updates = bool(cfg.training.march_updates)
        if self._flow_fwd is not None:
            return
        ctx = _madnis_context(device)
        flow_index = next(_madnis_flow_counter)
        # conditioning is automatic (no config knob): y1 always, condition when the march has control
        # points -- see beans/natgrad/flow_condition.py
        self._flow_cond = FlowCondition(automatic_names(self), self)
        flow = Flow(
            input_dim=self._madnis_D,
            condition_dim=self._flow_cond.dim,
            prefix=f"flow{flow_index}_",
            bin_count=cfg.bin_count,
            subnet_hidden_dim=cfg.subnet_hidden_dim,
            subnet_layers=cfg.subnet_layers,
            invert_spline=False,  # the analytic RQS inverse: sampling runs the forward direction,
            # get_madnis_score the inverse one
        )
        flow.initialize_globals(ctx)
        self._flow_fwd = FunctionModule(flow.forward_function(), context=ctx)
        self._flow_inv = FunctionModule(flow.inverse_function(), context=ctx)
        # dedicated generator: training subsample draw stays off the global RNG stream. Seeded
        # HERE (not in the reinit below) so a warm-started flow gets the same stream as a fresh one.
        self._rng = torch.Generator(device=device)
        if cfg.training.init_seed is not None:
            self._rng.manual_seed(cfg.training.init_seed + seed_index)
        n_params = sum(p.numel() for p in self._flow_fwd.parameters())
        LOGGER.info(
            f"MadNIS flow for {self!r}: D={self._madnis_D}, cond={self._flow_cond!r}, "
            f"params={n_params}"
        )

        training_cfg = cfg.training
        if training_cfg.mode:
            self._flow_trainer = FlowTrainer(self, cfg.loss, training_cfg)

        if state is not None:
            # a loaded flow replaces BOTH the madspace init and the seeded reinit below
            gp = self._flow_fwd.global_params
            by_key = {_madnis_param_key(k): k for k in gp.keys()}
            if set(state) != set(by_key):
                raise ValueError(
                    f"madnis flow state for {self!r} does not match this flow's parameters "
                    f"(missing {sorted(set(by_key) - set(state))}, "
                    f"unexpected {sorted(set(state) - set(by_key))}) -- config changed, or the flow "
                    f"dimension did (the coupling-block count follows D={self._madnis_D})?"
                )
            with torch.no_grad():
                for key, tensor in state.items():
                    param = gp[by_key[key]]
                    if tuple(tensor.shape) != tuple(param.shape):
                        raise ValueError(
                            f"madnis flow state shape mismatch for {self!r}.{key}: "
                            f"{tuple(tensor.shape)} vs {tuple(param.shape)} -- a different "
                            f"condition set (now {self._flow_cond!r}) or phase-space "
                            f"parametrization (now D={self._madnis_D}) changes the subnet inputs"
                        )
                    param.copy_(tensor.to(param.device, param.dtype))
            LOGGER.info(f"Loaded MadNIS flow parameters for {self!r}")
            return

        if training_cfg.init_seed is not None:
            # seeded reinit of the (madspace-unseeded) hidden-layer weights for reproducibility;
            # zero-init output layers (std==0) keep identity-at-init. Draws from the freshly-seeded
            # _rng above.
            with torch.no_grad():
                for t in self._flow_fwd.global_params.values():
                    std = t.std(unbiased=False) if t.numel() > 1 else t.abs().max()
                    t.copy_(
                        torch.randn(t.shape, generator=self._rng, dtype=t.dtype, device=t.device)
                        * std
                    )

    def _flow_apply(self, fn, x, cond=None):
        # (M, D) [+ (M, K) condition] -> (y (M, D), det (M,)); see _madspace_call for why every
        # output is cloned inside the loop (mirrors _madspace_map)
        rows = []
        for sl in _madspace_call(x.shape[0], x.device):
            y, det = fn(x[sl]) if cond is None else fn(x[sl], cond[sl])
            rows.append((y.clone(), det.clone()))
        if len(rows) == 1:
            return rows[0]
        return torch.cat([y for y, _ in rows]), torch.cat([d for _, d in rows])

    def collision_contribution(
        self, nsamples, y1, breakdown=True, for_training=True, with_kappa=False
    ):
        # `nsamples` here is THIS process's rank-local count, not the Bath-level total: the caller
        # has already been through Bath._allocation_counts and _split_nsamples.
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

        if for_training:
            self._finish_train_stash(self.results["integrand"])

    def _finish_train_stash(self, integrand):
        """Rewrite sample_phase_space's ArmedStash as the TrainStash FlowTrainer.step consumes.

        IMPORTANCE-RESAMPLE the minibatch with p ~ c (c = the loss's own regression weight of each
        pool row) and hand the trainer uniform rows (hat_w = +-1). Identical loss in expectation to
        weighting a uniform subsample by c, but the deliverable weight's spread rides in the row
        selection instead of starving the batch -- and for the variance loss p ~ c is exactly
        zero-variance at arm time (the draw came from the current flow, so
        exp(log_q_bar - log_g) = 1). Every collision_contribution override must call this."""
        if not isinstance(self._train_stash, ArmedStash):
            return
        s = self._train_stash
        self._train_stash = None  # a degenerate draw (no c mass) leaves no stash to train on
        trainer = self._flow_trainer
        if trainer is None:  # armed without a trainer (contract tests): nothing to resample FOR
            return
        with torch.no_grad():
            weighted = (s.row_weight.reshape(-1, 1) * integrand.detach()).reshape(-1)
            ok = torch.isfinite(weighted) & torch.isfinite(s.log_q) & torch.isfinite(s.v).all(-1)
            weighted = torch.where(ok, weighted, torch.zeros_like(weighted))
            # scale-free: c only sets a LAW, and the row weight carries 1/H which can be huge
            weighted = weighted / weighted.abs().amax().clamp(min=self.tiny)
            c = weighted.square() if trainer.loss_name == "variance" else weighted.abs()
            total = float(c.sum())
            if not math.isfinite(total) or total <= 0.0:
                return
            pool_ess = total**2 / (float(c.square().sum()) * c.numel())
            n_train = trainer.train_size(c.numel())
            # with replacement: duplicates are the faithful representation of a concentrated c
            idx = torch.multinomial(c, n_train, replacement=True, generator=self._rng)
            hat_w = weighted[idx].sign()  # c[idx] > 0 guarantees +-1
            # row = the OUTER sample each training row came from: its condition, and (in a
            # condition-conditional march) the control point its i_rest particles must be prepared at
            self._train_stash = TrainStash(
                s.v[idx],
                s.log_q[idx],
                None if s.cond is None else s.cond[idx],
                idx // s.base_shape[1],
                hat_w,
                pool_ess,
                idx,
            )

    def sample_phase_space(self, nsamples, y1, for_training=True):
        # y1 is the outer momentum (B, 1) broadcast over inner N; p_lab is (B, N, n_in+n_out, 4).
        # i1 is the observed leg; the remaining incoming legs are free samples (unconstrained) --
        # only the outgoing side is a phase-space-constrained (n_out-body, madspace) mapping.
        i1, *i_rest = self.idxs_in
        idxs_out = self.idxs_out
        n_out = len(idxs_out)
        n_random = 3 * n_out - 4

        # draw all random variables: free-leg momenta, free-leg angles, final randoms. The observed
        # leg needs NO angles: it is pinned to +z below, which is legal because the integrand is
        # rotation-invariant (|p| and invariants only) and leg i1 carries no angular density. The
        # payoff is that each free leg's polar angle then IS its relative angle to the observed leg --
        # the variable the integrand actually depends on, and one the flow can now learn.
        ys_rest, log_prob_rest = [], []
        for idx in i_rest:
            y_k, log_prob_k = self.particles[idx].sample_partner(nsamples=nsamples)
            ys_rest.append(y_k)
            log_prob_rest.append(log_prob_k)

        angles_rest = [sample_spherical_angles(y_k.shape, y_k.device, y_k.dtype) for y_k in ys_rest]
        base_shape = ys_rest[0].shape  # (Ns, N); len(idxs_in)>=2 guarantees >=1 free leg
        randoms = torch.rand((*base_shape, n_random), device=y1.device, dtype=y1.dtype)

        # optional MadNIS flow: map the draws to the unit cube (_FlowLayout: per free leg
        # [u_y, u_costheta, u_dphi] minus the gauge azimuth, then the final randoms), push jointly
        # through the flow, and map back. The importance weight gains exp(ld_to+ld_from) per leg and
        # det_flow overall; an identity flow is the plain path.
        lay = self._flow_layout
        flow_factor_rest = det_flow = None
        if self._flow_fwd is not None:
            u_cols, ld_to_rest = [], []
            for j, (idx, y_k, (phi_k, theta_k, _)) in enumerate(
                zip(i_rest, ys_rest, angles_rest, strict=True)
            ):
                u_yk, ld_to_k = self.particles[idx].map_to_unit(y_k)
                ld_to_rest.append(ld_to_k)
                u_cols += [u_yk, (theta_k.cos() + 1) / 2]
                if lay.dphi[j] is not None:  # leg 0's azimuth is the gauge angle: never flowed
                    u_cols.append(phi_k / (2 * math.pi))
            u = torch.cat([torch.stack(u_cols, dim=-1), randoms], dim=-1)  # (Ns, N, D)
            # per-outer-row condition, repeated over the inner-MC axis (the flow sees one condition
            # per row of the (Ns*N, D) grid)
            cond = self._flow_cond.columns(self, y1)
            cond_grid = (
                None
                if cond is None
                else cond.unsqueeze(1)
                .expand(*base_shape, cond.shape[-1])
                .reshape(-1, self._flow_cond.dim)
            )
            v_flat, det_flow_flat = self._flow_apply(
                self._flow_fwd, u.reshape(-1, self._madnis_D), cond_grid
            )
            v = v_flat.view(u.shape)
            det_flow = det_flow_flat.view(base_shape)
            # mirror det_out's masking: a non-finite or underflowed flow det zeroes the row's
            # weight instead of poisoning the inner-MC mean (the row's inf log q is dropped by
            # FlowTrainer.step's row guard)
            det_flow = torch.where(
                torch.isfinite(det_flow) & (det_flow > self.tiny),
                det_flow,
                torch.zeros_like(det_flow),
            )

            ys_rest, angles_flowed, flow_factor_rest = [], [], []
            for j, idx in enumerate(i_rest):
                y_kp, ld_from_k = self.particles[idx].map_from_unit(v[..., lay.y[j]])
                theta_k = torch.arccos((2 * v[..., lay.costheta[j]] - 1).clamp(-1.0, 1.0))
                # the gauge azimuth bypasses the flow, so it keeps its drawn value
                phi_k = (
                    angles_rest[j][0] if lay.dphi[j] is None else 2 * math.pi * v[..., lay.dphi[j]]
                )
                ys_rest.append(y_kp)
                # angle prob stays the uniform BASE density; the flow's own volume change is det_flow
                angles_flowed.append((phi_k, theta_k, 1 / (4 * math.pi)))
                flow_factor_rest.append((ld_to_rest[j] + ld_from_k).exp())
            angles_rest = angles_flowed
            randoms = v[..., lay.randoms]

            if self._flow_trainer is not None and for_training:
                # log q(v): base cube density (log_prob - ld_to per y-dim; uniform elsewhere) minus log det_flow
                log_q_sample = -det_flow.log()
                for log_prob_k, ld_to_k in zip(log_prob_rest, ld_to_rest, strict=True):
                    log_q_sample = log_q_sample + (log_prob_k - ld_to_k)
                # the DELIVERABLE weight of each outer row: w(y1)/(q(y1)*2*E1*H), exactly the factor
                # the march's estimator and paper sigma_bar put on this row's inner samples
                # (spec/sigma_rel = sum(std/q)/sum(|s|/q)). _train_denom hands down the step term's
                # own 2*E1*H; unset (direct collision_contribution callers, no C/H context) the
                # weight is w/q alone. Training with it makes the flow spend its capacity where the
                # answer is made; without it every outer row counted the same.
                p_obs = self.particles[i1]
                y1_flat = y1.reshape(-1)
                with torch.no_grad():  # an importance weight is DATA, never differentiated
                    q_outer = p_obs.outer_log_prob(y1_flat).exp().clamp(min=self.tiny)
                    row_weight = p_obs.g_weight(y1_flat) / q_outer
                    if self._train_denom is not None:
                        row_weight = row_weight / self._train_denom.reshape(-1)
                # the minibatch is RESAMPLED by the integrand-weighted law in _finish_train_stash
                # (the only place the integrand is known): stash the whole flattened draw
                self._train_stash = ArmedStash(
                    v.reshape(-1, self._madnis_D).detach(),
                    log_q_sample.reshape(-1).detach(),
                    cond_grid,
                    base_shape,
                    row_weight,
                )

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
    def i_rest_prepared(self, row):
        """Temporarily re-prepare each i_rest particle so its state broadcasts against a flat
        (n_train, D) training subsample, which mixes outer rows. `row` is the outer row each
        subsample row came from: with no control points every row shares one state, so narrowing to
        size 1 broadcasts (the cheap path); a condition-conditional march has one state PER row and
        gathers them. `row=None` leaves the state alone (callers whose v already matches the
        prepared batch). Restores on exit; not re-entrant."""
        if row is None:
            yield
            return
        idxs = sorted(set(self.idxs_in[1:]))
        saved = [(i, self.particles[i].condition) for i in idxs]
        # the prepared state is DATA for the score (never differentiated); keeping it off the tape
        # also keeps a grad-enabled caller from writing .grad into the distribution function
        with torch.no_grad():
            for i, condition in saved:
                self.particles[i].prepare(
                    condition[:1] if condition.shape[-1] == 0 else condition[row]
                )
        try:
            yield
        finally:
            with torch.no_grad():
                for i, condition in saved:
                    self.particles[i].prepare(condition)

    # --- public flow surface (beans/natgrad/flow_trainer.py is the only consumer) ---------------

    def flow_params(self):
        """The flow's global parameters as a name -> Parameter dict (writable in place)."""
        return self._flow_inv.global_params

    def flow_parameters(self):
        """The flow's parameters as an iterable, for a torch optimizer."""
        return self._flow_inv.parameters()

    def get_madnis_score(self, v, cond=None, row=None):
        # log q(v) under the current flow + current particle proposals, for the MadNIS loss
        # (arXiv:2212.06172). v: (Ns, N, D) post-flow unit-cube points (particles prepared at Ns),
        # cond: the matching (Ns, N, K) condition rows (see beans/natgrad/flow_condition.py).
        # For fresh v from sample_phase_space this equals the stashed log_q_sub (the score identity).
        # `row` re-prepares the i_rest particles to match v's flat rows (see i_rest_prepared).
        # Differentiable w.r.t. the flow parameters (Adam trains through this call).
        u_flat, det_flat = self._flow_apply(
            self._flow_inv,
            v.reshape(-1, self._madnis_D),
            None if cond is None else cond.reshape(-1, self._flow_cond.dim),
        )
        u = u_flat.view(v.shape)
        log_q = det_flat.log().view(v.shape[:-1])  # |du/dv| = 1/det_fwd
        _i1, *i_rest = self.idxs_in
        with self.i_rest_prepared(row):  # angle and final dims are uniform-base and contribute 0
            for j, idx in enumerate(i_rest):
                # _FlowLayout, not a stride: the gauge azimuth is absent from the flow's columns
                y_base, ld_from_k = self.particles[idx].map_from_unit(
                    u[..., self._flow_layout.y[j]]
                )
                log_q = log_q + self.particles[idx].partner_log_prob(y_base) + ld_from_k
        return log_q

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
        # see _madspace_call for why every output is cloned inside the loop (mirrors _flow_apply)
        chunks = []
        for sl in _madspace_call(inputs[0].shape[0], device):
            p_list_c, det_c = self.mapping.map_forward([x[sl] for x in inputs])
            chunks.append(([p.clone() for p in p_list_c], det_c.clone()))
        if len(chunks) == 1:
            p_list, det_madspace = chunks[0]
        else:
            p_list = [torch.cat(legs) for legs in zip(*(c[0] for c in chunks), strict=True)]
            det_madspace = torch.cat([c[1] for c in chunks])
        p = torch.stack(p_list, dim=-2)

        # extreme e_cm yields unphysical nonzero values; zero them
        det = torch.where(
            torch.isfinite(det_madspace), det_madspace, torch.zeros_like(det_madspace)
        )
        return p, det
