"""Pretrain wiring shared by the marching experiments: the MadNIS flow pretrain at the march's
start state, and the pretrain-gate verdict with retry."""

import collections
import math
import time

import torch

from beans.logger import LOGGER
from experiments.base_experiment import BaseExperiment

_TINY = torch.finfo(torch.float64).tiny  # denominator floor for the module's scalar ratios


def _plateaued(history, patience, tol, window=25):
    """Moving-average plateau test on a noisy per-iteration curve: True once the `window`-wide mean
    has improved by less than `tol` (relative) over the last `patience` iterations."""
    if len(history) < patience + window:
        return False
    mean = lambda h: sum(h) / len(h)  # noqa: E731
    now, before = mean(history[-window:]), mean(history[-patience - window : -patience])
    return abs(before - now) <= tol * max(abs(before), _TINY)


@torch.no_grad()
def _madnis_collision_std(bath, stepper, ys, nsamples):
    """Mean per-outer-point MC std of the collision term at fixed y1 -- the flow's variance meter.
    get_collision_breakdown keeps this diagnostic draw out of the trainer's stash itself."""
    out = []
    for j, y in enumerate(ys):
        if not bath.process_list_by_particle.get(stepper.ips[j]):
            # no own-leg collision processes (e.g. neff's EM species): nothing to meter
            out.append(float("nan"))
            continue
        bd, _ = bath.get_collision_breakdown(y, nsamples, ip=stepper.ips[j])
        out.append(float(bd.net_std.mean()))
    return out


def madnis_pretrain(stepper, bath, cfg, *, logx0, condition0):
    """Train the MadNIS flow against the collision integrand at the march's START state, before the
    first step. No-op unless collision.madnis.pretrain.enabled.

    Each iteration reproduces one Picard iterate's sampling exactly (ODEStepper.run_step): prepare
    every particle at the pretrain batch, draw one outer y per species, evaluate the collision
    (which arms the per-process training stashes), then take one trainer step per process. Leaves
    the particles' parameters untouched -- only the flow moves -- and run_step re-prepares
    everything, so nothing about the march setup depends on the state this leaves behind."""
    mad = cfg.collision.madnis
    if not (mad.enabled and mad.pretrain.enabled):
        return None
    pre = mad.pretrain
    device = condition0.device
    particles = [*stepper.particles, *stepper._extra_particles]
    batchsize = int(pre.batchsize)
    condition_ref = condition0.expand(
        batchsize, -1
    )  # fixed reference batch: the std meters must be comparable

    def prepare(condition):
        for p in particles:
            p.set_logx(logx0)
            p.prepare(condition)

    # prepare BEFORE the first flow touch: the flow's condition width is read off the particles'
    # control points at build time (beans/madnis.py)
    prepare(condition_ref)
    trainers = bath.madnis.trainers(device)
    if not trainers:
        raise ValueError(
            "collision.madnis.pretrain.enabled=true needs a flow trainer: set "
            "collision.madnis.training.enabled=true, and check the bath actually builds collision "
            "processes"
        )
    saved_train_nsamples = [t.train_nsamples for t in trainers]
    if pre.train_nsamples is not None:
        for t in trainers:
            t.train_nsamples = int(pre.train_nsamples)

    ys_fixed = [stepper._draw_outer(p, 1).reshape(-1).detach() for p in stepper.particles]
    std_before = _madnis_collision_std(bath, stepper, ys_fixed, int(pre.nsamples))

    curves = collections.defaultdict(list)  # metric -> per-iteration mean over terms
    # the variance loss reports loss_pre == 1 identically (the c-resampled minibatch is a
    # zero-variance estimator of its own loss), so the plateau must watch the pool concentration
    plateau_key = "ess" if trainers[0].loss_name == "variance" else "loss_pre"
    history = collections.defaultdict(list)  # process -> plateau_key trajectory (plateau rule)
    t0 = time.time()
    used = 0
    try:
        for used in range(1, int(pre.iterations) + 1):
            # this iteration's control points: condition0 without a prior, a fresh draw with one
            # (the march resamples per step too, and the flow is conditioned on condition)
            prepare(stepper._condition(batchsize))
            for j, p in enumerate(stepper.particles):
                y = stepper._draw_outer(p, 1).reshape(-1).detach()
                bath.get_collision_step_term(y, int(pre.nsamples), ip=stepper.ips[j])
            diags = bath.madnis.training_step()
            live = [d for d in diags.values() if d is not None]
            if not live:
                continue
            for key in ("loss_pre", "ess"):
                vals = [d[key] for d in live if d.get(key) is not None]
                curves[key].append(sum(vals) / len(vals) if vals else float("nan"))
            for name, d in diags.items():
                if d is not None:
                    history[name].append(d[plateau_key])
            if used % 25 == 0:
                LOGGER.info(
                    f"  madnis pretrain it {used}/{pre.iterations}: "
                    f"loss_pre={curves['loss_pre'][-1]:.4g} ess={curves['ess'][-1]:.3f} "
                    f"({time.time() - t0:.0f}s)"
                )
            if history and all(
                _plateaued(h, int(pre.plateau_patience), float(pre.plateau_tol))
                for h in history.values()
            ):
                LOGGER.info(f"  madnis pretrain plateaued after {used} iterations")
                break
    finally:
        for t, n in zip(trainers, saved_train_nsamples, strict=True):
            t.train_nsamples = n

    prepare(condition_ref)
    std_after = _madnis_collision_std(bath, stepper, ys_fixed, int(pre.nsamples))
    ratios = [a / b if b > 0 else float("nan") for a, b in zip(std_after, std_before, strict=True)]
    # a noise-free species (std at the eps floor) reads nan; it carries no variance to gate on
    finite = [r for r in ratios if math.isfinite(r)]
    worst = max(finite) if finite else 0.0
    for name, h in history.items():
        LOGGER.info(f"  madnis pretrain {name}: {plateau_key} {h[0]:.4g} -> {h[-1]:.4g}")
    LOGGER.info(
        f"MadNIS pretrain: {used} iterations, std_ratio={[f'{r:.3f}' for r in ratios]}, "
        f"{time.time() - t0:.0f}s"
    )
    if not (worst <= float(pre.warn_ratio)):
        # "pre-pretrain", not "identity": on a warm start std_before uses the LOADED flow
        LOGGER.warning(
            f"MadNIS pretrain left the collision std at {worst:.3f}x its pre-pretrain value "
            f"(warn_ratio={pre.warn_ratio}) -- the flow is not paying for itself here"
        )
    for key, vals in curves.items():  # own-axis curves -> aux/ in the run's telemetry.npz
        stepper.tel.set_aux(f"madnis_pretrain_{key}", vals)
    stepper.tel.set_aux("madnis_pretrain_std_ratio", ratios)
    stepper.tel.set_aux("madnis_pretrain_wall", [time.time() - t0])  # cost meter, scriptable
    return dict(iterations=used, std_ratio=ratios, curves=dict(curves))


def reinit_pretrain_particles(exp, attempt):
    """Redraw exp.particles' generator_params for pretrain-gate retry `attempt` (>=1), the bad-seed
    rescue behind pretrain.reinit_on_retry. Deterministic sub-seed per (rank, attempt, particle
    index); in-place, so the natgrad optimizer's captured Parameter identity survives. Particles
    without a reinit-able generator (MLP heads, EquilibriumParticle/EMParticle) are skipped.

    Rank-independent by design: train() broadcasts the master's parameters to every worker, so a
    per-rank sub-seed would be redrawn and thrown away."""
    base_seed = exp.cfg.seed if exp.cfg.seed is not None else 0
    for ip, particle in enumerate(exp.particles):
        sub_seed = int(base_seed) + 10_000 * attempt + 97 * ip
        try:
            particle.reinit_generator_params(sub_seed)
        except NotImplementedError:
            continue
        LOGGER.info(
            f"  reinit particle[{ip}] weights (sub_seed={sub_seed}) before gate retry {attempt}"
        )


def enforce_pretrain_gate(exp, evaluate, retrain=None, *, fail_hint):
    """Shared pretrain-gate verdict with retry (phi4 / phi4_n / best / neff). `evaluate` recomputes
    the gate residual and returns (rel, desc); on FAIL, re-enters the equilibrium fit (same
    params/optimizer, fresh early-stopping window) up to pretrain.gate_retries times.

    `retrain` defaults to None: re-run BaseExperiment.train(exp), first reinitializing the particles
    (reinit_pretrain_particles) when pretrain.reinit_on_retry is set. Pass an explicit closure only
    for extra pre-retrain setup. `evaluate` must be deterministic across ranks (same retry count) in
    distributed mode."""
    pre = exp.cfg.pretrain
    tol = float(pre.gate_tol)
    retries = int(pre.gate_retries)
    for attempt in range(retries + 1):
        rel, desc = evaluate()
        passed = rel < tol
        exp.pretrain_gate_rel = rel
        exp.pretrain_gate_passed = passed
        msg = f"{desc} -> {'PASS' if passed else 'FAIL'}"
        if passed:
            LOGGER.info(msg)
            return
        if attempt < retries:
            LOGGER.warning(
                f"{msg} -- re-entering the equilibrium fit "
                f"(gate retry {attempt + 1}/{retries}, fresh early-stopping window and lr schedule)"
            )
            # fresh lr schedule too: the first attempt has already annealed it to its floor
            exp._init_scheduler(reset=True)
            if retrain is not None:
                retrain()
            else:
                if pre.reinit_on_retry:
                    reinit_pretrain_particles(exp, attempt + 1)
                BaseExperiment.train(exp)
        elif pre.gate_strict:
            raise RuntimeError(
                f"{msg} -- {fail_hint} (set pretrain.gate_strict=false to march anyway)."
            )
        else:
            LOGGER.warning(f"{msg} -- marching anyway (pretrain.gate_strict=false)")
