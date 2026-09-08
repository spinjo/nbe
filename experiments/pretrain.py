"""Pretrain wiring for the marching experiments: the MadNIS flow pretrain at the march's start
state, and the pretrain-gate verdict with retry."""

import time

import torch

from beans.logger import LOGGER
from experiments.base_experiment import BaseExperiment


def _plateaued(history, patience, tol, window=25):
    """True once the window-wide mean of a noisy per-iteration curve has improved by less than tol
    (relative) over the last patience iterations."""
    if len(history) < patience + window:
        return False
    mean = lambda h: sum(h) / len(h)  # noqa: E731
    now, before = mean(history[-window:]), mean(history[-patience - window : -patience])
    return abs(before - now) <= tol * abs(before)


@torch.no_grad()
def _madnis_collision_std(bath, stepper, ys, nsamples):
    """Mean per-outer-point MC std of the collision term at fixed y1, the flow's variance meter.
    get_collision_breakdown keeps this diagnostic draw out of the trainer's stash."""
    out = []
    for j, y in enumerate(ys):
        if not bath.process_list_by_particle.get(stepper.ips[j]):
            out.append(float("nan"))  # no own-leg collision processes, as for neff's EM species
            continue
        bd, _ = bath.get_collision_breakdown(y, nsamples, ip=stepper.ips[j])
        out.append(float(bd.net_std.mean()))
    return out


def madnis_pretrain(stepper, bath, cfg, *, logx0, condition0):
    """Train the MadNIS flow against the collision integrand at the march's start state, before the
    first step. No-op unless collision.madnis.pretrain.enabled.

    Each iteration reproduces one Picard iterate's sampling exactly: prepare every particle at the
    pretrain batch, draw one outer y per species, evaluate the collision (which arms the per-process
    training stashes), then take one trainer step per process. Only the flow moves, and run_step
    re-prepares everything, so the march setup does not depend on the state this leaves behind."""
    mad = cfg.collision.madnis
    if not (mad.enabled and mad.pretrain.enabled):
        return
    pre = mad.pretrain
    iterations, nsamples, batchsize = int(pre.iterations), int(pre.nsamples), int(pre.batchsize)
    patience, tol = int(pre.plateau_patience), float(pre.plateau_tol)
    particles = [*stepper.particles, *stepper._extra_particles]
    condition_ref = condition0.expand(batchsize, -1)  # fixed, so the std meters stay comparable

    def prepare(condition):
        for p in particles:
            p.set_logx(logx0)
            p.prepare(condition)

    # prepare before the first flow touch: the flow's condition width is read off the particles'
    # control points at build time (beans/madnis.py)
    prepare(condition_ref)
    trainers = bath.madnis.trainers(condition0.device)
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
    std_before = _madnis_collision_std(bath, stepper, ys_fixed, nsamples)

    curves = {"loss_pre": [], "ess": []}  # per-iteration means over terms
    # the variance loss reports loss_pre == 1 identically (the c-resampled minibatch is a
    # zero-variance estimator of its own loss), so the plateau must watch the pool concentration
    plateau_key = "ess" if trainers[0].loss_name == "variance" else "loss_pre"
    history = {}  # process -> plateau_key trajectory
    t0 = time.time()
    used = 0
    try:
        for used in range(1, iterations + 1):
            # this iteration's control points: condition0 without a prior, a fresh draw with one
            # (the march resamples per step too, and the flow is conditioned on condition)
            prepare(stepper._condition(batchsize))
            for j, p in enumerate(stepper.particles):
                y = stepper._draw_outer(p, 1).reshape(-1).detach()
                bath.get_collision_step_term(y, nsamples, ip=stepper.ips[j])
            live = {name: d for name, d in bath.madnis.training_step().items() if d is not None}
            if not live:
                continue
            for key, vals in curves.items():
                vals.append(sum(d[key] for d in live.values()) / len(live))
            for name, d in live.items():
                history.setdefault(name, []).append(d[plateau_key])
            if used % 25 == 0:
                LOGGER.info(
                    f"  madnis pretrain it {used}/{iterations}: "
                    f"loss_pre={curves['loss_pre'][-1]:.4g} ess={curves['ess'][-1]:.3f} "
                    f"({time.time() - t0:.0f}s)"
                )
            if history and all(_plateaued(h, patience, tol) for h in history.values()):
                LOGGER.info(f"  madnis pretrain plateaued after {used} iterations")
                break
    finally:
        for t, n in zip(trainers, saved_train_nsamples, strict=True):
            t.train_nsamples = n

    prepare(condition_ref)
    std_after = _madnis_collision_std(bath, stepper, ys_fixed, nsamples)
    # a noise-free species (std at the eps floor) reads nan; it carries no variance to meter
    ratios = [a / b if b > 0 else float("nan") for a, b in zip(std_after, std_before, strict=True)]
    for name, h in history.items():
        LOGGER.info(f"  madnis pretrain {name}: {plateau_key} {h[0]:.4g} -> {h[-1]:.4g}")
    LOGGER.info(
        f"MadNIS pretrain: {used} iterations, std_ratio={[f'{r:.3f}' for r in ratios]}, "
        f"{time.time() - t0:.0f}s"
    )
    for key, vals in curves.items():  # own-axis curves -> aux/ in the run's telemetry.npz
        stepper.tel.set_aux(f"madnis_pretrain_{key}", vals)
    stepper.tel.set_aux("madnis_pretrain_std_ratio", ratios)
    stepper.tel.set_aux("madnis_pretrain_wall", [time.time() - t0])


def reinit_pretrain_particles(exp, attempt):
    """Redraw exp.particles' generator_params for pretrain-gate retry attempt (>=1), the bad-seed
    rescue behind pretrain.reinit_on_retry. In place, so the natgrad optimizer's captured Parameter
    identity survives; particles without a reinit-able generator are skipped. The sub-seed is
    rank-independent because train() broadcasts the master's parameters to every worker."""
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
    """Shared pretrain-gate verdict with retry. evaluate recomputes the gate residual and returns
    (rel, desc); on FAIL, re-enter the equilibrium fit (same params and optimizer, fresh
    early-stopping window) up to pretrain.gate_retries times, redrawing the particles first when
    pretrain.reinit_on_retry is set. retrain replaces the default BaseExperiment.train for callers
    that need extra pre-retrain setup. evaluate must be deterministic across ranks."""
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
            if pre.reinit_on_retry:
                reinit_pretrain_particles(exp, attempt + 1)
            if retrain is not None:
                retrain()
            else:
                BaseExperiment.train(exp)
        elif pre.gate_strict:
            raise RuntimeError(
                f"{msg} -- {fail_hint} (set pretrain.gate_strict=false to march anyway)."
            )
        else:
            LOGGER.warning(f"{msg} -- marching anyway (pretrain.gate_strict=false)")
