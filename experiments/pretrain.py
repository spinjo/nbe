"""The MadNIS flow pretrain at the march's start state, and the pretrain-gate verdict with retry."""

import time

from beans.logger import LOGGER
from experiments.base_experiment import BaseExperiment


def _plateaued(history, patience, tol, window=25):
    """True once the window-wide mean of a noisy curve has improved by less than tol (relative)
    over the last patience iterations."""
    if len(history) < patience + window:
        return False
    now = sum(history[-window:]) / window
    before = sum(history[-patience - window : -patience]) / window
    return abs(before - now) <= tol * abs(before)


def madnis_pretrain(stepper, bath, cfg, *, logx0, condition0):
    """Train the MadNIS flow against the collision integrand at the march's start state, each
    iteration mirroring one Picard iterate's sampling: prepare every particle at the pretrain batch,
    draw one outer y per species, evaluate the collision (which arms the per-process training
    stashes), then take one trainer step per process. Only the flow moves, and run_step re-prepares
    everything. No-op unless collision.madnis.pretrain.enabled."""
    mad = cfg.collision.madnis
    if not (mad.enabled and mad.pretrain.enabled):
        return
    pre = mad.pretrain
    iterations, nsamples, batchsize = int(pre.iterations), int(pre.nsamples), int(pre.batchsize)
    patience, tol = int(pre.plateau_patience), float(pre.plateau_tol)

    def prepare(condition):
        for p in stepper._all_particles:
            p.set_logx(logx0)
            p.prepare(condition)

    prepare(condition0.expand(batchsize, -1))
    trainers = bath.madnis.trainers(condition0.device)
    if not trainers:
        raise ValueError(
            "collision.madnis.pretrain.enabled=true needs collision.madnis.training.enabled=true "
            "and a bath that builds collision processes"
        )

    curves = {"loss_pre": [], "ess": []}  # per-iteration means over terms
    plateau_key = "ess" if trainers[0].loss_name == "variance" else "loss_pre"
    history = {}  # process -> plateau_key trajectory
    t0 = time.time()
    used = 0
    for used in range(1, iterations + 1):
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

    wall = time.time() - t0
    LOGGER.info(f"MadNIS pretrain: {used} iterations, {wall:.0f}s")
    for key, vals in curves.items():  # own-axis curves -> aux/ in the run's telemetry.npz
        stepper.tel.set_aux(f"madnis_pretrain_{key}", vals)
    stepper.tel.set_aux("madnis_pretrain_wall", [wall])


def reinit_pretrain_particles(exp, attempt):
    """Redraw exp.particles' generator_params in place from a per-particle sub-seed, so the natgrad
    optimizer's captured Parameter identity survives; particles without a re-initializable generator
    are skipped."""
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
    (rel, desc), and must agree across ranks; on FAIL, re-enter the equilibrium fit up to
    pretrain.gate_retries times, redrawing the particles first when pretrain.reinit_on_retry is set.
    retrain replaces the default BaseExperiment.train."""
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
                f"{msg} -- re-entering the equilibrium fit with a fresh early-stopping window and "
                f"lr schedule (gate retry {attempt + 1}/{retries})"
            )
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
