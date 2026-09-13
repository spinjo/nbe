"""The MadNIS flow pretrain at the march's start state, and the pretrain-gate verdict with retry."""

import time

from experiments.logger import LOGGER


def _plateaued(history, patience, tol, window=25):
    """True once the window-wide mean of a noisy curve has improved by less than tol (relative)
    over the last patience iterations."""
    if len(history) < patience + window:
        return False
    now = sum(history[-window:]) / window
    before = sum(history[-patience - window : -patience]) / window
    return abs(before - now) <= tol * abs(before)


def madnis_pretrain(stepper, bath, cfg, *, logx0):
    """Train only the MadNIS flow at the march's start state, each iteration mirroring one Picard
    iterate's sampling. No-op unless collision.madnis.pretrain.enabled."""
    mad = cfg.collision.madnis
    if not (mad.enabled and mad.pretrain.enabled):
        return
    pre = mad.pretrain
    iterations, nsamples, batchsize = int(pre.iterations), int(pre.nsamples), int(pre.batchsize)
    patience, tol = int(pre.plateau_patience), float(pre.plateau_tol)

    ess_by_process = {}
    t0 = time.time()
    used = 0
    for used in range(1, iterations + 1):
        condition = stepper.sample_condition(batchsize)
        for p in stepper.all_particles:
            p.set_logx(logx0)
            p.prepare(condition)
        for j, p in enumerate(stepper.particles):
            y = stepper.draw_outer(p, 1).reshape(-1).detach()
            bath.get_collision_step_term(y, nsamples, ip=stepper.ips[j])
        live = {name: d for name, d in bath.madnis.training_step().items() if d is not None}
        if not live:
            continue
        for name, d in live.items():
            ess_by_process.setdefault(name, []).append(d["ess"])
        if used % 25 == 0:
            ess = sum(d["ess"] for d in live.values()) / len(live)
            LOGGER.info(
                f"  madnis pretrain it {used}/{iterations}: ess={ess:.3f} ({time.time() - t0:.0f}s)"
            )
        if all(_plateaued(h, patience, tol) for h in ess_by_process.values()):
            LOGGER.info(f"  madnis pretrain plateaued after {used} iterations")
            break

    LOGGER.info(f"MadNIS pretrain: {used} iterations, {time.time() - t0:.0f}s")


def enforce_pretrain_gate(exp, evaluate, retrain, *, fail_hint):
    """Shared pretrain-gate verdict with retry. evaluate returns (rel, desc); on FAIL, retrain up to
    pretrain.gate_retries times, first redrawing the particles from per-attempt sub-seeds when
    pretrain.reinit_on_retry is set."""
    pre = exp.cfg.pretrain
    tol = float(pre.gate_tol)
    retries = int(pre.gate_retries)
    base_seed = exp.cfg.seed if exp.cfg.seed is not None else 0
    for attempt in range(retries + 1):
        rel, desc = evaluate()
        passed = rel < tol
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
                for ip, particle in enumerate(exp.particles):
                    particle.reinit_generator_params(
                        int(base_seed) + 10_000 * (attempt + 1) + 97 * ip
                    )
            retrain()
        elif pre.gate_strict:
            raise RuntimeError(
                f"{msg} -- {fail_hint} (set pretrain.gate_strict=false to march anyway)."
            )
        else:
            LOGGER.warning(f"{msg} -- marching anyway (pretrain.gate_strict=false)")
