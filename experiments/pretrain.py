"""The MadNIS flow pretrain at the march's start state, and the pretrain-gate verdict with retry."""

import time

from experiments.logger import LOGGER


def _plateaued(history, patience=50, tol=0.02, window=25):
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

    ess_by_process = {}
    t0 = time.time()
    used = 0
    plateaued = False
    while used < iterations and not plateaued:
        used += 1
        condition = stepper.sample_condition(batchsize)
        for p in stepper.all_particles:
            p.set_logx(logx0)
            p.prepare(condition)
        for j in range(len(stepper.particles)):
            y, rows = stepper.draw_outer(j)
            stepper.step_term(j, y.reshape(-1).detach(), nsamples, rows=rows)
        live = {name: d for name, d in bath.madnis.training_step().items() if d is not None}
        if not live:
            continue
        for name, d in live.items():
            ess_by_process.setdefault(name, []).append(d["ess"])
        plateaued = all(_plateaued(h) for h in ess_by_process.values())

    ess = {name: h[-1] for name, h in ess_by_process.items()}
    summary = ""
    if ess:
        worst = min(ess, key=ess.get)
        median = sorted(ess.values())[len(ess) // 2]
        summary = f", ess min {ess[worst]:.3f} ({worst}), median {median:.3f}"
    LOGGER.info(
        f"MadNIS pretrain: {used} iterations{' (plateaued)' if plateaued else ''}{summary}, "
        f"{time.time() - t0:.0f} s"
    )


def enforce_pretrain_gate(exp, evaluate, retrain, *, fail_hint):
    """Shared pretrain-gate verdict with retry. evaluate returns (rel, desc); on FAIL, retrain up to
    pretrain.gate_retries times, first redrawing the particles from per-attempt sub-seeds when
    pretrain.reinit_on_retry is set."""
    pre = exp.cfg.pretrain
    retries = int(pre.gate_retries)
    for attempt in range(retries + 1):
        rel, desc = evaluate()
        if rel < float(pre.gate_tol):
            LOGGER.info(f"{desc}: PASS")
            return
        msg = f"{desc}: FAIL"
        if attempt < retries:
            LOGGER.warning(f"{msg}, retry {attempt + 1}/{retries}")
            exp._init_scheduler(reset=True)
            if pre.reinit_on_retry:
                for ip, particle in enumerate(exp.particles):
                    particle.reinit_generator_params(
                        int(exp.cfg.seed or 0) + 10_000 * (attempt + 1) + 97 * ip
                    )
            retrain()
        elif pre.gate_strict:
            raise RuntimeError(
                f"{msg} -- {fail_hint} (set pretrain.gate_strict=false to march anyway)."
            )
        else:
            LOGGER.warning(f"{msg}, marching anyway (pretrain.gate_strict=false)")
